//! The model on the cards: checks the GGUF's geometry, divides the layers between the cards and uploads the weights.
use crate::dflash;
use crate::gguf::{Gguf, Tensor};
use crate::hip::{Buf, Gpu, Pinned};
use crate::pack::{self, Packed};
use anyhow::{Context, Result, bail, ensure};
use rayon::prelude::*;
use std::sync::OnceLock;

pub const HC: usize = 4; // hyper-connection streams
pub const ARCH: &str = "qwen4exp";

/// The sizes of a model the kernels are compiled for (kernels/common.h, kernels/engine.hip).
pub struct Geo {
    pub name: &'static str,
    /// Qwen3.8-Flash-Next: its experts live in system RAM and take turns on the cards (kernels/cache.h)
    pub flash: bool,
    /// hidden size
    pub n: usize,
    /// of all streams
    pub d: usize,
    /// rank of the hyper-connections' gates
    pub lr: usize,
    pub experts: usize,
    /// experts a token picks
    pub topk: usize,
    pub ff: usize,
    /// attention's query heads, and the groups of them a launch of `attn` works on
    pub heads: usize,
    pub head_groups: usize,
    /// the recurrence's value heads
    pub vheads: usize,
    /// values in a row of the engram table
    pub ple_row: usize,
}
static QWEN4: Geo = Geo { name: "Qwen4-35B-A3B", flash: false, n: 2048, d: 8192, lr: 256, experts: 256, topk: 8, ff: 512, heads: 16, head_groups: 2, vheads: 32, ple_row: 128 };
static FLASH: Geo = Geo { name: "Qwen3.8-Flash-Next", flash: true, n: 2560, d: 10240, lr: 320, experts: 512, topk: 10, ff: 640, heads: 24, head_groups: 4, vheads: 48, ple_row: 160 };
static GEO: OnceLock<&Geo> = OnceLock::new();

/// Of the model this process runs: set by `choose`, before anything else is done with it.
pub fn geo() -> &'static Geo {
    GEO.get().expect("the model's sizes are chosen first")
}
/// Looks up which of the models this is.
pub fn choose(g: &Gguf) -> Result<()> {
    let arch = g.str("general.architecture")?;
    ensure!(arch == ARCH, "this engine runs {ARCH} models (Qwen4-35B-A3B, Qwen3.8-Flash-Next); the GGUF is {arch}");
    let n = g.int(&format!("{ARCH}.embedding_length"))?;
    let of = [&QWEN4, &FLASH].into_iter().find(|x| x.n as i64 == n).with_context(|| format!("no kernels for a hidden size of {n}: this engine runs Qwen4-35B-A3B and Qwen3.8-Flash-Next"))?;
    GEO.get_or_init(|| of);
    Ok(())
}
impl Geo {
    /// the recurrence's value channels, and those its convolution runs over
    pub fn val(&self) -> usize {
        self.vheads * 128
    }
    pub fn conv(&self) -> usize {
        4096 + self.val()
    }
    /// floats a token leaves for the recurrence (kernels: GC)
    pub fn gc(&self) -> usize {
        self.conv() + (2 * self.vheads).next_multiple_of(64)
    }
    /// rows of the router with the shared expert's gate, in whole groups
    pub fn router_rows(&self) -> usize {
        self.experts + 64
    }
}

/// What the engine needs to know beyond the weights.
pub struct Config {
    pub layers: usize,
    /// The GGUF has a draft layer (MTP), stored after the others.
    pub mtp: bool,
    /// for every layer, the draft layer included
    pub attn: Vec<bool>,
    pub vocab: usize,
    pub ctx_train: usize,
    pub ple_layer: usize,
    pub ple_mult: Vec<u64>,
    pub ple_vocab: Vec<u64>,
    pub ple_off: Vec<u64>,
    pub ple_eos: i32,
}

impl Config {
    pub fn read(g: &Gguf) -> Result<Self> {
        let z = geo();
        let k = |s: &str| format!("{ARCH}.{s}");
        for (key, want) in [
            ("embedding_length", z.n),
            ("hyper_connection.count", HC),
            ("hyper_connection.low_rank", z.lr),
            ("expert_count", z.experts),
            ("expert_used_count", z.topk),
            ("expert_feed_forward_length", z.ff),
            ("expert_shared_feed_forward_length", z.ff),
            ("attention.head_count", z.heads),
            ("attention.head_count_kv", 2),
            ("attention.key_length", 256),
            ("attention.value_length", 256),
            ("attention.indexer.head_count", 4),
            ("attention.indexer.key_length", 128),
            ("attention.indexer.top_k", 2048),
            ("ssm.conv_kernel", 4),
            ("ssm.state_size", 128),
            ("ssm.group_count", 16),
            ("ssm.time_step_rank", z.vheads),
            ("ssm.inner_size", z.val()),
            ("rope.dimension_count", 64),
            ("ple.ngram_size", 3),
            ("ple.heads_per_ngram", 8),
            ("ple.conv_kernel", 4),
            ("embedding_length_per_layer_input", z.ple_row),
        ] {
            let v = g.int(&k(key))?;
            ensure!(v == want as i64, "{key} is {v}; the kernels are built for {want} ({})", z.name);
        }
        for (key, want) in [("rope.freq_base", 1e7), ("attention.layer_norm_rms_epsilon", 1e-6)] {
            let v = g.float(&k(key))?;
            ensure!((v / want - 1.0).abs() < 1e-4, "{key} is {v}; the kernels are built for {want}");
        }
        let mtp = g.int(&k("nextn_predict_layers")).unwrap_or(0);
        let layers = (g.int(&k("block_count"))? - mtp) as usize;
        // some files only say which layers have a sparse attention
        let attn: Vec<bool> = match g.ints(&k("attention.recurrent_layers")) {
            Ok(r) => r.iter().map(|r| *r == 0).collect(),
            Err(_) => g.ints(&k("attention.compress_ratios"))?.iter().map(|r| *r > 0).collect(),
        };
        ensure!(attn.len() >= layers, "the GGUF names the kind of {} of {layers} layers", attn.len());
        let ple = g.ints(&k("ple.layers"))?;
        ensure!(ple.len() == 1, "the model has engram layers {ple:?}; one is supported");
        let u = |s: &str| Ok::<_, anyhow::Error>(g.ints(&k(s))?.into_iter().map(|v| v as u64).collect::<Vec<_>>());
        let c = Config {
            layers,
            mtp: mtp == 1 && attn.get(layers) == Some(&true),
            attn,
            vocab: g.tensor("output.weight")?.rows,
            ctx_train: g.int(&k("context_length"))? as usize,
            ple_layer: ple[0] as usize,
            ple_mult: u("ple.layer_multipliers")?,
            ple_vocab: u("ple.head_vocab_sizes")?,
            ple_off: u("ple.head_offsets")?,
            ple_eos: g.int(&k("ple.eos_token_id"))? as i32,
        };
        ensure!(c.ple_mult.len() == 3 && c.ple_vocab.len() == 16 && c.ple_off.len() == 16, "unexpected engram hash tables");
        Ok(c)
    }
    /// Takes the draft layer from a file of its own.
    pub fn draft_from(&mut self, g: &Gguf) -> Result<()> {
        let z = geo();
        let k = |s: &str| format!("{ARCH}.{s}");
        let arch = g.str("general.architecture")?;
        ensure!(arch == ARCH, "the draft layer is for {arch} models");
        // a file that holds the draft layer alone (such as the head of 2026-12-07 for Qwen4-35B-A3B) may leave out the sizes
        // the model already gives; the shapes of its tensors are checked when they are loaded
        let given = ["block_count", "nextn_predict_layers", "embedding_length"];
        for (key, want) in [("block_count", self.layers + 1), ("nextn_predict_layers", 1), ("embedding_length", z.n), ("expert_count", z.experts), ("expert_used_count", z.topk), ("attention.head_count", z.heads)] {
            match g.int(&k(key)) {
                Ok(v) => ensure!(v == want as i64, "{key} of the draft layer's file is {v}, and the model needs {want}"),
                Err(_) if !given.contains(&key) => {}
                Err(e) => return Err(e),
            }
        }
        let sparse = match g.ints(&k("attention.compress_ratios")) {
            Ok(kinds) => kinds.get(self.layers).is_some_and(|r| *r > 0),
            Err(_) => self.attn.get(self.layers) == Some(&true),   // the model's own draft layer is one
        };
        ensure!(sparse, "the draft layer is not one with a sparse attention");
        self.attn.truncate(self.layers);
        self.attn.push(true);
        self.mtp = true;
        Ok(())
    }
}

/// A matrix on a card, in the kernels' layout.
pub struct Mat {
    pub buf: Buf,
    pub ty: i32,
    pub cols: usize,
    /// groups of 64 rows
    pub groups: usize,
}

pub struct Hc {
    pub norm: Buf,
    /// with the 4 rows of `inject` after its own where the GGUF has them together
    pub down: Mat,
    pub inject: Option<Mat>,
    pub up: Mat,
}

pub struct Gdn {
    /// with the beta and alpha rows after the others where the GGUF has them together
    pub qkvz: Mat,
    pub ba: Option<Mat>,
    pub conv: Buf,
    pub dt: Buf,
    pub a: Buf,
    pub norm: Buf,
    pub out: Mat,
}

pub struct Attn {
    pub qkv: Mat,
    pub q_norm: Buf,
    pub k_norm: Buf,
    pub out: Mat,
    pub idx: Mat,
    pub idx_q_norm: Buf,
    pub idx_k_norm: Buf,
}

pub enum Mixer {
    Gdn(Gdn),
    Attn(Attn),
}

pub struct Moe {
    pub router: Mat,
    pub gate: Mat,
    pub up: Mat,
    pub down: Mat,
    /// the shared expert: gate rows then up rows; `sh_up_off` is where the up rows start, in bytes
    pub sh_gu: Mat,
    pub sh_up_off: u64,
    pub sh_down: Mat,
    /// the experts' home, when `gate`, `up` and `down` are slots for some of them
    pub home: Option<Home>,
}

/// A layer's experts in system RAM, and the books of its slots on the card (kernels/cache.h).
pub struct Home {
    /// each expert's gate, up and down, packed
    pub ram: Pinned<u32>,
    /// words of a gate (or an up) and of a down
    pub gw: usize,
    pub dw: usize,
    pub slots: usize,
    pub books: Buf,
}
impl Home {
    /// Bytes an expert takes.
    pub fn each(&self) -> usize {
        (2 * self.gw + self.dw) * 4
    }
}

/// A card's 1/P of every row of a layer's experts, for one token on all cards at once (kernels/rows.h): row groups
/// k FF / P .. of each gate and up, k N / P .. of each down, and as much of the shared expert's.
pub struct Rows {
    pub gate: Mat,
    pub up: Mat,
    pub down: Mat,
    /// the shared expert's gate rows then its up rows; `sh_up_off` is where the up rows start, in bytes
    pub sh_gu: Mat,
    pub sh_up_off: u64,
    pub sh_down: Mat,
}

/// The experts a card runs for a layer of another card: every P-th.
pub struct Share {
    pub gate: Mat,
    pub up: Mat,
    pub down: Mat,
}

pub struct Ple {
    pub kv: Mat,
    pub norm_key: Buf,
    pub norm_query: Buf,
    pub norm_conv: Buf,
    pub conv: Buf,
}

pub struct Layer {
    pub index: usize,
    pub hc_mix: Hc,
    pub mixer: Mixer,
    pub hc_ffn: Hc,
    pub moe: Moe,
    pub ple: Option<Ple>,
}

pub struct Head {
    pub hc: Hc,
    pub out: Mat,
}

/// The draft layer: from a token and the hidden state before it, the token after it.
pub struct Mtp {
    pub eh: Mat,
    pub enorm: Buf,
    pub hnorm: Buf,
    pub layer: Layer,
    pub hc: Hc,
}

/// Uploads a GGUF's tensors to a card.
pub struct Up<'a> {
    pub g: &'a Gguf,
    pub gpu: &'a Gpu,
}
impl Up<'_> {
    fn put(&self, p: Packed) -> Result<Mat> {
        Ok(Mat { buf: self.gpu.upload(&p.words)?, ty: p.ty as i32, cols: p.cols, groups: p.groups })
    }
    /// The given row ranges of some tensors, stacked. All must share a type.
    fn stack(&self, what: &str, parts: &[(Tensor, std::ops::Range<usize>)]) -> Result<Mat> {
        let (ty, cols) = (parts[0].0.ty, parts[0].0.cols);
        ensure!(
            parts.iter().all(|(t, _)| t.ty == ty && t.cols == cols),
            "{what}: its parts have different types ({:?}); this quantization mix is not supported",
            parts.iter().map(|(t, _)| t.ty).collect::<Vec<_>>()
        );
        ensure!(pack::packs(ty, cols), "{what}: no kernel reads {ty:?} rows of {cols}");
        let rows: Vec<&[u8]> = parts.iter().flat_map(|(t, r)| r.clone().map(|i| t.row(i))).collect();
        self.put(pack::pack(ty, cols, &rows))
    }
    /// `stack`, whole tensors of any types: where they differ, as BF16.
    pub fn stack_any(&self, names: &[String], cols: usize) -> Result<Mat> {
        let parts = names.iter().map(|n| self.g.tensor(n)).collect::<Result<Vec<_>>>()?;
        ensure!(parts.iter().all(|t| t.cols == cols), "{names:?}: expected rows of {cols}");
        if parts.iter().all(|t| t.ty == parts[0].ty) {
            return self.stack(&names[0], &parts.iter().map(|t| (*t, 0..t.rows)).collect::<Vec<_>>());
        }
        let bytes = |t: &Tensor| pack::floats(t).iter().flat_map(|v| half::bf16::from_f32(*v).to_le_bytes()).collect::<Vec<u8>>();
        let all: Vec<u8> = parts.iter().flat_map(bytes).collect();
        self.put(pack::pack(crate::gguf::Ty::BF16, cols, &all.chunks_exact(2 * cols).collect::<Vec<_>>()))
    }
    /// Layer `l`'s experts, packed, in system RAM; and its slots, which have no memory yet.
    fn home(&self, l: usize) -> Result<(Home, [Mat; 3])> {
        let z = geo();
        let t = |s: &str, c: usize, r: usize| self.g.shaped(&format!("blk.{l}.ffn_{s}_exps.weight"), c, r * z.experts);
        let of = [t("gate", z.n, z.ff)?, t("up", z.n, z.ff)?, t("down", z.ff, z.n)?];
        for t in &of {
            ensure!(pack::packs(t.ty, t.cols), "layer {l}: no kernel reads experts of {:?}, {} columns", t.ty, t.cols);
        }
        let words = |t: &Tensor| t.rows / z.experts / 64 * pack::group_words(t.ty, t.cols);
        let (gw, dw) = (words(&of[0]), words(&of[2]));
        let mut ram = Pinned::raw(z.experts * (2 * gw + dw))?;
        ram.par_chunks_mut(2 * gw + dw).enumerate().for_each(|(e, mut to)| {
            for t in &of {
                let n = t.rows / z.experts;
                let rows: Vec<&[u8]> = (e * n..(e + 1) * n).map(|r| t.row(r)).collect();
                let (part, rest) = to.split_at_mut(words(t));
                pack::pack_into(t.ty, t.cols, &rows, part);
                to = rest;
            }
        });
        let slots = of.map(|t| Ok::<_, anyhow::Error>(Mat { buf: self.gpu.alloc(0)?, ty: t.ty as i32, cols: t.cols, groups: 0 }));
        let [a, b, c] = slots;
        Ok((Home { ram, gw, dw, slots: 0, books: self.gpu.alloc(0)? }, [a?, b?, c?]))
    }
    /// Experts k, k + p, ... of layer `l`.
    fn share(&self, l: usize, k: usize, p: usize) -> Result<Share> {
        let part = |name: &str, cols: usize, rows: usize| {
            let name = format!("blk.{l}.ffn_{name}_exps.weight");
            let t = self.g.shaped(&name, cols, rows * geo().experts)?;
            self.stack(&name, &(k..geo().experts).step_by(p).map(|e| (t, e * rows..(e + 1) * rows)).collect::<Vec<_>>())
        };
        Ok(Share { gate: part("gate", geo().n, geo().ff)?, up: part("up", geo().n, geo().ff)?, down: part("down", geo().ff, geo().n)? })
    }
    /// Card k's 1/p of the rows of layer `l`'s experts.
    fn rows(&self, l: usize, k: usize, p: usize) -> Result<Rows> {
        let z = geo();
        let (fr, nr) = (z.ff / p, z.n / p);
        let name = |s: &str| format!("blk.{l}.ffn_{s}.weight");
        let part = |s: &str, cols: usize, rows: usize, take: usize| {
            let t = self.g.shaped(&name(s), cols, rows * z.experts)?;
            self.stack(&name(s), &(0..z.experts).map(|e| (t, e * rows + k * take..e * rows + (k + 1) * take)).collect::<Vec<_>>())
        };
        let (sg, su, sd) = (self.g.shaped(&name("gate_shexp"), z.n, z.ff)?, self.g.shaped(&name("up_shexp"), z.n, z.ff)?, self.g.shaped(&name("down_shexp"), z.ff, z.n)?);
        let sh_gu = self.stack(&name("gate|up_shexp"), &[(sg, k * fr..(k + 1) * fr), (su, k * fr..(k + 1) * fr)])?;
        Ok(Rows {
            gate: part("gate_exps", z.n, z.ff, fr)?,
            up: part("up_exps", z.n, z.ff, fr)?,
            down: part("down_exps", z.ff, z.n, nr)?,
            sh_up_off: sh_gu.buf.bytes as u64 / 2,
            sh_gu,
            sh_down: self.stack(&name("down_shexp"), &[(sd, k * nr..(k + 1) * nr)])?,
        })
    }
    /// Columns `from` to `from + cols` of a matrix.
    pub fn columns(&self, name: &str, from: usize, cols: usize) -> Result<Mat> {
        let t = self.g.tensor(name)?;
        ensure!(from + cols <= t.cols && from % 256 == 0 && pack::super_words(t.ty).is_some(), "{name}: no such columns");
        let (a, b) = (t.ty.row_bytes(from), t.ty.row_bytes(from + cols));
        self.put(pack::pack(t.ty, cols, &(0..t.rows).map(|r| &t.row(r)[a..b]).collect::<Vec<_>>()))
    }
    pub fn mat(&self, name: &str, cols: usize, rows: usize) -> Result<Mat> {
        self.stack(name, &[(self.g.shaped(name, cols, rows)?, 0..rows)])
    }
    pub fn f32s(&self, name: &str, n: usize) -> Result<Buf> {
        let t = self.g.tensor(name)?;
        ensure!(t.cols * t.rows == n, "{name} holds {} values, expected {n}", t.cols * t.rows);
        self.gpu.upload(&pack::floats(&t))
    }
    /// The hyper-connections around a sublayer, or before an output head (`inject` false).
    fn hc(&self, prefix: &str, inject: bool) -> Result<Hc> {
        let z = geo();
        let both = format!("{prefix}_down_inject.weight");
        let one = inject && self.g.has(&both);
        Ok(Hc {
            norm: self.f32s(&format!("{prefix}_norm.weight"), z.d)?,
            down: if one { self.padded(&both, z.d, z.lr + HC, 320)? } else { self.padded(&format!("{prefix}_down.weight"), z.d, z.lr, 320)? },
            inject: if inject && !one { Some(self.padded(&format!("{prefix}_inject.weight"), z.d, HC, 64)?) } else { None },
            up: self.mat(&format!("{prefix}_up.weight"), z.lr, z.d)?,
        })
    }
    /// A matrix padded with zero rows to `to` rows.
    fn padded(&self, name: &str, cols: usize, rows: usize, to: usize) -> Result<Mat> {
        let t = self.g.shaped(name, cols, rows)?;
        ensure!(pack::packs(t.ty, cols), "{name}: no kernel reads {:?} rows of {cols}", t.ty);
        let zero = vec![0u8; t.ty.row_bytes(cols)];
        let r: Vec<&[u8]> = (0..to).map(|i| if i < rows { t.row(i) } else { &zero[..] }).collect();
        self.put(pack::pack(t.ty, cols, &r))
    }
    fn layer(&self, cfg: &Config, l: usize) -> Result<Layer> {
        let z = geo();
        let b = |s: &str| format!("blk.{l}.{s}");
        let t = |s: &str, c: usize, r: usize| self.g.shaped(&b(s), c, r);
        let mixer = if cfg.attn[l] {
            Mixer::Attn(Attn {
                qkv: {
                    t("attn_q.weight", z.n, z.heads * 512)?;
                    t("attn_k.weight", z.n, 512)?;
                    self.stack_any(&["attn_q.weight", "attn_k.weight", "attn_v.weight"].map(b), z.n)?
                },
                q_norm: self.f32s(&b("attn_q_norm.weight"), 256)?,
                k_norm: self.f32s(&b("attn_k_norm.weight"), 256)?,
                out: self.mat(&b("attn_output.weight"), z.heads * 256, z.n)?,
                idx: self.stack(
                    &b("indexer.q|k_proj"),
                    &[(t("indexer.q_proj.weight", geo().n, 512)?, 0..512), (t("indexer.k_proj.weight", geo().n, 128)?, 0..128)],
                )?,
                idx_q_norm: self.f32s(&b("indexer.q_norm.weight"), 128)?,
                idx_k_norm: self.f32s(&b("indexer.k_norm.weight"), 128)?,
            })
        } else {
            let (qkv, val, bas) = (z.conv(), z.val(), 2 * z.vheads);
            let (qkvz, ba) = if self.g.has(&b("attn_qkv_gate.weight")) {
                let both = [(t("attn_qkv_gate.weight", z.n, qkv + val)?, 0..qkv + val), (t("ssm_beta_alpha.weight", z.n, bas)?, 0..bas)];
                (self.stack(&b("attn_qkv_gate | ssm_beta_alpha"), &both)?, None)
            } else {
                let y = [(t("attn_qkv.weight", z.n, qkv)?, 0..qkv), (t("attn_gate.weight", z.n, val)?, 0..val)];
                let ba = [(t("ssm_beta.weight", z.n, z.vheads)?, 0..z.vheads), (t("ssm_alpha.weight", z.n, z.vheads)?, 0..z.vheads)];
                (self.stack(&b("attn_qkv | gate"), &y)?, Some(self.stack(&b("ssm_beta | alpha"), &ba)?))
            };
            Mixer::Gdn(Gdn {
                qkvz,
                ba,
                conv: self.f32s(&b("ssm_conv1d.weight"), 4 * qkv)?,
                dt: self.f32s(&b("ssm_dt.bias"), z.vheads)?,
                a: self.f32s(&b("ssm_a"), z.vheads)?,
                norm: self.f32s(&b("ssm_norm.weight"), 128)?,
                out: self.mat(&b("ssm_out.weight"), val, z.n)?,
            })
        };
        let sh_gu = self.stack(
            &b("ffn_gate|up_shexp"),
            &[(t("ffn_gate_shexp.weight", geo().n, geo().ff)?, 0..geo().ff), (t("ffn_up_shexp.weight", geo().n, geo().ff)?, 0..geo().ff)],
        )?;
        let router = t("ffn_gate_inp.weight", geo().n, geo().experts)?;
        let (gate, up) = (t("ffn_gate_exps.weight", geo().n, geo().ff * geo().experts)?, t("ffn_up_exps.weight", geo().n, geo().ff * geo().experts)?);
        ensure!(gate.ty == up.ty, "layer {l}: the experts' gate and up have different types");
        let (gate, up, down, home) = if z.flash {
            let (home, [gate, up, down]) = self.home(l)?;
            (gate, up, down, Some(home))
        } else {
            let of = |s: &str, c: usize, r: usize| self.mat(&b(s), c, r * geo().experts);
            (of("ffn_gate_exps.weight", geo().n, geo().ff)?, of("ffn_up_exps.weight", geo().n, geo().ff)?, of("ffn_down_exps.weight", geo().ff, geo().n)?, None)
        };
        let moe = Moe {
            router: self.stack(&b("router"), &[(router, 0..geo().experts), (t("ffn_gate_inp_shexp.weight", geo().n, 1)?, 0..1)])?,
            gate,
            up,
            down,
            sh_up_off: sh_gu.buf.bytes as u64 / 2,
            sh_gu,
            sh_down: self.mat(&b("ffn_down_shexp.weight"), geo().ff, geo().n)?,
            home,
        };
        let ple = if l == cfg.ple_layer {
            Some(Ple {
                kv: self.stack(&b("ple_key|value"), &[(t("ple_key.weight", geo().n, geo().d)?, 0..geo().d), (t("ple_value.weight", geo().n, geo().n)?, 0..geo().n)])?,
                norm_key: self.f32s(&b("ple_norm_key.weight"), geo().d)?,
                norm_query: self.f32s(&b("ple_norm_query.weight"), geo().d)?,
                norm_conv: self.f32s(&b("ple_norm_conv.weight"), geo().d)?,
                conv: self.f32s(&b("ple_conv1d.weight"), 4 * geo().d)?,
            })
        } else {
            None
        };
        Ok(Layer {
            index: l,
            hc_mix: self.hc(&b("hc_attn"), true)?,
            mixer,
            hc_ffn: self.hc(&b("hc_ffn"), true)?,
            moe,
            ple,
        })
    }
}

/// Bytes of the tensors whose names start with `prefix`, as the GGUF stores them (the packed form is within 3 %).
fn bytes_of(g: &Gguf, names: &[String]) -> Result<usize> {
    names.iter().try_fold(0, |a, n| Ok(a + g.tensor(n)?.data.len()))
}

/// Divides the layers into one contiguous run a card so that the fullest card holds as little as possible; the last
/// card also holds the output head.
pub fn split(layer_bytes: &[usize], head_bytes: usize, cards: usize) -> Vec<std::ops::Range<usize>> {
    let n = layer_bytes.len();
    let load = |r: &std::ops::Range<usize>| layer_bytes[r.clone()].iter().sum::<usize>() + if r.end == n { head_bytes } else { 0 };
    // best[c][i]: the smallest maximum for layers i.. on c cards, and the first card's end
    let mut best = vec![vec![(usize::MAX, n); n + 1]; cards + 1];
    for (i, b) in best[1].iter_mut().enumerate().take(n) {
        *b = (load(&(i..n)), n);
    }
    for c in 2..=cards {
        for i in 0..n {
            for e in i + 1..n {
                let m = load(&(i..e)).max(best[c - 1][e].0);
                if m < best[c][i].0 {
                    best[c][i] = (m, e);
                }
            }
        }
    }
    let (mut i, mut out) = (0, vec![]);
    for c in (1..=cards).rev() {
        let e = best[c][i].1;
        out.push(i..e);
        i = e;
    }
    out
}

pub struct Loaded {
    pub gpu: Gpu,
    pub layers: Vec<Layer>,
    pub head: Option<Head>,
    pub mtp: Option<Mtp>,
    pub taps: Option<dflash::Taps>,
    pub dflash: Option<dflash::Weights>,
    /// by layer, for the other cards' layers; empty when the experts are not shared out
    pub shares: Vec<Option<Share>>,
    /// by layer, all of them: this card's rows of the experts, when single tokens run on all cards (`rows`)
    pub rows: Vec<Rows>,
}

/// The DFlash drafter's time on the last card, as bytes of layers that take as long. Measured with 3 to 6 requests at once.
const DRAFTER_LOAD: usize = 1600 << 20;

/// mtp: the file with the draft layer, if that is to be used: the model's own or another.
/// `rows`: every card also holds its 1/P of every layer's experts (`Rows`), in place of the shares of the others' (`share`).
/// `pairs`: four cards in two pairs, each pair the layers two cards would hold, both cards of a pair all of them.
pub fn load(g: &Gguf, cfg: &Config, gpus: Vec<Gpu>, mtp: Option<&Gguf>, df: Option<&Gguf>, share: bool, rows: bool, pairs: bool, parallel: usize) -> Result<Vec<Loaded>> {
    let of = |g: &Gguf, l: usize| bytes_of(g, &g.names().filter(|n| n.starts_with(&format!("blk.{l}."))).cloned().collect::<Vec<_>>());
    let one = |l: usize| of(g, l);
    let layer_bytes = (0..cfg.layers).map(one).collect::<Result<Vec<_>>>()?;
    let experts_of = |g: &Gguf, l: usize| bytes_of(g, &["gate", "up", "down"].map(|n| format!("blk.{l}.ffn_{n}_exps.weight")));
    let experts = |l: usize| experts_of(g, l);
    // what counts for the division between the cards: of experts with a home in system RAM, the part that should find a slot
    let weight = |l: usize| Ok::<_, anyhow::Error>(layer_bytes[l] - if geo().flash { experts(l)? * 2 / 5 } else { 0 });
    let weights = (0..cfg.layers).map(weight).collect::<Result<Vec<_>>>()?;
    // the draft layer, and its experts with a home in system RAM
    let (draft, draft_home) = match mtp {
        Some(m) => (of(m, cfg.layers)?, if geo().flash { experts_of(m, cfg.layers)? } else { 0 }),
        None => (0, 0),
    };
    let head_bytes = bytes_of(g, &["output.weight".into()])? + draft - draft_home + df.map_or(Ok(0), dflash::bytes)?;
    let tapped = df.map_or(Ok(vec![]), |d| dflash::check(d, cfg))?;
    let n = gpus.len().min(cfg.layers);
    // Several requests keep all cards busy at once, and the last one also runs the DFlash drafter: it gets two layers fewer
    let busy = if parallel > 1 && df.is_some() { DRAFTER_LOAD } else { 0 };
    ensure!(!pairs || (n == 4 && !geo().flash && !rows && df.is_none() && parallel == 1), "--pairs needs 4 cards and Qwen4-35B-A3B, and goes without --rows, --dflash and --parallel");
    let parts = split(&weights, head_bytes + draft_home * 3 / 5 + busy, if pairs { 2 } else { n });
    let parts: Vec<_> = if pairs { parts.iter().flat_map(|r| [r.clone(), r.clone()]).collect() } else { parts };
    let share = share && !pairs;
    ensure!(parts[0].contains(&cfg.ple_layer), "the engram layer {} must be on the first card", cfg.ple_layer);
    // A card's share of the others' experts, beside its own layers: only when every card has room left for a long context
    let mut extra = vec![0; n];
    ensure!(!rows || (!geo().flash && (n == 2 || n == 4)), "the experts' rows split over 2 or 4 cards, with Qwen4-35B-A3B");
    let share = share && !rows;
    let row_bytes = if rows { (0..cfg.layers).map(experts).sum::<Result<usize>>()? / n } else { 0 };
    if share && n >= 3 && !geo().flash {
        let mut fits = true;
        for ((x, gpu), r) in extra.iter_mut().zip(&gpus).zip(&parts) {
            *x = (0..cfg.layers).filter(|l| !r.contains(l)).map(experts).sum::<Result<usize>>()? / n;
            let own = layer_bytes[r.clone()].iter().sum::<usize>() + if r.end == cfg.layers { head_bytes } else { 0 };
            fits &= (own + *x) * 102 / 100 + (5 << 29) <= gpu.mem()?.0;
        }
        if !fits {
            eprintln!("no room to share the experts out between the cards");
            extra.fill(0);
        }
    }
    let sharing = extra[0] > 0;
    for ((gpu, r), extra) in gpus.iter().zip(&parts).zip(&extra) {
        let own = if geo().flash { r.clone().map(experts).sum::<Result<usize>>()? } else { 0 };
        let home = own + if r.end == cfg.layers { draft_home } else { 0 };
        let need = layer_bytes[r.clone()].iter().sum::<usize>() - own + if r.end == cfg.layers { head_bytes } else { 0 } + row_bytes;
        let (free, total) = gpu.mem()?;
        let gib = |b: usize| b as f64 / (1u64 << 30) as f64;
        eprintln!(
            "card {} {} [{}]: layers {}-{}{}, {:.1} GiB of weights{} ({:.1} of {:.1} GiB free)",
            gpu.dev, gpu.name, gpu.bus, r.start, r.end - 1, match (r.end == cfg.layers, mtp.is_some()) {
                (true, true) => " + head + draft layer",
                (true, false) => " + head",
                _ => "",
            },
            gib(need), if home > 0 { format!(" and {:.1} GiB of experts in system RAM", gib(home)) } else if sharing { format!(" and {:.1} GiB of the others' experts", gib(*extra)) } else if rows { format!(", {:.1} of them its rows of all experts", gib(row_bytes)) } else { String::new() }, gib(free), gib(total)
        );
        if need * 103 / 100 + (1 << 30) > free {
            bail!("the weights do not fit: card {} would need {:.1} GiB and has {:.1} GiB free. Use more cards or a smaller quantization", gpu.dev, gib(need) + 1.0, gib(free));
        }
    }
    let tapped = &tapped;
    std::thread::scope(|s| {
        let h: Vec<_> = gpus
            .into_iter()
            .zip(parts)
            .enumerate()
            .map(|(k, (gpu, r))| {
                s.spawn(move || -> Result<Loaded> {
                    gpu.bind()?;
                    let up = Up { g, gpu: &gpu };
                    let last = r.end == cfg.layers;
                    let own = r.clone();
                    let layers = r.map(|l| up.layer(cfg, l).with_context(|| format!("loading layer {l}"))).collect::<Result<Vec<_>>>()?;
                    let head = if last {
                        Some(Head { hc: up.hc("output_hc", false)?, out: up.mat("output.weight", geo().n, cfg.vocab)? })
                    } else {
                        None
                    };
                    let mtp = if let (true, Some(m)) = (last, mtp) {
                        let up = Up { g: m, gpu: &gpu };
                        let b = |s: &str| format!("blk.{}.nextn.{s}", cfg.layers);
                        Some(Mtp {
                            eh: up.mat(&b("eh_proj.weight"), 2 * geo().n, geo().n)?,
                            enorm: up.f32s(&b("enorm.weight"), geo().n)?,
                            hnorm: up.f32s(&b("hnorm.weight"), geo().d)?,
                            layer: up.layer(cfg, cfg.layers).context("loading the draft layer")?,
                            hc: up.hc(&b("hc_head"), false)?,
                        })
                    } else {
                        None
                    };
                    let taps = match df {
                        Some(d) => dflash::Taps::load(&Up { g: d, gpu: &gpu }, &layers, tapped).context("loading the DFlash drafter")?,
                        None => None,
                    };
                    let dflash = match df {
                        Some(d) if last => Some(dflash::Weights::load(&Up { g: d, gpu: &gpu }).context("loading the DFlash drafter")?),
                        _ => None,
                    };
                    let shares = if sharing {
                        (0..cfg.layers).map(|l| if own.contains(&l) { Ok(None) } else { up.share(l, k, n).map(Some) }).collect::<Result<_>>()?
                    } else {
                        vec![]
                    };
                    let rows = if rows { (0..cfg.layers).map(|l| up.rows(l, k, n)).collect::<Result<_>>()? } else { vec![] };
                    Ok(Loaded { gpu, layers, head, mtp, taps, dflash, shares, rows })
                })
            })
            .collect();
        h.into_iter().map(|t| t.join().expect("a loader thread panicked")).collect()
    })
}

#[cfg(test)]
mod tests {
    #[test]
    fn split_is_contiguous_and_balanced() {
        let p = super::split(&[10; 40], 8, 3);
        assert_eq!(p.len(), 3);
        assert_eq!((p[0].start, p[2].end), (0, 40));
        assert!(p.windows(2).all(|w| w[0].end == w[1].start));
        let l: Vec<usize> = p.iter().map(|r| r.len() * 10 + if r.end == 40 { 8 } else { 0 }).collect();
        assert!(l.iter().max().unwrap() <= &140, "{l:?}");
        assert_eq!(super::split(&[1; 5], 0, 1), vec![0..5]);
    }
}
