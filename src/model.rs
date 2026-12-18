//! The model on the cards: checks the GGUF's geometry, divides the layers between the cards and uploads the weights.
use crate::gguf::{Gguf, Tensor};
use crate::hip::{Buf, Gpu};
use crate::pack::{self, Packed};
use anyhow::{Context, Result, bail, ensure};

// The geometry the kernels are compiled for (kernels/common.h, kernels/engine.hip).
pub const N: usize = 2048; // hidden size
pub const HC: usize = 4; // hyper-connection streams
pub const D: usize = N * HC;
pub const EXPERTS: usize = 256;
pub const FF: usize = 512;
pub const ARCH: &str = "qwen4exp";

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
        let arch = g.str("general.architecture")?;
        ensure!(arch == ARCH, "this engine runs {ARCH} models (Qwen4-35B-A3B); the GGUF is {arch}");
        let k = |s: &str| format!("{ARCH}.{s}");
        for (key, want) in [
            ("embedding_length", N),
            ("hyper_connection.count", HC),
            ("hyper_connection.low_rank", 256),
            ("expert_count", EXPERTS),
            ("expert_used_count", 8),
            ("expert_feed_forward_length", FF),
            ("expert_shared_feed_forward_length", FF),
            ("attention.head_count", 16),
            ("attention.head_count_kv", 2),
            ("attention.key_length", 256),
            ("attention.value_length", 256),
            ("attention.indexer.head_count", 4),
            ("attention.indexer.key_length", 128),
            ("attention.indexer.top_k", 2048),
            ("ssm.conv_kernel", 4),
            ("ssm.state_size", 128),
            ("ssm.group_count", 16),
            ("ssm.time_step_rank", 32),
            ("ssm.inner_size", 4096),
            ("rope.dimension_count", 64),
            ("ple.ngram_size", 3),
            ("ple.heads_per_ngram", 8),
            ("ple.conv_kernel", 4),
            ("embedding_length_per_layer_input", 128),
        ] {
            let v = g.int(&k(key))?;
            ensure!(v == want as i64, "{key} is {v}; the kernels are built for {want} (Qwen4-35B-A3B)");
        }
        for (key, want) in [("rope.freq_base", 1e7), ("attention.layer_norm_rms_epsilon", 1e-6)] {
            let v = g.float(&k(key))?;
            ensure!((v / want - 1.0).abs() < 1e-4, "{key} is {v}; the kernels are built for {want}");
        }
        let mtp = g.int(&k("nextn_predict_layers")).unwrap_or(0);
        let layers = (g.int(&k("block_count"))? - mtp) as usize;
        let rec = g.ints(&k("attention.recurrent_layers"))?;
        let ple = g.ints(&k("ple.layers"))?;
        ensure!(ple.len() == 1, "the model has engram layers {ple:?}; one is supported");
        let u = |s: &str| Ok::<_, anyhow::Error>(g.ints(&k(s))?.into_iter().map(|v| v as u64).collect::<Vec<_>>());
        let c = Config {
            layers,
            mtp: mtp == 1 && rec.get(layers) == Some(&0),
            attn: rec.iter().map(|r| *r == 0).collect(),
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
    pub down: Mat,
    pub up: Mat,
}

pub struct Gdn {
    pub qkvz: Mat,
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

struct Up<'a> {
    g: &'a Gguf,
    gpu: &'a Gpu,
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
        ensure!(pack::super_words(ty).is_some() && cols % 256 == 0, "{what}: no kernel reads {ty:?} rows of {cols}");
        let rows: Vec<&[u8]> = parts.iter().flat_map(|(t, r)| r.clone().map(|i| t.row(i))).collect();
        self.put(pack::pack(ty, cols, &rows))
    }
    fn mat(&self, name: &str, cols: usize, rows: usize) -> Result<Mat> {
        self.stack(name, &[(self.g.shaped(name, cols, rows)?, 0..rows)])
    }
    fn f32s(&self, name: &str, n: usize) -> Result<Buf> {
        let t = self.g.tensor(name)?;
        ensure!(t.cols * t.rows == n, "{name} holds {} values, expected {n}", t.cols * t.rows);
        self.gpu.upload(&pack::floats(&t))
    }
    fn hc(&self, prefix: &str, down: &str, rows: usize) -> Result<Hc> {
        Ok(Hc {
            norm: self.f32s(&format!("{prefix}_norm.weight"), D)?,
            down: self.padded(&format!("{prefix}_{down}.weight"), D, rows, 320)?,
            up: self.mat(&format!("{prefix}_up.weight"), 256, D)?,
        })
    }
    /// A matrix padded with zero rows to `to` rows.
    fn padded(&self, name: &str, cols: usize, rows: usize, to: usize) -> Result<Mat> {
        let t = self.g.shaped(name, cols, rows)?;
        ensure!(pack::super_words(t.ty).is_some(), "{name}: no kernel reads {:?}", t.ty);
        let zero = vec![0u8; t.ty.row_bytes(cols)];
        let r: Vec<&[u8]> = (0..to).map(|i| if i < rows { t.row(i) } else { &zero[..] }).collect();
        self.put(pack::pack(t.ty, cols, &r))
    }
    fn layer(&self, cfg: &Config, l: usize) -> Result<Layer> {
        let b = |s: &str| format!("blk.{l}.{s}");
        let t = |s: &str, c: usize, r: usize| self.g.shaped(&b(s), c, r);
        let mixer = if cfg.attn[l] {
            Mixer::Attn(Attn {
                qkv: self.stack(
                    &b("attn_q|k|v"),
                    &[(t("attn_q.weight", N, 8192)?, 0..8192), (t("attn_k.weight", N, 512)?, 0..512), (t("attn_v.weight", N, 512)?, 0..512)],
                )?,
                q_norm: self.f32s(&b("attn_q_norm.weight"), 256)?,
                k_norm: self.f32s(&b("attn_k_norm.weight"), 256)?,
                out: self.mat(&b("attn_output.weight"), 4096, N)?,
                idx: self.stack(
                    &b("indexer.q|k_proj"),
                    &[(t("indexer.q_proj.weight", N, 512)?, 0..512), (t("indexer.k_proj.weight", N, 128)?, 0..128)],
                )?,
                idx_q_norm: self.f32s(&b("indexer.q_norm.weight"), 128)?,
                idx_k_norm: self.f32s(&b("indexer.k_norm.weight"), 128)?,
            })
        } else {
            Mixer::Gdn(Gdn {
                qkvz: self.stack(
                    &b("attn_qkv_gate | ssm_beta_alpha"),
                    &[(t("attn_qkv_gate.weight", N, 12288)?, 0..12288), (t("ssm_beta_alpha.weight", N, 64)?, 0..64)],
                )?,
                conv: self.f32s(&b("ssm_conv1d.weight"), 4 * 8192)?,
                dt: self.f32s(&b("ssm_dt.bias"), 32)?,
                a: self.f32s(&b("ssm_a"), 32)?,
                norm: self.f32s(&b("ssm_norm.weight"), 128)?,
                out: self.mat(&b("ssm_out.weight"), 4096, N)?,
            })
        };
        let sh_gu = self.stack(
            &b("ffn_gate|up_shexp"),
            &[(t("ffn_gate_shexp.weight", N, FF)?, 0..FF), (t("ffn_up_shexp.weight", N, FF)?, 0..FF)],
        )?;
        let router = t("ffn_gate_inp.weight", N, EXPERTS)?;
        let (gate, up) = (t("ffn_gate_exps.weight", N, FF * EXPERTS)?, t("ffn_up_exps.weight", N, FF * EXPERTS)?);
        ensure!(gate.ty == up.ty, "layer {l}: the experts' gate and up have different types");
        let moe = Moe {
            router: self.stack(&b("router"), &[(router, 0..EXPERTS), (t("ffn_gate_inp_shexp.weight", N, 1)?, 0..1)])?,
            gate: self.mat(&b("ffn_gate_exps.weight"), N, FF * EXPERTS)?,
            up: self.mat(&b("ffn_up_exps.weight"), N, FF * EXPERTS)?,
            down: self.mat(&b("ffn_down_exps.weight"), FF, N * EXPERTS)?,
            sh_up_off: sh_gu.buf.bytes as u64 / 2,
            sh_gu,
            sh_down: self.mat(&b("ffn_down_shexp.weight"), FF, N)?,
        };
        let ple = if l == cfg.ple_layer {
            Some(Ple {
                kv: self.stack(&b("ple_key|value"), &[(t("ple_key.weight", N, D)?, 0..D), (t("ple_value.weight", N, N)?, 0..N)])?,
                norm_key: self.f32s(&b("ple_norm_key.weight"), D)?,
                norm_query: self.f32s(&b("ple_norm_query.weight"), D)?,
                norm_conv: self.f32s(&b("ple_norm_conv.weight"), D)?,
                conv: self.f32s(&b("ple_conv1d.weight"), 4 * D)?,
            })
        } else {
            None
        };
        Ok(Layer {
            index: l,
            hc_mix: self.hc(&b("hc_attn"), "down_inject", 260)?,
            mixer,
            hc_ffn: self.hc(&b("hc_ffn"), "down_inject", 260)?,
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
}

pub fn load(g: &Gguf, cfg: &Config, gpus: Vec<Gpu>, mtp: bool) -> Result<Vec<Loaded>> {
    let one = |l: usize| bytes_of(g, &g.names().filter(|n| n.starts_with(&format!("blk.{l}."))).cloned().collect::<Vec<_>>());
    let layer_bytes = (0..cfg.layers).map(one).collect::<Result<Vec<_>>>()?;
    let head_bytes = bytes_of(g, &["output.weight".into()])? + if mtp { one(cfg.layers)? } else { 0 };
    let n = gpus.len().min(cfg.layers);
    let parts = split(&layer_bytes, head_bytes, n);
    ensure!(parts[0].contains(&cfg.ple_layer), "the engram layer {} must be on the first card", cfg.ple_layer);
    for (gpu, r) in gpus.iter().zip(&parts) {
        let need = layer_bytes[r.clone()].iter().sum::<usize>() + if r.end == cfg.layers { head_bytes } else { 0 };
        let (free, total) = gpu.mem()?;
        let gib = |b: usize| b as f64 / (1u64 << 30) as f64;
        eprintln!(
            "card {} {} [{}]: layers {}-{}{}, {:.1} GiB of weights ({:.1} of {:.1} GiB free)",
            gpu.dev, gpu.name, gpu.bus, r.start, r.end - 1, match (r.end == cfg.layers, mtp) {
                (true, true) => " + head + draft layer",
                (true, false) => " + head",
                _ => "",
            },
            gib(need), gib(free), gib(total)
        );
        if need * 103 / 100 + (1 << 30) > free {
            bail!("the weights do not fit: card {} would need {:.1} GiB and has {:.1} GiB free. Use more cards or a smaller quantization", gpu.dev, gib(need) + 1.0, gib(free));
        }
    }
    std::thread::scope(|s| {
        let h: Vec<_> = gpus
            .into_iter()
            .zip(parts)
            .map(|(gpu, r)| {
                s.spawn(move || -> Result<Loaded> {
                    gpu.bind()?;
                    let up = Up { g, gpu: &gpu };
                    let last = r.end == cfg.layers;
                    let layers = r.map(|l| up.layer(cfg, l).with_context(|| format!("loading layer {l}"))).collect::<Result<Vec<_>>>()?;
                    let head = if last {
                        Some(Head { hc: up.hc("output_hc", "down", 256)?, out: up.mat("output.weight", N, cfg.vocab)? })
                    } else {
                        None
                    };
                    let mtp = if last && mtp {
                        let b = |s: &str| format!("blk.{}.nextn.{s}", cfg.layers);
                        Some(Mtp {
                            eh: up.mat(&b("eh_proj.weight"), 2 * N, N)?,
                            enorm: up.f32s(&b("enorm.weight"), N)?,
                            hnorm: up.f32s(&b("hnorm.weight"), D)?,
                            layer: up.layer(cfg, cfg.layers).context("loading the draft layer")?,
                            hc: up.hc(&b("hc_head"), "down", 256)?,
                        })
                    } else {
                        None
                    };
                    Ok(Loaded { gpu, layers, head, mtp })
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
