//! The DFlash 2 drafter: a small model of its own that guesses the 7 tokens after the next one in a single pass, from what
//! five of the model's layers feed their mixers, or are fed ("taps").
//!
//! The taps may be on several cards: each card multiplies its own by its columns of `fc` and passes the sum on with the
//! residual. The last card turns it into keys and values, kept in rings by position. Kernels: kernels/dflash.h.
use crate::engine::Pass;
use crate::gguf::{Gguf, Ty};
use crate::hip::{Buf, Gpu, Pinned};
use crate::launch;
use crate::model::{Config, Layer, Mat, Up, geo};
use crate::pack;
use anyhow::{Result, ensure};

/// Rows of a block: the next token and 7 masks.
pub const BLOCK: usize = 8;
/// Positions the rings hold (kernels: RING), and those a row attends to (kernels: DWIN).
pub const RING: usize = 8192;
pub const SEEN: usize = 2048;
pub const LAYERS: usize = 5;
const RANK: usize = 256;
const TOP: usize = 16;
const F: usize = 4;
const PARTS: usize = 16;

/// What differs between the drafters of the two models (kernels: DQ, DKV, DFF, DALL, DROPE).
pub struct Shape {
    pub heads: usize,
    pub kv: usize,
    pub ff: usize,
    /// a row sees the block's later rows too
    pub all: bool,
    pub rope: f64,
    /// The taps are the means of a layer's incoming streams, not what its mixer gets.
    pub mean: bool,
}
pub fn shape() -> &'static Shape {
    static S: [Shape; 2] = [
        Shape { heads: 16, kv: 2, ff: 6144, all: false, rope: 1e7, mean: false },
        Shape { heads: 32, kv: 8, ff: 7680, all: true, rope: 1e4, mean: true },
    ];
    &S[geo().flash as usize]
}
/// Rows of a layer's k | v.
fn row() -> usize {
    2 * shape().kv * 128
}
/// Bytes of the keys (or the values) a conversation keeps.
pub fn ring_bytes() -> usize {
    LAYERS * RING * shape().kv * 128 * 2
}

/// Bytes the drafter takes on the last card, about.
pub fn bytes(g: &Gguf) -> Result<usize> {
    g.names().filter(|n| !n.starts_with("selector_pred") && !n.starts_with("selector_succ")).try_fold(0, |a, n| Ok(a + g.tensor(n)?.data.len()))
}
/// Checks that the file is a drafter these kernels run, made for this model. Returns the layers it taps.
pub fn check(g: &Gguf, cfg: &Config) -> Result<Vec<usize>> {
    ensure!(g.str("general.architecture")? == "dflash", "the drafter's file is not a DFlash model");
    let z = shape();
    for (k, want) in [
        ("block_count", LAYERS), ("embedding_length", geo().n), ("feed_forward_length", z.ff), ("attention.head_count", z.heads), ("attention.head_count_kv", z.kv),
        ("attention.key_length", 128), ("attention.value_length", 128), ("block_size", BLOCK), ("conv_kernel_size", 2), ("conv_group_size", 16),
        ("selector_rank", RANK), ("selector_top_k", TOP), ("attention.sliding_window", SEEN),
    ] {
        let v = g.int(&format!("dflash.{k}"))?;
        ensure!(v == want as i64, "the drafter has {k} = {v}; the kernels are made for {want}");
    }
    ensure!(g.float("dflash.rope.freq_base")? == z.rope, "the drafter's rotary base is not {:.0e}", z.rope);
    let causal = g.bool("dflash.attention.causal").unwrap_or(false);
    ensure!(causal != z.all, "the drafter's block attention is {}causal, and the kernels' is not so", if causal { "" } else { "not " });
    // a file that does not say what it taps reads the layers' inputs (llama.cpp's convention)
    let tap = g.str("dflash.target_feature").or_else(|_| g.str("dflash.target_feature_tap")).unwrap_or("layer_input");
    ensure!(if z.mean { tap == "layer_input" } else { matches!(tap, "hc_mixed" | "attn_input") }, "the drafter reads {tap:?}, which is not what the kernels give it");
    ensure!(g.tensor("selector_successor.weight")?.rows == cfg.vocab, "the drafter is for another vocabulary");
    let taps: Vec<usize> = g.ints("dflash.target_layers")?.iter().map(|l| *l as usize).collect();
    ensure!(taps.windows(2).all(|w| w[0] < w[1]) && taps.last().is_some_and(|l| *l < cfg.layers) && !taps.contains(&cfg.ple_layer), "unexpected dflash.target_layers {taps:?}");
    Ok(taps)
}

/// A card's part in the sum over the taps; only cards from the first tap on have one.
pub struct Taps {
    /// the tapped layers on this card
    pub layers: Vec<usize>,
    /// their columns of `fc`
    pub fc: Option<Mat>,
    /// the cards before this one have a sum to add
    pub before: bool,
}
impl Taps {
    pub fn load(up: &Up, layers: &[Layer], tapped: &[usize]) -> Result<Option<Self>> {
        let (a, b) = (layers[0].index, layers[layers.len() - 1].index);
        let first = tapped.iter().filter(|t| **t < a).count();
        let own: Vec<usize> = tapped.iter().copied().filter(|t| (a..=b).contains(t)).collect();
        if first + own.len() == 0 {
            return Ok(None);
        }
        let fc = if own.is_empty() { None } else { Some(up.columns("fc.weight", first * geo().n, own.len() * geo().n)?) };
        Ok(Some(Taps { layers: own, fc, before: first > 0 }))
    }
}

struct BlockLayer {
    attn_norm: Buf,
    attn_proj: Mat,
    attn_base: Buf,
    qkv: Mat,
    q_norm: Buf,
    out: Mat,
    ffn_norm: Buf,
    ffn_proj: Mat,
    ffn_base: Buf,
    gu: Mat,
    down: Mat,
}

/// Rows of RANK values in host memory, as the GGUF stores them.
struct Table {
    ty: Ty,
    data: Vec<u8>,
}
impl Table {
    fn load(g: &Gguf, name: &str) -> Result<Self> {
        let t = g.tensor(name)?;
        ensure!(t.cols == RANK, "{name}: rows of {}, expected {RANK}", t.cols);
        Ok(Table { ty: t.ty, data: t.data.to_vec() })
    }
    fn row(&self, i: i32) -> [f32; RANK] {
        let (b, mut v) = (self.ty.row_bytes(RANK), [0.0; RANK]);
        pack::dequant_row(self.ty, &self.data[i as usize * b..][..b], &mut v);
        v
    }
}

pub struct Weights {
    norm: Buf,
    /// every layer's k and v rows
    kv: Mat,
    k_norm: Buf,
    layers: Vec<BlockLayer>,
    out_norm: Buf,
    gate: Mat,
    before: Table,
    after: Table,
    pub mask: i32,
}
impl Weights {
    pub fn load(up: &Up) -> Result<Self> {
        let all = |n: &[&str]| (0..LAYERS).flat_map(|l| n.iter().map(move |n| format!("blk.{l}.{n}.weight"))).collect::<Vec<_>>();
        let k_norm: Vec<f32> = all(&["attn_k_norm"]).iter().map(|n| Ok(pack::floats(&up.g.shaped(n, 128, 1)?))).collect::<Result<Vec<_>>>()?.concat();
        let layer = |l: usize| {
            let b = |s: &str| format!("blk.{l}.{s}");
            Ok(BlockLayer {
                attn_norm: up.f32s(&b("attn_norm.weight"), geo().n)?,
                attn_proj: up.mat(&b("attn_conv_proj.weight"), geo().n, geo().n / 4)?,
                attn_base: up.f32s(&b("attn_conv_base"), 4 * geo().n)?,
                qkv: up.stack_any(&["attn_q.weight", "attn_k.weight", "attn_v.weight"].map(b), geo().n)?,
                q_norm: up.f32s(&b("attn_q_norm.weight"), 128)?,
                out: up.mat(&b("attn_output.weight"), shape().heads * 128, geo().n)?,
                ffn_norm: up.f32s(&b("ffn_norm.weight"), geo().n)?,
                ffn_proj: up.mat(&b("ffn_conv_proj.weight"), geo().n, geo().n / 4)?,
                ffn_base: up.f32s(&b("ffn_conv_base"), 4 * geo().n)?,
                gu: up.stack_any(&["ffn_gate.weight", "ffn_up.weight"].map(b), geo().n)?,
                down: up.mat(&b("ffn_down.weight"), shape().ff, geo().n)?,
            })
        };
        Ok(Weights {
            norm: up.f32s("enc.output_norm.weight", geo().n)?,
            kv: up.stack_any(&all(&["attn_k", "attn_v"]), geo().n)?,
            k_norm: up.gpu.upload(&k_norm)?,
            layers: (0..LAYERS).map(layer).collect::<Result<_>>()?,
            out_norm: up.f32s("output_norm.weight", geo().n)?,
            gate: up.mat("selector_hidden.weight", geo().n, RANK)?,
            before: Table::load(up.g, "selector_predecessor.weight")?,
            after: Table::load(up.g, "selector_successor.weight")?,
            mask: up.g.int("tokenizer.ggml.mask_token_id")? as i32,
        })
    }
}

/// What it keeps of one conversation.
pub struct Rings {
    /// they hold positions lo..hi from the model's own layers
    lo: usize,
    hi: usize,
    /// [LAYERS][RING][key heads][128], f16
    pub k: Buf,
    pub v: Buf,
}
impl Rings {
    pub fn new(g: &Gpu) -> Result<Self> {
        let ring = || g.zeros(ring_bytes());
        Ok(Rings { lo: 0, hi: 0, k: ring()?, v: ring()? })
    }
    /// Becomes a copy of `of` as far as position `n`. What `of` has written since lies over its oldest positions, which its
    /// `lo` has left behind.
    pub fn copy(&mut self, g: &Gpu, of: &Rings, n: usize) -> Result<()> {
        (self.lo, self.hi) = (of.lo, of.hi.min(n));
        g.copy(self.k.ptr, of.k.ptr, of.k.bytes)?;
        g.copy(self.v.ptr, of.v.ptr, of.v.bytes)
    }
}

/// The drafter's memory, on the last card.
pub struct Dflash {
    pub w: Weights,
    pub rings: Rings,
    xin: Buf,
    kvy: Buf,
    emb: Buf,
    mask: Buf,
    x: Buf,
    xn: Buf,
    shift: Buf,
    c: Buf,
    y: Buf,
    q: Buf,
    a: Buf,
    ml: Buf,
    ao: Buf,
    o: Buf,
    gu: Buf,
    h: Buf,
    /// the rows after the last norm, [N][8]
    pub hid: Buf,
    pub logits: Buf,
    top: [(Buf, Buf); 3],
    sel: Buf,
    h_emb: Pinned<f32>,
    h_v: Pinned<f32>,
    h_i: Pinned<i32>,
    h_sel: Pinned<f32>,
}

impl Dflash {
    /// `mask`: the mask token's embedding. `head_rows`: how much of the model's vocabulary drafts come from.
    pub fn new(g: &Gpu, w: Weights, chunk: usize, mask: &[f32], head_rows: usize) -> Result<Self> {
        let f = |n: usize| g.alloc(n * BLOCK * F);
        let top = |blocks: usize| Ok::<_, anyhow::Error>((f(blocks * TOP)?, f(blocks * TOP)?));
        ensure!(head_rows <= 256 * 384, "too many draft tokens for df_top");
        let (z, n) = (shape(), geo().n);
        Ok(Dflash {
            w,
            rings: Rings::new(g)?,
            xin: g.alloc(chunk * geo().n * F)?,
            kvy: g.alloc(chunk * LAYERS * row() * F)?,
            emb: g.alloc(geo().n * F)?,
            mask: g.upload(mask)?,
            x: f(geo().n)?,
            xn: f(geo().n)?,
            shift: f(n / 4)?,
            c: f(geo().n)?,
            y: f(z.heads * 128 + row())?,
            q: f(z.heads * 128)?,
            a: f(PARTS * z.heads * 128)?,
            ml: f(PARTS * z.heads * 2)?,
            ao: f(z.heads * 128)?,
            o: f(geo().n)?,
            gu: f(2 * z.ff)?,
            h: f(z.ff)?,
            hid: f(geo().n)?,
            logits: f(head_rows)?,
            top: [top(256)?, top(16)?, top(1)?],
            sel: f(RANK)?,
            h_emb: Pinned::new(geo().n)?,
            h_v: Pinned::new(TOP * BLOCK)?,
            h_i: Pinned::new(TOP * BLOCK)?,
            h_sel: Pinned::new(RANK * BLOCK)?,
        })
    }
    pub fn reset(&mut self) {
        (self.rings.lo, self.rings.hi) = (0, 0);
    }
    /// The model goes on from `pos`: what the rings hold from there on is of tokens taken back.
    pub fn back_to(&mut self, pos: usize) {
        self.rings.hi = self.rings.hi.min(pos);
    }
    /// The first position a row at `pos` sees, when the rings reach up to it.
    pub fn from(&self, pos: usize) -> Option<usize> {
        (self.rings.lo <= pos && pos <= self.rings.hi).then_some(self.rings.lo)
    }
    /// Takes the pass's tokens into the rings. feat: the sum over the taps, [tb][N][TB].
    pub fn take(&mut self, p: &Pass, feat: &Buf) -> Result<()> {
        let w = &self.w;
        if p.pos < self.rings.lo || p.pos > self.rings.hi {
            self.rings.lo = p.pos; // tokens in between were not taken
        }
        self.rings.hi = p.pos + p.t;
        self.rings.lo = self.rings.lo.max(self.rings.hi.saturating_sub(RING));
        launch!(p.g, &p.k("df_rms"), (p.tbs, 1), geo().n / 4; feat, &w.norm, &self.xin)?;
        p.mm(&w.kv, 1, self.xin.ptr, self.kvy.ptr)?;
        launch!(p.g, &p.k("df_kv"), (2 * shape().kv * LAYERS, p.t), 64; &self.kvy, LAYERS * row(), 0, &w.k_norm, &self.rings.k, &self.rings.v, p.pos)
    }
    /// Runs the block for a token at p.pos with embedding `emb` (written by the caller's closure) and waits. `p`: 8 tokens in
    /// one block of 8. Then `choices` gives the drafts. False when the rings do not reach up to the token.
    pub fn block(&mut self, p: &Pass, head: &Mat, groups: usize, emb: impl FnOnce(&mut [f32])) -> Result<bool> {
        let Some(lo) = self.from(p.pos) else { return Ok(false) };
        // the block's own rows go into the rings after the context
        self.rings.lo = lo.max((p.pos + BLOCK).saturating_sub(RING));
        let (g, w, lo) = (p.g, &self.w, self.rings.lo);
        let (z, strip) = (shape(), geo().n / 32);
        let q = z.heads * 128;
        emb(&mut self.h_emb[..]);
        g.send(self.emb.ptr, &self.h_emb[..])?;
        launch!(g, "df_in", (strip, 1), 64; &self.emb, &self.mask, &self.x)?;
        let none = 0u64;
        for (l, b) in w.layers.iter().enumerate() {
            let ring = |r: &Buf| r.ptr + (l * ring_bytes() / LAYERS) as u64;
            launch!(g, "df_rms_8", (1, 1), geo().n / 4; &self.x, &b.attn_norm, &self.xn)?;
            p.mm(&b.attn_proj, 1, self.xn.ptr, self.shift.ptr)?;
            launch!(g, "df_conv", (strip, 1), 64; &self.xn, &self.shift, &b.attn_base, 0, none, &self.c)?;
            p.mm(&b.qkv, 1, self.c.ptr, self.y.ptr)?;
            launch!(g, "df_q", (z.heads, BLOCK), 64; &self.y, &b.q_norm, &self.q, p.pos)?;
            launch!(g, "df_kv_8", (2 * z.kv, BLOCK), 64; &self.y, q + row(), q, w.k_norm.ptr + (l * 128 * F) as u64, ring(&self.rings.k), ring(&self.rings.v), p.pos)?;
            launch!(g, "df_attn", (z.kv * PARTS, BLOCK), 64; &self.q, ring(&self.rings.k), ring(&self.rings.v), p.pos, lo, PARTS, &self.a, &self.ml)?;
            launch!(g, "df_fin", (z.heads, BLOCK), 64; &self.a, &self.ml, &self.ao, PARTS)?;
            p.mm(&b.out, 1, self.ao.ptr, self.o.ptr)?;
            launch!(g, "df_conv", (strip, 1), 64; &self.o, &self.shift, &b.attn_base, 1, &self.x, &self.x)?;
            launch!(g, "df_rms_8", (1, 1), geo().n / 4; &self.x, &b.ffn_norm, &self.xn)?;
            p.mm(&b.ffn_proj, 1, self.xn.ptr, self.shift.ptr)?;
            launch!(g, "df_conv", (strip, 1), 64; &self.xn, &self.shift, &b.ffn_base, 0, none, &self.c)?;
            p.mm(&b.gu, 1, self.c.ptr, self.gu.ptr)?;
            launch!(g, "df_swiglu", (z.ff / 32, 1), 64; &self.gu, &self.h)?;
            p.mm(&b.down, 1, self.h.ptr, self.o.ptr)?;
            launch!(g, "df_conv", (strip, 1), 64; &self.o, &self.shift, &b.ffn_base, 1, &self.x, &self.x)?;
        }
        launch!(g, "df_rms_8", (1, 1), geo().n / 4; &self.x, &w.out_norm, &self.hid)?;
        p.mm_rows(head, groups, self.hid.ptr, self.logits.ptr)?;
        let [a, b, c] = &self.top;
        launch!(g, "df_top", (256, 1), 64; &self.logits, none, groups * 64, &a.0, &a.1)?;
        launch!(g, "df_top", (16, 1), 64; &a.0, &a.1, 256 * TOP, &b.0, &b.1)?;
        launch!(g, "df_top", (1, 1), 64; &b.0, &b.1, 16 * TOP, &c.0, &c.1)?;
        p.mm(&w.gate, 1, self.hid.ptr, self.sel.ptr)?;
        g.recv(&mut self.h_v[..], c.0.ptr)?;
        g.recv(&mut self.h_i[..], c.1.ptr)?;
        g.recv(&mut self.h_sel[..], self.sel.ptr)?;
        g.sync()?;
        Ok(true)
    }
    /// What the last block offers as its j-th draft after token `before`: the best of its 16 candidates and its share among
    /// them.
    pub fn choice(&self, j: usize, before: i32) -> (i32, f32) {
        let t = j + 1; // row 0 is the known token's
        let mut a = self.w.before.row(before);
        a.iter_mut().enumerate().for_each(|(r, a)| *a *= self.h_sel[r * BLOCK + t]);
        let c: Vec<(f32, i32)> = (0..TOP)
            .map(|k| (self.h_v[k * BLOCK + t], self.h_i[k * BLOCK + t]))
            .filter(|c| c.1 >= 0)
            .map(|(v, i)| (v + self.w.after.row(i).iter().zip(&a).map(|(x, y)| x * y).sum::<f32>(), i))
            .collect();
        let best = c.iter().copied().fold((f32::NEG_INFINITY, 0), |m, x| if x.0 > m.0 { x } else { m });
        (best.1, 1.0 / c.iter().map(|x| (x.0 - best.0).exp()).sum::<f32>())
    }
    /// The last block's candidates before the re-ranking: (value, token) for row t.
    pub fn candidates(&self, t: usize) -> Vec<(f32, i32)> {
        (0..TOP).map(|k| (self.h_v[k * BLOCK + t], self.h_i[k * BLOCK + t])).collect()
    }
}
