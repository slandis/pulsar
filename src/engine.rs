//! Runs tokens through the model, one sequence at a time, the layers spread over the cards as a pipeline.
//!
//! Two shapes share the kernels: decoding (one token, TB 1) and reading a prompt (chunks of up to `chunk` tokens in
//! blocks of 16). While a prompt is read the cards overlap: card 1 works on chunk i while card 0 is on chunk i + 1.
use crate::engram::Tables;
use crate::gguf::Gguf;
use crate::hip::{Buf, Event, Gpu, Pinned};
use crate::launch;
use crate::model::{self, Attn, Config, D, FF, Gdn, Hc, Layer, Loaded, Mat, Mixer, Moe, N, Ple};
use anyhow::{Result, bail, ensure};
use rayon::prelude::*;
use std::cell::RefCell;

const F: usize = 4; // bytes of an f32
const INBOX: usize = 2; // chunks that can wait between two cards
const FEED: usize = 3; // chunks of host input in flight
const ATTN_PARTS: usize = 16;
const MTP_FEED: usize = 6; // the same for the draft layer, whose card runs behind the first

/// The most tokens one window takes: the current one and its drafts.
pub const WINDOW: usize = 8;
/// The most the draft layer adds; longer windows are for text copied from the context.
pub const CHAIN: usize = 3;
/// The kernels' width for a window of n tokens.
fn width(n: usize) -> usize {
    if n <= 4 { 4 } else { 8 }
}
/// Drafts come from the output matrix's first 64 * this rows: BPE ids are in order of merging, so the common tokens are there.
const DRAFT_GROUPS: usize = 1536;
/// Past inputs a convolution keeps (kernels: STW), and the floats a token leaves for the recurrence (kernels: GC).
/// Bytes of an `argmax` result: the tokens' pairs, then the kernel's working space.
const BEST: usize = 256 + 256 * WINDOW * 16;
const STW: usize = 11;
const GC: usize = 8192 + 64;

/// What a layer keeps between tokens.
enum Cache {
    Gdn {
        /// [32 heads][128][128]
        s: Buf,
        /// the convolution's last inputs, [8192][STW]; the two swap roles every call
        conv: [Buf; 2],
        /// the last window's inputs to the recurrence, [WINDOW][GC], until it is known which tokens stay; swap likewise
        inp: [Buf; 2],
    },
    Attn { k: Buf, v: Buf, idx_raw: Buf, idx_pool: Buf },
}

/// Activations, sized for one chunk.
struct Scratch {
    res: Buf,
    xr: Buf,
    ssq: Buf,
    hc_p: Buf,
    inj: Buf,
    mixed: Buf,
    y: Buf,
    /// projections (the widest: 12352 rows a token)
    proj: Buf,
    conv: Buf,
    mix_out: Buf,
    q: Buf,
    att_a: Buf,
    att_ml: Buf,
    idx_y: Buf,
    idx_q: Buf,
    idx_sc: Buf,
    idx_sel: Buf,
    rlog: Buf,
    sel: Buf,
    wsel: Buf,
    moe_h: Buf,
    rows4: Buf,
    njobs: Buf,
    jexp: Buf,
    jpair: Buf,
    rows: Buf,
    jx: Buf,
    jy: Buf,
    sh_gu: Buf,
    sh_y: Buf,
}

struct PleMem {
    host_embd: Vec<Pinned<f32>>,
    host_ple: Vec<Pinned<f32>>,
    fed: Vec<Event>,
    embd: Buf,
    ple: Buf,
    ple_tb: Buf,
    proj: Buf,
    gated: Buf,
    gn: Buf,
    hist: [Buf; 2],
}

/// The draft layer's memory, on the last card.
struct MtpMem {
    w: model::Mtp,
    cache: Cache,
    host: Vec<Pinned<f32>>,
    fed: Vec<Event>,
    next: usize,
    e: Buf,
    x: Buf,
    /// the hidden state of the last token the caches hold, [D]
    h0: Buf,
    logits: Buf,
    best: Buf,
    h_best: Pinned<i32>,
    /// positions its cache holds from the model's own hidden states
    upto: usize,
}

struct Inbox {
    buf: [Buf; INBOX],
    /// recorded by this card once it has copied a chunk out
    taken: [Event; INBOX],
}

struct Out {
    /// [vocab][TB]
    logits: Buf,
    /// [WINDOW][vocab]
    rows: Buf,
    best: Buf,
    h_logits: Pinned<f32>,
    /// [WINDOW][token, share]
    h_best: Pinned<i32>,
}

/// What the last call left undone. After a window some of its tokens may be taken back: the recurrent states are then
/// still those before it, and the next call first applies the tokens that stayed.
#[derive(Clone, Copy, Default)]
struct Tail {
    /// tokens the recurrences have yet to take in, from `inp`
    pending: usize,
    /// where the convolutions' last 3 inputs start
    off: usize,
    /// how many of the engram's newest past inputs were taken back
    skip: usize,
    /// the last window's length, while the draft layer can still read its hidden states, and their layout's width
    window: usize,
    width: usize,
}

struct Card {
    gpu: Gpu,
    layers: Vec<Layer>,
    caches: Vec<Cache>,
    sc: Scratch,
    /// first card
    ple: Option<PleMem>,
    /// every other card
    inbox: Option<Inbox>,
    /// recorded by this card once a chunk is in the next card's inbox
    sent: [Event; INBOX],
    /// last card
    head: Option<(model::Head, Out)>,
    mtp: Option<MtpMem>,
    tap: RefCell<Option<Vec<MoeTap>>>,
}

/// One token's pass through one layer's experts, recorded for checks.
pub struct MoeTap {
    pub token: usize,
    pub layer: usize,
    pub sel: Vec<i32>,
    pub router: Vec<f32>,
    pub input: Vec<f32>,
    pub output: Vec<f32>,
}

/// Drafts for a window.
#[derive(Default)]
pub struct Guess {
    pub tokens: Vec<i32>,
    /// they are the text found by lookup
    pub copied: bool,
}

/// A copy of the recurrent state after `pos` tokens, on the cards. K/V needs none: it is stored by position.
struct Snapshot {
    bufs: Vec<Vec<Buf>>,
    tail: Tail,
    tokens: Vec<i32>,
    used: u64,
}

pub struct Engine {
    pub cfg: Config,
    pub max_ctx: usize,
    pub chunk: usize,
    /// How `server::generate` drafts: at most this many tokens a window (0: never) ...
    pub drafts: usize,
    /// ... only while the chance that all of them stand is at least this,
    pub draft_min: f32,
    /// and only when the window should give at least this many tokens: what it costs, in single steps.
    pub draft_gain: f32,
    /// The most tokens copied into a window from an earlier place in the context (0: never).
    pub lookup: usize,
    cards: Vec<Card>,
    tables: Tables,
    /// the tokens the caches hold
    tokens: Vec<i32>,
    flip: usize,
    tail: Tail,
    seq: usize,
    snaps: Vec<Snapshot>,
    clock: u64,
}

pub struct Options {
    pub max_ctx: Option<usize>,
    pub chunk: usize,
    pub engram_in_ram: bool,
    pub snapshots: usize,
    /// see `Engine`; the draft layer is loaded unless `drafts` is 0
    pub drafts: usize,
    pub draft_min: f32,
    pub draft_gain: f32,
    pub lookup: usize,
}

/// What `Engine::step` should bring back.
#[derive(Clone, Copy, PartialEq)]
pub enum Want {
    Nothing,
    Best,
    Logits,
}

/// Device bytes a position costs on a card with `attn` attention layers.
fn ctx_bytes(attn: usize) -> usize {
    attn * (2 * 1024 + 256 + 64)
}

impl Engine {
    pub fn load(g: &Gguf, gpus: Vec<Gpu>, opt: &Options) -> Result<Self> {
        let cfg = Config::read(g)?;
        ensure!(opt.chunk >= 16 && opt.chunk % 16 == 0 && opt.chunk <= 2048, "the chunk must be a multiple of 16, 16 to 2048");
        // the table and the weights load side by side
        let (tables, loaded) = std::thread::scope(|s| {
            let t = s.spawn(|| Tables::load(g, &cfg, opt.engram_in_ram));
            let l = model::load(g, &cfg, gpus, opt.drafts > 0 && cfg.mtp);
            (t.join().expect("the engram loader panicked"), l)
        });
        let (tables, loaded) = (tables?, loaded?);
        let max_ctx = Self::choose_ctx(&cfg, &loaded, opt)?;
        let n = loaded.len();
        let cards = loaded.into_iter().enumerate().map(|(i, l)| Card::new(l, &cfg, i == 0, max_ctx, opt.chunk)).collect::<Result<Vec<_>>>()?;
        for c in &cards {
            c.gpu.sync()?;
        }
        let mut e = Engine { cfg, max_ctx, chunk: opt.chunk, drafts: opt.drafts, draft_min: opt.draft_min, draft_gain: opt.draft_gain, lookup: opt.lookup, cards, tables, tokens: vec![], flip: 0, tail: Tail::default(), seq: 0, snaps: vec![], clock: 0 };
        for _ in 0..opt.snapshots {
            match e.new_snapshot() {
                Ok(s) => e.snaps.push(s),
                Err(_) => break, // VRAM is full: fewer snapshots
            }
        }
        eprintln!("{n} card(s), context {max_ctx} tokens, prompt chunk {}, {} snapshots", opt.chunk, e.snaps.len());
        Ok(e)
    }
    fn choose_ctx(cfg: &Config, cards: &[Loaded], opt: &Options) -> Result<usize> {
        let mut most = usize::MAX;
        for c in cards {
            let attn = c.layers.iter().filter(|l| cfg.attn[l.index]).count() + c.mtp.is_some() as usize;
            // activations: ~210 KiB a chunk token; snapshots: ~2.2 MiB a layer
            let fixed = opt.chunk * ((230 << 10) + if c.mtp.is_some() { 76 << 10 } else { 0 }) + (opt.snapshots * c.layers.len() * 9 / 4 + 512) * (1 << 20);
            let free = c.gpu.mem()?.0.saturating_sub(fixed);
            // the index scores take a quarter float a position for every chunk token
            most = most.min(free / (ctx_bytes(attn) + opt.chunk));
        }
        let most = (most / 1024 * 1024).min(cfg.ctx_train);
        match opt.max_ctx {
            Some(c) if c > most => bail!("a context of {c} tokens does not fit; at most {most} with these cards and a chunk of {}", opt.chunk),
            Some(c) => Ok(c.max(1024).next_multiple_of(1024)),
            None => {
                ensure!(most >= 2048, "no VRAM left for a context");
                Ok(most.min(131072))
            }
        }
    }

    /// Tokens the caches hold.
    pub fn len(&self) -> usize {
        self.tokens.len()
    }
    pub fn reset(&mut self) -> Result<()> {
        self.tokens.clear();
        self.flip = 0;
        self.tail = Tail::default();
        for c in &mut self.cards {
            c.gpu.bind()?;
            if let Some(m) = &mut c.mtp {
                m.upto = 0;
            }
            for b in c.state() {
                c.gpu.zero(b)?;
            }
        }
        Ok(())
    }

    /// Reads `toks` without producing logits. `progress(done)` after each chunk is handed out; false stops.
    pub fn read(&mut self, toks: &[i32], mut progress: impl FnMut(usize) -> bool) -> Result<bool> {
        let mut done = 0;
        for part in toks.chunks(self.chunk) {
            if part.len() >= 4 {
                self.run(part, 16, Want::Nothing)?;
            } else {
                for t in part {
                    self.run(&[*t], 1, Want::Nothing)?;
                }
            }
            done += part.len();
            if !progress(done) {
                self.sync()?;
                return Ok(false);
            }
        }
        Ok(true)
    }
    /// Runs one token and waits for it.
    pub fn step(&mut self, tok: i32, want: Want) -> Result<()> {
        self.run(&[tok], 1, want)?;
        self.sync()
    }
    /// Runs a token and the drafts after it together and waits. Then `best(i)` and `logits(i)` say what follows
    /// toks[i], and `keep` must say how many of the tokens stay.
    pub fn window(&mut self, toks: &[i32], want: Want) -> Result<()> {
        ensure!((1..=WINDOW).contains(&toks.len()) && want != Want::Nothing, "a window holds 1 to {WINDOW} tokens");
        self.run(toks, width(toks.len()), want)?;
        self.sync()
    }
    /// After a window: its first `n` tokens stay, the others never were.
    pub fn keep(&mut self, n: usize) -> Result<()> {
        let (t, width) = (self.tail.window, self.tail.width);
        ensure!((1..=t).contains(&n), "cannot keep {n} of {t} tokens");
        self.tokens.truncate(self.tokens.len() - (t - n));
        self.tail = Tail { pending: n, off: n, skip: t - n, window: n, width };
        let c = self.cards.last().unwrap();
        if let Some(m) = &c.mtp {
            c.gpu.bind()?;
            launch!(c.gpu, "take_row", (D / 64, 1), 64; &c.sc.res, width, n - 1, &m.h0)?;
        }
        Ok(())
    }
    /// Guesses what follows `next`, the token after those the caches hold, with the draft layer: up to `max` tokens,
    /// as long as the chance that all of them are right stays at least `min`. None when a window with them is not
    /// expected to give `gain` tokens. `also`: another guess at what follows (see `look_up`), used in their place when
    /// the layer's first draft agrees with its first token.
    pub fn draft(&mut self, next: i32, max: usize, min: f32, gain: f32, also: &[i32]) -> Result<Guess> {
        let len = self.tokens.len();
        let max = max.min(CHAIN).min(self.max_ctx.saturating_sub(len + 1));
        let c = self.cards.last_mut().unwrap();
        let (Some(m), Some((h, _))) = (&mut c.mtp, &c.head) else { return Ok(Guess::default()) };
        if max == 0 {
            return Ok(Guess::default());
        }
        c.gpu.bind()?;
        // After a window: the tokens that stayed once more, now from the model's own hidden states, then `next`
        let back = self.tail.window.saturating_sub(1);
        self.tail.window = 0;
        let mut toks: Vec<i32> = self.tokens[len - back..].to_vec();
        toks.push(next);
        let (mut pos, mut from) = (len - back, if back > 0 { (self.tail.width, 0) } else { (1, -1) });
        let (mut out, mut chance, mut expected) = (vec![], 1.0, 1.0);
        loop {
            let (t, tb) = (toks.len(), if toks.len() == 1 { 1 } else { width(toks.len()) });
            m.put(&c.gpu, t, |i, o| self.tables.embed(toks[i], o))?;
            let p = Pass { g: &c.gpu, sc: &c.sc, t, tb, tbs: 1, pos };
            p.mtp_in(m, from)?;
            p.layer(&m.w.layer, &m.cache, 2, None, 0, Tail::default())?;
            p.combine(&m.w.hc, 1)?;
            p.hc(&m.w.hc)?;
            p.mm_rows(&h.out, DRAFT_GROUPS.min(h.out.groups), p.sc.mixed.ptr, m.logits.ptr)?;
            p.argmax(&m.logits, DRAFT_GROUPS.min(h.out.groups) * 64, t as i32 - 1, &m.best)?;
            m.fetch(&c.gpu, t - 1)?;
            m.upto = m.upto.max(len + 1);
            chance *= f32::from_bits(m.h_best[1] as u32);
            if out.is_empty() && also.first() == Some(&m.h_best[0]) {
                return Ok(Guess { tokens: also.to_vec(), copied: true });
            }
            // even if every further draft were certain, could it still reach `gain`?
            if expected + chance * ((max - out.len()) as f32) < gain {
                return Ok(Guess::default());
            }
            if chance >= min {
                expected += chance;
                out.push(m.h_best[0]);
            }
            if chance < min || out.len() >= max {
                return Ok(Guess { tokens: if expected < gain { vec![] } else { out }, copied: false });
            }
            (pos, from) = (pos + t, (tb, t as i32 - 1));
            toks = vec![out[out.len() - 1]];
        }
    }
    /// The likeliest token after the i-th of the last call's tokens (`Want::Best` or `Want::Logits`).
    pub fn best(&self, i: usize) -> i32 {
        self.out().h_best[2 * i]
    }
    /// Its logits (`Want::Logits`).
    pub fn logits(&self, i: usize) -> &[f32] {
        &self.out().h_logits[i * self.cfg.vocab..][..self.cfg.vocab]
    }
    fn out(&self) -> &Out {
        &self.cards.last().unwrap().head.as_ref().unwrap().1
    }
    /// Where the context's end, with `next` after it, has occurred before: up to `max` tokens that followed it there. The
    /// longest match wins, then the latest. Measured with `draft` agreeing on the first token: after 8 or more matching
    /// tokens 7 copied ones stand nine times in ten; after fewer the fourth stands less than half the time, which does
    /// not pay for a window wider than 4. Without its agreement a copy is nearly always wrong.
    pub fn look_up(&self, next: i32, max: usize) -> &[i32] {
        let t = &self.tokens;
        let (mut best, mut at) = (2, 0);
        if max == 0 || t.len() < 3 {
            return &[];
        }
        // t[i] plays the part of `next`
        for i in (2..t.len() - 1).rev().filter(|i| t[*i] == next) {
            let same = 1 + t[..i].iter().rev().zip(t.iter().rev()).take(31).take_while(|(a, b)| a == b).count();
            if same > best {
                (best, at) = (same, i + 1);
                if same == 32 {
                    break;
                }
            }
        }
        let n = match best {
            0..3 => 0,
            3..8 => max.min(CHAIN),
            _ => max,
        };
        &t[at..(at + n).min(t.len())]
    }
    pub fn first_gpu(&self) -> &Gpu {
        &self.cards[0].gpu
    }
    pub fn sync(&self) -> Result<()> {
        self.cards.iter().try_for_each(|c| c.gpu.sync())
    }

    fn run(&mut self, toks: &[i32], tb: usize, want: Want) -> Result<()> {
        let (t, pos) = (toks.len(), self.tokens.len());
        ensure!(pos + t <= self.max_ctx, "the context is full ({} tokens)", self.max_ctx);
        if let Some(b) = toks.iter().find(|x| **x < 0 || **x as usize >= self.cfg.vocab) {
            bail!("token {b} is outside the vocabulary");
        }
        self.tokens.extend_from_slice(toks);
        let (slot, feed) = (self.seq % INBOX, self.seq % FEED);
        self.seq += 1;
        let bytes = t.next_multiple_of(tb) * D * F;
        for i in 0..self.cards.len() {
            let (before, rest) = self.cards.split_at_mut(i);
            let (c, next) = rest.split_first_mut().unwrap();
            c.gpu.bind()?;
            let mode = if let Some(p) = &mut c.ple {
                p.fed[feed].wait()?; // this slot's last chunk has left host memory
                self.tables.fill(&self.tokens, pos, t, &mut p.host_embd[feed], &mut p.host_ple[feed]);
                c.gpu.put(p.embd.ptr, &p.host_embd[feed][..t * N])?;
                c.gpu.put(p.ple.ptr, &p.host_ple[feed][..t * N])?;
                c.gpu.record(&p.fed[feed])?;
                launch!(c.gpu, &format!("to_tb_{tb}"), (N / 64, t.div_ceil(tb)), 64; &p.embd, &c.sc.y, N, t)?;
                0
            } else {
                let b = c.inbox.as_ref().unwrap();
                c.gpu.after(&before[i - 1].sent[slot])?;
                c.gpu.copy(c.sc.res.ptr, b.buf[slot].ptr, bytes)?;
                c.gpu.record(&b.taken[slot])?;
                2
            };
            c.forward(t, tb, pos, mode, self.flip, self.tail, want)?;
            if (tb == 1 || tb == 16) && let Some(m) = &mut c.mtp {
                // its cache follows the model's, except where `draft` has been already
                let p = Pass { g: &c.gpu, sc: &c.sc, t, tb, tbs: t.div_ceil(tb), pos };
                if m.upto < pos + t {
                    m.put(&c.gpu, t, |i, o| self.tables.embed(toks[i], o))?;
                    p.mtp_read(m)?;
                    m.upto = pos + t;
                } else {
                    p.mtp_last(m)?;
                }
            }
            if let Some(n) = next.first() {
                let b = n.inbox.as_ref().unwrap();
                c.gpu.after(&b.taken[slot])?; // the next card has taken this slot's last chunk
                c.gpu.copy(b.buf[slot].ptr, c.sc.res.ptr, bytes)?;
                c.gpu.record(&c.sent[slot])?;
            }
        }
        self.flip ^= 1;
        self.tail = if tb == 4 || tb == 8 { Tail { pending: t, off: t, skip: 0, window: t, width: tb } } else { Tail::default() };
        Ok(())
    }
    /// Brings the recurrent states up to the last token.
    fn settle(&mut self) -> Result<()> {
        let np = std::mem::take(&mut self.tail.pending);
        if np > 0 {
            for c in &self.cards {
                c.gpu.bind()?;
                for (l, k) in c.layers.iter().zip(&c.caches) {
                    if let (Mixer::Gdn(w), Cache::Gdn { s, inp, .. }) = (&l.mixer, k) {
                        let i = &inp[self.flip];
                        launch!(c.gpu, "gdn_core_1", (32, 1), 128; s, i, np, i, &c.sc.proj, &w.dt, &w.a, &w.norm, &c.sc.mix_out, 0, 0)?;
                    }
                }
            }
        }
        Ok(())
    }

    /// Starts recording every layer's expert step, or ends it and returns the records. Slow: for checks.
    pub fn tap(&self, on: bool) -> Vec<MoeTap> {
        self.cards.iter().flat_map(|c| c.tap.replace(on.then(Vec::new)).unwrap_or_default()).collect()
    }
    // ------------------------------------------------------------ snapshots
    fn new_snapshot(&self) -> Result<Snapshot> {
        let bufs = self.cards.iter().map(|c| c.live(0).iter().map(|b| c.gpu.alloc(b.bytes)).collect()).collect::<Result<_>>()?;
        Ok(Snapshot { bufs, tail: Tail::default(), tokens: vec![], used: 0 })
    }
    /// Keeps the recurrent state as it is now, in place of the snapshot used longest ago.
    pub fn save(&mut self) -> Result<()> {
        if self.tokens.is_empty() || self.snaps.is_empty() {
            return Ok(());
        }
        self.settle()?;
        self.clock += 1;
        let i = match self.snaps.iter().position(|s| s.tokens == self.tokens) {
            Some(i) => i,
            None => (0..self.snaps.len()).min_by_key(|i| self.snaps[*i].used).unwrap(),
        };
        let s = &mut self.snaps[i];
        for (c, dst) in self.cards.iter().zip(&s.bufs) {
            c.gpu.bind()?;
            for (d, b) in dst.iter().zip(c.live(self.flip)) {
                c.gpu.copy(d.ptr, b.ptr, b.bytes)?;
            }
        }
        s.tail = Tail { window: 0, ..self.tail };
        s.tokens.clone_from(&self.tokens);
        s.used = self.clock;
        Ok(())
    }
    /// Goes to the longest known state that `toks` starts with (leaving at least one token to run) and returns its
    /// length. K/V written past it is simply overwritten.
    pub fn resume(&mut self, toks: &[i32]) -> Result<usize> {
        let fits = |t: &[i32]| !t.is_empty() && t.len() < toks.len() && toks.starts_with(t);
        // the K/V of a snapshot is only there while the live tokens still start with the snapshot's
        let best = (0..self.snaps.len())
            .filter(|i| fits(&self.snaps[*i].tokens) && self.tokens.starts_with(&self.snaps[*i].tokens))
            .max_by_key(|i| self.snaps[*i].tokens.len());
        let live = fits(&self.tokens).then_some(self.tokens.len()).unwrap_or(0);
        match best {
            Some(i) if self.snaps[i].tokens.len() > live => {
                self.clock += 1;
                self.snaps[i].used = self.clock;
                let s = &self.snaps[i];
                for (c, src) in self.cards.iter().zip(&s.bufs) {
                    c.gpu.bind()?;
                    for (b, d) in src.iter().zip(c.live(self.flip)) {
                        c.gpu.copy(d.ptr, b.ptr, b.bytes)?;
                    }
                }
                self.tokens.truncate(s.tokens.len());
                self.tail = s.tail;
                if let Some(m) = &mut self.cards.last_mut().unwrap().mtp {
                    m.upto = m.upto.min(self.tokens.len());
                }
            }
            _ if live > 0 => {}
            _ => self.reset()?,
        }
        Ok(self.tokens.len())
    }
}

impl Card {
    fn new(l: Loaded, cfg: &Config, first: bool, ctx: usize, chunk: usize) -> Result<Self> {
        let Loaded { gpu, layers, head, mtp } = l;
        let g = &gpu;
        let f = |per_token: usize| g.alloc(chunk * per_token * F);
        let cache = |attn: bool| -> Result<Cache> {
            Ok(if attn {
                Cache::Attn { k: g.zeros(ctx * 1024)?, v: g.zeros(ctx * 1024)?, idx_raw: g.zeros(ctx * 256)?, idx_pool: g.zeros(ctx * 64)? }
            } else {
                let (conv, inp) = (8192 * STW * F, WINDOW * GC * F);
                Cache::Gdn { s: g.zeros(32 * 128 * 128 * F)?, conv: [g.zeros(conv)?, g.zeros(conv)?], inp: [g.zeros(inp)?, g.zeros(inp)?] }
            })
        };
        let caches = layers.iter().map(|l| cache(cfg.attn[l.index])).collect::<Result<Vec<_>>>()?;
        let mtp = match mtp {
            Some(w) => Some(MtpMem {
                cache: cache(true)?,
                host: (0..MTP_FEED).map(|_| Pinned::new(chunk * N)).collect::<Result<_>>()?,
                fed: (0..MTP_FEED).map(|_| g.event()).collect::<Result<_>>()?,
                next: 0,
                e: f(N)?,
                x: f(4 * 2 * N)?,
                h0: g.zeros(D * F)?,
                logits: g.alloc(WINDOW * DRAFT_GROUPS.min(cfg.vocab.div_ceil(64)) * 64 * F)?,
                best: g.alloc(BEST)?,
                h_best: Pinned::new(2)?,
                upto: 0,
                w,
            }),
            None => None,
        };
        let jobs = chunk / 2 + 256;
        let sc = Scratch {
            res: f(D)?,
            xr: f(D)?,
            ssq: f(8)?,
            hc_p: f(4 * 320)?,
            inj: f(4)?,
            mixed: f(N)?,
            y: f(N)?,
            proj: f(12352)?,
            conv: f(GC)?,
            mix_out: f(4096)?,
            q: f(4096)?,
            att_a: f(2 * 4 * 8 * 256)?.max(g, 2 * WINDOW * ATTN_PARTS * 8 * 256 * F)?,
            att_ml: f(2 * 4 * 16)?.max(g, 2 * WINDOW * ATTN_PARTS * 16 * F)?,
            idx_y: f(640)?,
            idx_q: f(512)?,
            idx_sc: f(ctx / 4)?,
            idx_sel: f(512)?,
            rlog: f(4 * 320)?,
            sel: f(8)?,
            wsel: f(9)?,
            rows4: g.alloc(WINDOW * N * F)?,
            moe_h: g.alloc(jobs * FF * 16 * F)?,
            njobs: g.alloc(64)?,
            jexp: g.alloc(jobs * 4)?,
            jpair: g.alloc(jobs * 64)?,
            rows: f(N)?,
            jx: g.alloc(jobs * N * 16 * F)?,
            jy: f(8 * N)?,
            sh_gu: f(3 * FF)?,
            sh_y: f(N)?,
        };
        let ple = if first {
            let many = |n: usize| (0..FEED).map(|_| Pinned::new(n)).collect::<Result<Vec<_>>>();
            Some(PleMem {
                host_embd: many(chunk * N)?,
                host_ple: many(chunk * N)?,
                fed: (0..FEED).map(|_| g.event()).collect::<Result<_>>()?,
                embd: f(N)?,
                ple: f(N)?,
                ple_tb: f(N)?,
                proj: f(10240)?,
                gated: f(D)?,
                gn: f(D)?,
                hist: [g.zeros((8 + WINDOW) * D * F)?, g.zeros((8 + WINDOW) * D * F)?],
            })
        } else {
            None
        };
        let inbox = if first {
            None
        } else {
            Some(Inbox { buf: [f(D)?, f(D)?], taken: [g.event()?, g.event()?] })
        };
        let head = match head {
            Some(h) => {
                let rows = h.out.groups * 64;
                let all = WINDOW * rows;
                let o = Out { logits: g.alloc(all * F)?, rows: g.alloc(all * F)?, best: g.alloc(BEST)?, h_logits: Pinned::new(all)?, h_best: Pinned::new(2 * WINDOW)? };
                Some((h, o))
            }
            None => None,
        };
        let sent = [g.event()?, g.event()?];
        Ok(Card { gpu, layers, caches, sc, ple, inbox, sent, head, mtp, tap: RefCell::new(None) })
    }
    /// The recurrent state the next call reads.
    fn live(&self, flip: usize) -> Vec<&Buf> {
        let mut v: Vec<&Buf> = self.ple.iter().map(|p| &p.hist[flip]).collect();
        for c in &self.caches {
            if let Cache::Gdn { s, conv, .. } = c {
                v.extend([s, &conv[flip]]);
            }
        }
        v.extend(self.mtp.iter().map(|m| &m.h0));
        v
    }
    fn state(&self) -> Vec<&Buf> {
        let mut v = self.live(0);
        v.extend(self.live(1));
        v
    }

    /// This card's layers over T tokens. `mode`: how the residual starts (0: from the embeddings in `y`, 2: it is there).
    #[allow(clippy::too_many_arguments)]
    fn forward(&self, t: usize, tb: usize, pos: usize, mut mode: i32, flip: usize, tail: Tail, want: Want) -> Result<()> {
        let p = Pass { g: &self.gpu, sc: &self.sc, t, tb, tbs: t.div_ceil(tb), pos };
        for (l, cache) in self.layers.iter().zip(&self.caches) {
            p.layer(l, cache, mode, self.ple.as_ref(), flip, tail)?;
            mode = 1;
            if let Some(tap) = self.tap.borrow_mut().as_mut() {
                p.record_moe(l.index, &l.moe, tap)?;
            }
        }
        let Some((h, o)) = &self.head else {
            // the residual goes to the next card; which norm the launch applies to its by-product does not matter
            return p.combine(&self.layers[0].hc_mix, mode);
        };
        if want == Want::Nothing {
            // the draft layer reads the finished residual
            return if self.mtp.is_some() { p.combine(&h.hc, mode) } else { Ok(()) };
        }
        ensure!(tb != 16, "logits come from single tokens and windows");
        p.combine(&h.hc, mode)?;
        p.hc(&h.hc)?;
        p.mm(&h.out, 1, self.sc.mixed.ptr, o.logits.ptr)?;
        let n = h.out.groups * 64;
        p.argmax(&o.logits, n, -1, &o.best)?;
        // Pinned memory has a fixed address; the copies land before `sync` returns
        let hb = unsafe { std::slice::from_raw_parts_mut(o.h_best.as_ptr() as *mut i32, 2 * t) };
        p.g.get(hb, o.best.ptr)?;
        if want == Want::Logits {
            let hl = unsafe { std::slice::from_raw_parts_mut(o.h_logits.as_ptr() as *mut f32, n * t) };
            if tb > 1 {
                launch!(p.g, "logit_rows", (n / 64, 1), 64; &o.logits, tb, &o.rows, n, t)?;
            }
            p.g.get(hl, if tb > 1 { o.rows.ptr } else { o.logits.ptr })?;
        }
        Ok(())
    }
}

impl MtpMem {
    /// Sends T embeddings to `e`.
    fn put(&mut self, g: &Gpu, t: usize, f: impl Fn(usize, &mut [f32]) + Sync) -> Result<()> {
        let i = self.next % MTP_FEED;
        self.next += 1;
        self.fed[i].wait()?;
        let h = &mut self.host[i][..t * N];
        if t < 8 {
            h.chunks_exact_mut(N).enumerate().for_each(|(i, o)| f(i, o));
        } else {
            h.par_chunks_exact_mut(N).enumerate().for_each(|(i, o)| f(i, o));
        }
        g.put(self.e.ptr, &self.host[i][..t * N])?;
        g.record(&self.fed[i])
    }
    /// The draft after the call's i-th token and its share, to `h_best`.
    fn fetch(&mut self, g: &Gpu, i: usize) -> Result<()> {
        g.get(&mut self.h_best[..2], self.best.ptr + 8 * i as u64)?;
        g.sync()
    }
}

impl Buf {
    /// This buffer, or a new one when it holds less than `bytes`.
    fn max(self, g: &Gpu, bytes: usize) -> Result<Buf> {
        if self.bytes >= bytes { Ok(self) } else { g.alloc(bytes) }
    }
}

/// One call's shape, and the launches of each part of a layer.
struct Pass<'a> {
    g: &'a Gpu,
    sc: &'a Scratch,
    t: usize,
    tb: usize,
    tbs: usize,
    pos: usize,
}

impl Pass<'_> {
    fn k(&self, name: &str) -> String {
        format!("{name}_{}", self.tb)
    }
    /// One layer: the mixer, then the experts. `mode` as in `Card::forward`. The result is still to be combined.
    fn layer(&self, l: &Layer, cache: &Cache, mut mode: i32, ple: Option<&PleMem>, flip: usize, tail: Tail) -> Result<()> {
        if let Some(w) = &l.ple {
            self.combine(&l.hc_mix, mode)?;
            self.ple(w, ple.expect("the engram layer's card has its memory"), flip, tail)?;
            mode = 2;
        }
        self.combine(&l.hc_mix, mode)?;
        self.hc(&l.hc_mix)?;
        match (&l.mixer, cache) {
            (Mixer::Gdn(w), Cache::Gdn { s, conv, inp }) => self.gdn(w, s, conv, inp, flip, tail)?,
            (Mixer::Attn(w), Cache::Attn { k, v, idx_raw, idx_pool }) => self.attn(w, k, v, idx_raw, idx_pool)?,
            _ => unreachable!(),
        }
        self.combine(&l.hc_ffn, 1)?;
        self.hc(&l.hc_ffn)?;
        if self.tb == 16 { self.moe_many(&l.moe) } else { self.moe_few(&l.moe) }
    }
    /// y = m . x over the pass's tokens, the columns in `segs` separate products.
    fn mm(&self, m: &Mat, segs: usize, x: u64, y: u64) -> Result<()> {
        self.mm_of(m, m.groups, segs, self.tbs, x, y)
    }
    /// `mm` with only the matrix's first `groups` * 64 rows.
    fn mm_rows(&self, m: &Mat, groups: usize, x: u64, y: u64) -> Result<()> {
        self.mm_of(m, groups, 1, self.tbs, x, y)
    }
    fn mm_of(&self, m: &Mat, groups: usize, segs: usize, tbs: usize, x: u64, y: u64) -> Result<()> {
        let sbs = m.cols / segs / 256;
        let waves = match self.tb {
            1 | 4 | 8 if sbs % 8 == 0 => 8,
            1 => 4,
            4 | 8 if sbs % 4 == 0 => 4,
            4 => 2,
            16 if sbs % 4 == 0 => 4,
            _ => 1,
        };
        // up to 2048 rows: more waves, half the columns each
        if (self.tb == 4 || self.tb == 8) && sbs == 8 && groups * segs <= 32 && matches!(m.ty, 0 | 8 | 30) {
            return launch!(self.g, &format!("mf_{}_{}_16_2", m.ty, self.tb), (groups * segs, tbs), 1024; &m.buf, x, y, m.cols / segs, segs, groups);
        }
        ensure!(sbs % waves == 0, "no kernel for {} columns", m.cols);
        let name = format!("mm_{}_{}_{waves}", m.ty, self.tb);
        launch!(self.g, &name, (groups * segs, tbs), 64 * waves; &m.buf, x, y, m.cols / segs, segs, groups)
    }
    /// As `mm`, but may leave 4 partial sums, each over a quarter of 2048 columns: a small product of few tokens is faster
    /// so. Returns how many, 1 or 4.
    fn mm_parts(&self, m: &Mat, x: u64, y: u64) -> Result<usize> {
        if self.tb == 16 || m.cols != 2048 || !matches!(m.ty, 0 | 8 | 30) {
            self.mm(m, 1, x, y)?;
            return Ok(1);
        }
        launch!(self.g, &format!("mf_{}_{}_8_1", m.ty, self.tb), (m.groups * 4, 1), 512; &m.buf, x, y, 512usize, 4usize, m.groups)?;
        Ok(4)
    }
    /// Each token's best of n logits into `best`, and the probability token `share` (-1: none) gives its best.
    fn argmax(&self, v: &Buf, n: usize, share: i32, best: &Buf) -> Result<()> {
        let part = best.ptr + 256;
        launch!(self.g, &self.k("argmax"), (256, 1), 64; v, n, share, part)?;
        launch!(self.g, "argmax_all", (self.t, 1), 64; part, share, best)
    }
    /// 1 when the pass's tokens may be taken back.
    fn spec(&self) -> i32 {
        (self.tb == 4 || self.tb == 8) as i32
    }
    fn combine(&self, next: &Hc, mode: i32) -> Result<()> {
        let s = self.sc;
        launch!(self.g, &self.k("hc_combine"), (8, self.tbs), 256; &s.res, &s.y, &s.inj, &next.norm, &s.xr, &s.ssq, mode)
    }
    /// The mixer's input from the residual: `mixed`, and the weights `inj` its output goes back with.
    fn hc(&self, w: &Hc) -> Result<()> {
        let s = self.sc;
        self.mm(&w.down, 4, s.xr.ptr, s.hc_p.ptr)?;
        let block = if w.up.ty == 8 && self.spec() == 1 { 512 } else { 256 };
        launch!(self.g, &format!("hc_up_{}_{}", w.up.ty, self.tb), (32, self.tbs), block; &w.up.buf, &s.hc_p, &s.xr, &s.ssq, &s.mixed, &s.inj, &s.rows4)
    }
    fn gdn(&self, w: &Gdn, st: &Buf, conv: &[Buf; 2], inp: &[Buf; 2], flip: usize, tail: Tail) -> Result<()> {
        let (s, new, spec) = (self.sc, flip ^ 1, self.spec());
        let c = if self.tb == 16 { &s.conv } else { &inp[new] };
        self.mm(&w.qkvz, 1, s.mixed.ptr, s.proj.ptr)?;
        launch!(self.g, &self.k("gdn_conv"), (65, self.tbs), 128; &s.proj, &w.conv, &conv[flip], &conv[new], c, self.t, tail.off, spec)?;
        launch!(self.g, &self.k("gdn_core"), (32, 1), 128; st, &inp[flip], tail.pending, c, &s.proj, &w.dt, &w.a, &w.norm, &s.mix_out, self.t, spec)?;
        self.mm(&w.out, 1, s.mix_out.ptr, s.y.ptr)
    }
    /// Queries, and the tokens' entries in the attention's caches.
    fn attn_inputs(&self, w: &Attn, k: &Buf, v: &Buf, raw: &Buf, pool: &Buf) -> Result<()> {
        let (s, t, pos) = (self.sc, self.t, self.pos);
        self.mm(&w.qkv, 1, s.mixed.ptr, s.proj.ptr)?;
        self.mm(&w.idx, 1, s.mixed.ptr, s.idx_y.ptr)?;
        launch!(self.g, &self.k("attn_prep"), (20, t), 64; &s.proj, &w.q_norm, &w.k_norm, &s.q, k, v, pos)?;
        launch!(self.g, &self.k("idx_prep"), (5, t), 64; &s.idx_y, &w.idx_q_norm, &w.idx_k_norm, &s.idx_q, raw, pool, pos)
    }
    fn attn(&self, w: &Attn, k: &Buf, v: &Buf, raw: &Buf, pool: &Buf) -> Result<()> {
        let (s, t, pos) = (self.sc, self.t, self.pos);
        self.attn_inputs(w, k, v, raw, pool)?;
        let blocks = (pos + t) / 4;
        if blocks > 512 {
            let stride = blocks.next_multiple_of(64);
            launch!(self.g, "idx_score", (stride / 64, t), 64; &s.idx_q, pool, &s.idx_sc, stride, pos)?;
            launch!(self.g, "idx_sel", (t, 1), 1024; &s.idx_sc, stride, &s.idx_sel, pos)?;
        }
        let parts = if t <= WINDOW { ATTN_PARTS } else { 4 };
        launch!(self.g, "attn", (2 * parts, t), 64; &s.q, k, v, &s.idx_sel, pos, parts, &s.att_a, &s.att_ml)?;
        launch!(self.g, &self.k("attn_fin"), (16, t), 64; &s.att_a, &s.att_ml, &s.proj, &s.mix_out, parts)?;
        self.mm(&w.out, 1, s.mix_out.ptr, s.y.ptr)
    }
    fn route(&self, w: &Moe) -> Result<()> {
        let s = self.sc;
        let parts = self.mm_parts(&w.router, s.mixed.ptr, s.rlog.ptr)?;
        launch!(self.g, &self.k("route"), (self.t, 1), 64; &s.rlog, &s.sel, &s.wsel, parts)
    }
    fn record_moe(&self, layer: usize, w: &Moe, tap: &mut Vec<MoeTap>) -> Result<()> {
        let (s, t, tb, padded) = (self.sc, self.t, self.tb, self.tbs * self.tb);
        let mut sel = vec![0i32; t * 8];
        let (mut router, mut input, mut output) = (vec![0f32; padded * 320], vec![0f32; padded * N], vec![0f32; padded * N]);
        self.g.get(&mut sel, s.sel.ptr)?;
        self.mm(&w.router, 1, s.mixed.ptr, s.rlog.ptr)?;   // whole sums: `route` may have used partial ones
        self.g.get(&mut router, s.rlog.ptr)?;
        self.g.get(&mut input, s.mixed.ptr)?;
        self.g.get(&mut output, s.y.ptr)?;
        self.g.sync()?;
        for i in 0..t {
            let row = |v: &[f32], c: usize, take: usize| (0..take).map(|k| v[((i / tb) * c + k) * tb + i % tb]).collect::<Vec<_>>();
            tap.push(MoeTap {
                token: self.pos + i,
                layer,
                sel: sel[i * 8..][..8].to_vec(),
                router: row(&router, 320, 256),
                input: row(&input, N, N),
                output: row(&output, N, N),
            });
        }
        Ok(())
    }
    fn moe_few(&self, w: &Moe) -> Result<()> {
        let (s, t, tb) = (self.sc, self.t, self.tb);
        self.route(w)?;
        let sh_up = w.sh_gu.buf.ptr + w.sh_up_off;
        if tb > 1 {
            let (gu, down) = (format!("moe_guw_{}_{}", w.gate.ty, w.sh_gu.ty), format!("moe_downw_{}_{}", w.down.ty, w.sh_down.ty));
            let jobs = 8 * t + t.div_ceil(4);
            launch!(self.g, &gu, (jobs * 8, 1), 512; &w.gate.buf, &w.up.buf, &w.sh_gu.buf, sh_up, &s.sel, &s.rows4, &s.moe_h, t)?;
            launch!(self.g, &down, (32, jobs), 128; &w.down.buf, &w.sh_down.buf, &s.sel, &s.moe_h, &s.jy, t)?;
            return launch!(self.g, "moe_sumw", (32, t), 64; &s.jy, &s.wsel, &s.y, tb);
        }
        launch!(self.g, &format!("moe_gu1_{}_{}", w.gate.ty, w.sh_gu.ty), (9 * 8, 1), 512; &w.gate.buf, &w.up.buf, &w.sh_gu.buf, sh_up, &s.sel, &s.mixed, &s.moe_h)?;
        launch!(self.g, &format!("moe_down1_{}_{}", w.down.ty, w.sh_down.ty), (32, 1), 576; &w.down.buf, &w.sh_down.buf, &s.sel, &s.wsel, &s.moe_h, &s.y)
    }
    fn moe_many(&self, w: &Moe) -> Result<()> {
        let (s, t) = (self.sc, self.t);
        self.route(w)?;
        // at most this many jobs of 16; a block past the real count leaves at once
        let jobs = t / 2 + (t * 8).min(256);
        launch!(self.g, "moe_jobs", (1, 1), 256; &s.sel, t, &s.njobs, &s.jexp, &s.jpair)?;
        launch!(self.g, "to_rows16", (N / 64, self.tbs), 64; &s.mixed, &s.rows, N)?;
        launch!(self.g, "moe_gather", (32, jobs), 64; &s.rows, &s.njobs, &s.jpair, &s.jx)?;
        launch!(self.g, &format!("moe_gu16_{}", w.gate.ty), (8, jobs), 256; &w.gate.buf, &w.up.buf, &s.njobs, &s.jexp, &s.jx, &s.moe_h)?;
        launch!(self.g, &format!("moe_down16_{}", w.down.ty), (32, jobs), 64; &w.down.buf, &s.njobs, &s.jexp, &s.jpair, &s.moe_h, &s.jy)?;
        let h = s.sh_gu.f(self.tbs * 16 * 2 * FF);
        self.mm(&w.sh_gu, 1, s.mixed.ptr, s.sh_gu.ptr)?;
        launch!(self.g, "swiglu16", (8, self.tbs), 64; &s.sh_gu, h)?;
        self.mm(&w.sh_down, 1, h, s.sh_y.ptr)?;
        launch!(self.g, "moe_sum16", (32, self.tbs), 64; &s.jy, &s.sh_y, &s.wsel, &s.y, t)
    }
    fn ple(&self, w: &Ple, m: &PleMem, flip: usize, tail: Tail) -> Result<()> {
        let (s, t) = (self.sc, self.t);
        launch!(self.g, &self.k("to_tb"), (N / 64, self.tbs), 64; &m.ple, &m.ple_tb, N, t)?;
        self.mm(&w.kv, 1, m.ple_tb.ptr, m.proj.ptr)?;
        launch!(self.g, &self.k("ple_gate"), (4, t), 64; &m.proj, &s.res, &w.norm_key, &w.norm_query, &w.norm_conv, &m.gated, &m.gn)?;
        launch!(self.g, &self.k("ple_conv"), (D / 64, t), 64; &m.gated, &m.gn, &w.conv, &m.hist[flip], &m.hist[flip ^ 1], &s.res, t, tail.skip, self.spec())
    }
    /// The draft layer's residual from T embeddings in `e` and the hidden states before them: rows of `res`, stored in
    /// blocks of from.0 tokens, beginning at row from.1 (-1: `h0`, then row 0).
    fn mtp_in(&self, m: &MtpMem, from: (usize, i32)) -> Result<()> {
        launch!(self.g, &self.k("mtp_in"), (5, self.t), 64; &m.e, &self.sc.res, from.0, from.1, &m.h0, &m.w.enorm, &m.w.hnorm, &m.x)?;
        self.mm_of(&m.w.eh, m.w.eh.groups, 1, 4 * self.tbs, m.x.ptr, self.sc.res.ptr)
    }
    /// Keeps the hidden state of the pass's last token.
    fn mtp_last(&self, m: &MtpMem) -> Result<()> {
        launch!(self.g, "take_row", (D / 64, 1), 64; &self.sc.res, self.tb, self.t - 1, &m.h0)
    }
    /// Takes the tokens the model has just read into the draft layer's cache: its attention's inputs, no more.
    fn mtp_read(&self, m: &MtpMem) -> Result<()> {
        let (s, l) = (self.sc, &m.w.layer);
        launch!(self.g, &self.k("mtp_in"), (5, self.t), 64; &m.e, &s.res, self.tb, -1, &m.h0, &m.w.enorm, &m.w.hnorm, &m.x)?;
        self.mtp_last(m)?;
        self.mm_of(&m.w.eh, m.w.eh.groups, 1, 4 * self.tbs, m.x.ptr, s.res.ptr)?;
        self.combine(&l.hc_mix, 2)?;
        self.hc(&l.hc_mix)?;
        let (Mixer::Attn(w), Cache::Attn { k, v, idx_raw, idx_pool }) = (&l.mixer, &m.cache) else { unreachable!() };
        self.attn_inputs(w, k, v, idx_raw, idx_pool)
    }
}
