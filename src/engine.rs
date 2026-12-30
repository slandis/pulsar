//! Runs tokens through the model, one sequence at a time, the layers spread over the cards as a pipeline.
//!
//! Two shapes share the kernels: decoding (one token, TB 1) and reading a prompt (chunks of up to `chunk` tokens in
//! blocks of 16). While a prompt is read the cards overlap: card 1 works on chunk i while card 0 is on chunk i + 1.
use crate::dflash::{self, Dflash};
use crate::engram::Tables;
use crate::gguf::Gguf;
use crate::hip::{Arg, Buf, Event, Gpu, Pinned};
use crate::launch;
use crate::model::{self, Attn, Config, Gdn, Hc, Home, Layer, Loaded, Mat, Mixer, Moe, Ple, Rows, Share, geo};
use anyhow::{Context, Result, bail, ensure};
use rayon::prelude::*;
use std::cell::{Cell, RefCell};

const F: usize = 4; // bytes of an f32
const INBOX: usize = 2; // chunks of one conversation that can wait between two cards
const FEED: usize = 3; // chunks of host input in flight
const ATTN_PARTS: usize = 16;
const CHUNK_ROOT: f32 = 48.0; // tokens: see `chunk_for`; 32 read 1024 tokens 5% slower, 64 256 tokens 4% (2026-12-26)
const CHUNK_ROOT_HOMED: f32 = 80.0; // where experts are copied from system RAM: larger chunks share more copies
const MTP_FEED: usize = 6; // the same for the draft layer, whose card runs behind the first

/// The most tokens one window takes: the current one and its drafts.
pub const WINDOW: usize = 8;
/// The most the draft layer adds; longer windows are for text copied from the context.
pub const CHAIN: usize = 3;
/// The fewest slots a layer's experts can take turns in: a third of them (see `cache_plan`), and the few `open_slots` may leave empty.
fn least_slots() -> usize {
    (geo().experts + geo().topk).div_ceil(3)
}
/// Memory the experts' slots leave free on a card.
const SPARE: usize = 300 << 20;
/// Blocks that copy experts from system RAM.
const FETCHERS: usize = 256;
/// The same for copies beside other work: more of them hold that work up, as it shares their compute units' way to memory.
const SIDE_FETCHERS: usize = 8;
/// The kernels' width for a window of n tokens.
fn width(n: usize) -> usize {
    if n <= 4 { 4 } else { 8 }
}
/// Drafts come from the output matrix's first 64 * this rows: BPE ids are in order of merging, so the common tokens are there.
const DRAFT_GROUPS: usize = 1536;
/// Bytes of an `argmax` result: the tokens' pairs, then the kernel's working space.
const BEST: usize = 256 + 256 * WINDOW * 16;
/// Past inputs a convolution keeps (kernels: STW).
const STW: usize = 11;

/// What a layer keeps between tokens.
enum Cache {
    Gdn {
        /// [value heads][128][128]
        s: Buf,
        /// the convolution's last inputs, [channels][STW]; the two swap roles every call
        conv: [Buf; 2],
        /// the last window's inputs to the recurrence, [WINDOW][GC], until it is known which tokens stay; swap likewise
        inp: [Buf; 2],
    },
    Attn { k: Buf, v: Buf, idx_raw: Buf, idx_pool: Buf },
}

impl Cache {
    fn new(g: &Gpu, attn: bool, ctx: usize) -> Result<Self> {
        Ok(if attn {
            Cache::Attn { k: g.zeros(ctx * 1024)?, v: g.zeros(ctx * 1024)?, idx_raw: g.zeros(ctx * 256)?, idx_pool: g.zeros(ctx * 64)? }
        } else {
            let (conv, inp) = (geo().conv() * STW * F, WINDOW * geo().gc() * F);
            Cache::Gdn { s: g.zeros(geo().vheads * 128 * 128 * F)?, conv: [g.zeros(conv)?, g.zeros(conv)?], inp: [g.zeros(inp)?, g.zeros(inp)?] }
        })
    }
}
/// The engram layer's past inputs; the two swap roles every call.
fn new_hist(g: &Gpu) -> Result<[Buf; 2]> {
    Ok([g.zeros((8 + WINDOW) * geo().d * F)?, g.zeros((8 + WINDOW) * geo().d * F)?])
}

/// Activations, sized for one chunk.
struct Scratch {
    res: Buf,
    xr: Buf,
    ssq: Buf,
    hc_p: Buf,
    /// hc_step's barrier count (kernels/engine.hip `grid_bar`): only grows
    bar: Buf,
    /// kernels/wide.h: moe_guq's parts, then its counts, which start at 0 (GUQ_WORDS)
    guq: Buf,
    /// moe_down2's two halves of y, and its counts a row group (they only grow, by 2 a launch)
    down_half: Buf,
    down_cnt: Buf,
    /// the products with the rows of `inject`, and with those of beta and alpha, where they are matrices of their own
    hc_i: Buf,
    ba: Buf,
    inj: Buf,
    mixed: Buf,
    y: Buf,
    /// projections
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
    /// the picks' slots, for experts that take turns on the card
    place: Buf,
    /// Between the card's two streams, see `moe_many`.
    turns: Vec<Event>,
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
    /// a product's input in 16 bits, and its scales
    xh: Buf,
    xs: Buf,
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

/// What a card adds to the DFlash drafter's input.
struct TapMem {
    w: dflash::Taps,
    /// the tapped layers' rows side by side, [tb][taps][N][TB]
    x: Buf,
    /// the sum over the taps up to this card, [tb][N][TB]
    feat: Buf,
    own: Buf,
}

/// Host memory through which the cards hand each other a window's tokens (kernels/share.h): box and flag 0 for the card whose
/// layer runs, c + 1 for the answer of card c.
struct Exchange {
    boxes: Pinned<f32>,
    flags: Pinned<i32>,
    bad: Pinned<i32>,
    seq: Cell<i32>,
}
const BOX: usize = 1024 + WINDOW * 2048;
const FLAG: usize = 1024;

/// What the cards share when every one of them runs its rows of every expert for a single token (kernels/rows.h).
struct Crew {
    /// each card's mailbox
    boxes: [u64; 4],
    bad: Pinned<i32>,
    seq: Cell<i32>,
}

/// A card's mailbox, and where it runs its rows of another card's layer.
struct RowMem {
    mb: Buf,
    /// the mailboxes of all cards
    bx: Buf,
    sel: Buf,
    ws: Buf,
}
impl RowMem {
    fn new(g: &Gpu) -> Result<Self> {
        let z = geo();
        let picks = z.topk + 1;
        // kernels/rows.h: MB_WORDS
        let mb = g.alloc_uncached((2 * z.n + 128 + picks * z.ff + 4 + 4 * picks * z.ff / 128 + 4 * z.n / 64 + 64) * F)?;
        g.zero(&mb)?;
        Ok(Self { mb, bx: g.alloc(4 * 8)?, sel: g.alloc(64 * F)?, ws: g.alloc(64 * F)? })
    }
}

/// A card of a pair (`--pairs`): its mailbox, which the other card writes into, and where to write into the other's
/// (kernels/pair.h).
struct PairMem {
    /// 0 or 1: which half of a product's row groups this card makes
    k: usize,
    mb: Buf,
    far: u64,
    /// values a half of the mailbox
    r: usize,
    seq: Cell<i32>,
    bad: u64,
    /// a window's picks with the other card's struck
    sel: Buf,
    /// recorded after this card has sent the other the states of its half of the layers (`sync_pairs`)
    synced: Event,
}
impl PairMem {
    /// The next exchange's count, and where its values and flags lie in a mailbox at a given address.
    fn next(&self) -> (i32, impl Fn(u64) -> u64, impl Fn(u64) -> u64) {
        let seq = self.seq.get().wrapping_add(1);
        self.seq.set(seq);
        let (s, r) = ((seq & 1) as usize, self.r);
        (seq, move |b: u64| b + (s * r * F) as u64, move |b: u64| b + ((2 * r + s * r / 64) * F) as u64)
    }
    fn new(g: &Gpu, k: usize, r: usize, bad: u64) -> Result<Self> {
        let mb = g.alloc_uncached(2 * (r + r / 64) * F)?;
        g.zero(&mb)?;
        let sel = g.alloc(WINDOW * geo().topk * F)?;
        Ok(Self { k, mb, far: 0, r, seq: Cell::new(0), bad, sel, synced: g.event()? })
    }
}

/// All cards at work on the experts of one card's layers: with `x` a window's, with `crew` a single token's.
struct Team<'a> {
    x: Option<&'a Exchange>,
    crew: Option<&'a Crew>,
    cards: usize,
    home: usize,
    /// the home card's own rows, with `crew`
    me: Option<&'a Card>,
    others: Vec<(usize, &'a Card)>,
}

struct Inbox {
    /// INBOX for every conversation
    /// in system RAM
    buf: Vec<Pinned<f32>>,
    /// the sum over the drafter's taps so far
    feat: Option<Vec<Pinned<f32>>>,
    /// recorded by this card once it has copied a chunk out
    taken: Vec<Event>,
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
    sent: Vec<Event>,
    /// last card
    head: Option<(model::Head, Out)>,
    mtp: Option<MtpMem>,
    taps: Option<TapMem>,
    /// last card
    dflash: Option<Dflash>,
    /// by layer: this card's experts of other cards' layers
    shares: Vec<Option<Share>>,
    /// by layer, all of them: this card's rows of the experts, and where it runs them (`Crew`)
    rows: Vec<Rows>,
    rmem: Option<RowMem>,
    pair: Option<PairMem>,
    tap: RefCell<Option<Vec<MoeTap>>>,
}

/// One token's pass through one layer's experts, recorded for checks.
pub struct MoeTap {
    pub token: usize,
    pub layer: usize,
    /// The picks; where the cards share a window's experts out, only this card's own, and -1.
    pub sel: Vec<i32>,
    pub router: Vec<f32>,
    pub input: Vec<f32>,
    pub output: Vec<f32>,
}

/// Time of a window of 1 to 8 tokens, next to a single token's (`drafts` prints them in ms).
const COST: [f32; WINDOW] = [1.0, 1.49, 1.52, 1.59, 1.96, 2.08, 2.12, 2.14];
/// The same with the experts on three cards.
const COST_SPLIT: [f32; WINDOW] = [1.0, 1.37, 1.39, 1.39, 1.73, 1.86, 1.88, 1.88];
/// Tokens the engine writes in the time of a single token's pass, about: what a longer window must beat.
const RATE: f32 = 1.6;
/// The DFlash drafter is surer than it is right: of drafts it gives a chance p together, p^OVERSURE stand.
const OVERSURE: f32 = 1.6;

/// Where drafts come from: the draft layer, the text so far, the DFlash drafter.
#[derive(Clone, Copy, Default, PartialEq)]
pub enum By {
    #[default]
    Layer,
    Copied,
    Block,
}

/// Drafts for a window.
#[derive(Default)]
pub struct Guess {
    pub tokens: Vec<i32>,
    pub by: By,
    /// the chance each draft was given
    pub shares: Vec<f32>,
}

/// One conversation's memory on one card: trades places with the fields of `Card` that bear the same names.
struct Part {
    caches: Vec<Cache>,
    hist: Option<[Buf; 2]>,
    /// the draft layer's cache, its `h0` and `upto`
    mtp: Option<(Cache, Buf, usize)>,
    rings: Option<dflash::Rings>,
}

/// A conversation that is not the selected one: what `Engine` holds of the selected one in the fields named alike.
struct Parked {
    slot: usize,
    parts: Vec<Part>,
    tokens: Vec<i32>,
    tap_from: usize,
    flip: usize,
    tail: Tail,
    flight: Option<Flight>,
}

/// A pass on its way through the cards.
#[derive(Clone, Copy)]
struct Flight {
    t: usize,
    tb: usize,
    pos: usize,
    want: Want,
    /// where it waits between two cards, and its host buffers
    inbox: usize,
    feed: usize,
    flip: usize,
    tail: Tail,
    tapped: bool,
    /// the last card has its work too
    landing: bool,
}

/// A copy of the recurrent state after `pos` tokens, on the cards. K/V needs none: it is stored by position.
struct Snapshot {
    /// other conversations are expected to start like this one up to here
    shared: bool,
    bufs: Vec<Vec<Buf>>,
    tail: Tail,
    tokens: Vec<i32>,
    used: u64,
}

pub struct Engine {
    /// prepares the input; loading uses rayon's own pool, with every core
    pool: rayon::ThreadPool,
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
    /// run the DFlash drafter where the draft layer gives its first draft at least this chance
    pub block_from: f32,
    /// tokens before this position are not shown to the DFlash drafter: it would not see them any more when it is used
    tap_from: usize,
    cards: Vec<Card>,
    /// windows of at least this many tokens run their experts on all cards
    pub split_from: usize,
    exchange: Option<Exchange>,
    crew: Option<Crew>,
    /// the cards are two pairs: [0, 1] and [2, 3], each handing on to its like in the next pair
    pairs: bool,
    pair_bad: Pinned<i32>,
    /// with `pairs`: the tokens read on four stages since the cards of each pair last swapped their halves' states
    pair_dirty: Option<std::ops::Range<usize>>,
    tables: Tables,
    /// the tokens the caches hold
    tokens: Vec<i32>,
    flip: usize,
    tail: Tail,
    seq: usize,
    /// the selected conversation; the fields above and the cards' caches are its own
    slot: usize,
    parked: Vec<Parked>,
    /// its pass that has yet to run on the last card
    flight: Option<Flight>,
    /// when each conversation was last selected
    used: Vec<u64>,
    /// no other conversation has work on the cards, so a window may use all of them at once
    pub alone: bool,
    snaps: Vec<Snapshot>,
    clock: u64,
}

pub struct Options {
    pub max_ctx: Option<usize>,
    pub chunk: usize,
    pub engram_in_ram: bool,
    /// threads that prepare the input while reading and writing
    pub threads: usize,
    /// waits for the cards sleep instead of spinning
    pub low_cpu: bool,
    pub snapshots: usize,
    /// conversations that can be under way at once, each with its own context
    pub parallel: usize,
    /// see `Engine`; the draft layer is loaded unless `drafts` is 0
    pub drafts: usize,
    pub draft_min: f32,
    pub draft_gain: f32,
    pub lookup: usize,
    pub block_from: f32,
    /// 0: the experts stay with their layers
    pub split_from: usize,
    /// single tokens run every layer's experts on all cards, each card a quarter of their rows (kernels/rows.h)
    pub rows: bool,
    /// four cards in two pairs (`PairMem`)
    pub pairs: bool,
}

/// What `Engine::step` should bring back.
#[derive(Clone, Copy, PartialEq)]
pub enum Want {
    Nothing,
    Best,
    Logits,
}

/// How many tokens two texts have in common at their start.
pub fn same(a: &[i32], b: &[i32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

/// Whether a conversation of `toks` can go on from the state after `known`.
fn fits(known: &[i32], toks: &[i32]) -> bool {
    !known.is_empty() && known.len() < toks.len() && toks.starts_with(known)
}

/// Device bytes a position costs on a card with `attn` attention layers.
fn ctx_bytes(attn: usize) -> usize {
    attn * (2 * 1024 + 256 + 64)
}

impl Engine {
    pub fn load(g: &Gguf, mg: Option<&Gguf>, df: Option<&Gguf>, gpus: Vec<Gpu>, opt: &Options) -> Result<Self> {
        let mut cfg = Config::read(g)?;
        if let Some(m) = mg {
            cfg.draft_from(m)?;
        }
        let cfg = cfg;
        ensure!(opt.chunk >= 16 && opt.chunk % 16 == 0 && opt.chunk <= 2048, "the chunk must be a multiple of 16, 16 to 2048");
        // the table and the weights load side by side
        let (tables, loaded) = std::thread::scope(|s| {
            let t = s.spawn(|| Tables::load(g, &cfg, opt.engram_in_ram));
            let l = model::load(g, &cfg, gpus, (opt.drafts > 0 && cfg.mtp).then_some(mg.unwrap_or(g)), df, opt.split_from > 0, opt.rows, opt.pairs, opt.parallel);
            (t.join().expect("the engram loader panicked"), l)
        });
        let (tables, loaded) = (tables?, loaded?);
        let max_ctx = Self::choose_ctx(&cfg, &loaded, opt)?;
        let n = loaded.len();
        let exchange = if loaded.iter().all(|l| !l.shares.is_empty()) {
            Some(Exchange { boxes: Pinned::new((n + 1) * BOX)?, flags: Pinned::new((n + 1) * FLAG)?, bad: Pinned::new(1)?, seq: Cell::new(0) })
        } else {
            None
        };
        let crew = if loaded.iter().all(|l| !l.rows.is_empty()) {
            let all: Vec<&Gpu> = loaded.iter().map(|l| &l.gpu).collect();
            for g in &all {
                ensure!(g.peers(&all)?, "card {} cannot reach the others' memory, which splitting the experts' rows needs", g.dev);
            }
            Some(Crew { boxes: [0; 4], bad: Pinned::new(1)?, seq: Cell::new(0) })
        } else {
            None
        };
        let mut cards = loaded.into_iter().enumerate().map(|(i, l)| Card::new(l, &cfg, i == 0 || (opt.pairs && i == 1), i > 0, max_ctx, opt.chunk, opt.parallel, &tables)).collect::<Result<Vec<_>>>()?;
        let pair_bad = Pinned::new(1)?;
        if opt.pairs {
            let r = cfg.vocab.next_multiple_of(64).max(1 << 14);
            for (i, c) in cards.iter_mut().enumerate() {
                c.pair = Some(PairMem::new(&c.gpu, i % 2, r, pair_bad.as_ptr() as u64)?);
            }
            for i in (0..4).step_by(2) {
                let (a, b) = (&cards[i].gpu, &cards[i + 1].gpu);
                ensure!(a.peers(&[b])? && b.peers(&[a])?, "cards {} and {} cannot reach each other's memory, which --pairs needs", a.dev, b.dev);
                let (ma, mb) = (cards[i].pair.as_ref().unwrap().mb.ptr, cards[i + 1].pair.as_ref().unwrap().mb.ptr);
                cards[i].pair.as_mut().unwrap().far = mb;
                cards[i + 1].pair.as_mut().unwrap().far = ma;
            }
        }
        let mut crew = crew;
        if let Some(w) = &mut crew {
            for (b, c) in w.boxes.iter_mut().zip(&cards) {
                *b = c.rmem.as_ref().unwrap().mb.ptr;
            }
            for c in &cards {
                c.gpu.put(c.rmem.as_ref().unwrap().bx.ptr, &w.boxes)?;
                c.gpu.sync()?;
            }
        }
        for c in &mut cards {
            c.gpu.loaded(opt.low_cpu)?;
            if geo().flash {
                c.gpu.open_side()?;
            }
        }
        let pool = rayon::ThreadPoolBuilder::new().num_threads(opt.threads).thread_name(|i| format!("input {i}")).build()?;
        let mut e = Engine { cfg, pool, max_ctx, chunk: opt.chunk, drafts: opt.drafts, draft_min: opt.draft_min, draft_gain: opt.draft_gain, lookup: opt.lookup, block_from: opt.block_from, tap_from: 0, split_from: opt.split_from, exchange, crew, pairs: opt.pairs, pair_bad, pair_dirty: None, cards, tables, tokens: vec![], flip: 0, tail: Tail::default(), seq: 0, slot: 0, parked: vec![], flight: None, used: vec![0; opt.parallel], alone: true, snaps: vec![], clock: 0 };
        for slot in 1..opt.parallel {
            let parts = e.cards.iter().map(|c| c.part(&e.cfg, max_ctx)).collect::<Result<_>>()?;
            e.parked.push(Parked { slot, parts, tokens: vec![], tap_from: 0, flip: 0, tail: Tail::default(), flight: None });
        }
        e.sync()?;
        for _ in 0..opt.snapshots {
            match e.new_snapshot() {
                Ok(s) => e.snaps.push(s),
                Err(_) => break, // VRAM is full: fewer snapshots
            }
        }
        for c in &mut e.cards {
            c.open_slots()?;
        }
        e.sync()?;
        eprintln!("{n} card(s), {} conversation(s) at once, context {max_ctx} tokens each, prompt chunk {}, {} snapshots", opt.parallel, opt.chunk, e.snaps.len());
        Ok(e)
    }
    fn choose_ctx(cfg: &Config, cards: &[Loaded], opt: &Options) -> Result<usize> {
        // `usual`: what leaves the experts that take turns a few more slots than half
        // `half`: what leaves room for half of them, as fewer make everything slower
        let (mut most, mut half, mut usual) = (usize::MAX, usize::MAX, usize::MAX);
        // beside the context and the experts
        let fixed = |c: &Loaded, chunk: usize, snapshots: usize, parallel: usize| {
            // activations: ~210 KiB a chunk token; snapshots: ~2.2 MiB a layer; half as much again for the larger model
            let b = chunk * ((230 << 10) + if c.mtp.is_some() { 76 << 10 } else { 0 } + if c.taps.is_some() { 100 << 10 } else { 0 }) + (snapshots * c.layers.len() * 9 / 4 + 512) * (1 << 20)
                // each further conversation: its recurrent states, the drafter's rings
                + (parallel - 1) * (c.layers.len() * (7 << 19) + if c.dflash.is_some() { 4 * dflash::ring_bytes() } else { 0 });
            if geo().flash { b * 3 / 2 + SPARE } else { b }
        };
        // a card that is too small whatever the options, its free memory, and the least it needs
        let mut small = None;
        for (i, c) in cards.iter().enumerate() {
            let attn = c.layers.iter().filter(|l| cfg.attn[l.index]).count() + c.mtp.is_some() as usize;
            let room = c.gpu.mem()?.0;
            let free = room.saturating_sub(fixed(c, opt.chunk, opt.snapshots, opt.parallel));
            let each: usize = c.layers.iter().chain(c.mtp.iter().map(|m| &m.layer)).filter_map(|l| l.moe.home.as_ref()).map(|h| h.each()).sum();
            let beside = |slots: usize| free.saturating_sub(slots * each) / (opt.parallel * ctx_bytes(attn) + opt.chunk);
            // the index scores take a quarter float a position for every chunk token
            most = most.min(beside(least_slots()));
            half = half.min(beside(geo().experts / 2));
            usual = usual.min(beside(geo().experts * 9 / 16));
            let least = fixed(c, 16, 0, 1) + least_slots() * each + 2048 * (ctx_bytes(attn) + 16);
            if least > room && small.is_none() {
                small = Some((i, room, least, each > 0));
            }
        }
        let most = (most / 1024 * 1024).min(cfg.ctx_train);
        if most < if opt.max_ctx.is_some() { 1024 } else { 2048 } {
            let gib = |b: usize| b as f64 / (1u64 << 30) as f64;
            match small {
                Some((i, room, least, homed)) => bail!(
                    "the model does not fit on {} card(s): card {i} has {:.1} GiB free beside its weights and needs at least {:.1} GiB, for {}a short context and buffers. Use more cards (--gpus)",
                    cards.len(), gib(room), gib(least), if homed { "a third of its layers' experts, " } else { "" }
                ),
                None => bail!("no VRAM left for a context: use a smaller --parallel, --snapshots or --chunk"),
            }
        }
        match opt.max_ctx {
            Some(c) if c > most => bail!("a context of {c} tokens does not fit; at most {most} for each of {} conversation(s) with these cards and a chunk of {}", opt.parallel, opt.chunk),
            Some(c) => Ok(c.max(1024).next_multiple_of(1024)),
            None => {
                // a longer one would take the place of experts, but a short one is of little use
                let half = (half / 1024 * 1024).min(most);
                let most = if half >= 2048 { half } else { most };
                Ok(if geo().flash { (usual / 1024 * 1024).clamp(most.min(16384), most.min(65536)) } else { most.min(131072) })
            }
        }
    }

    /// Tokens the caches hold.
    pub fn len(&self) -> usize {
        self.tokens.len()
    }
    pub fn reset(&mut self) -> Result<()> {
        if let Some(x) = &mut self.exchange {
            x.bad[0] = 0;
        }
        if let Some(w) = &mut self.crew {
            w.bad[0] = 0;
        }
        self.pair_bad[0] = 0;
        self.pair_dirty = None;
        self.flight = None;
        self.tokens.clear();
        self.tap_from = 0;
        self.flip = 0;
        self.tail = Tail::default();
        for c in &mut self.cards {
            c.gpu.bind()?;
            if let Some(m) = &mut c.mtp {
                m.upto = 0;
            }
            if let Some(d) = &mut c.dflash {
                d.reset();
            }
            for b in c.state() {
                c.gpu.zero(b)?;
            }
        }
        Ok(())
    }

    pub fn parallel(&self) -> usize {
        self.used.len()
    }
    /// Makes conversation `slot` the one the other calls are about. Work already handed to the cards goes on.
    pub fn select(&mut self, slot: usize) {
        use std::mem::swap;
        self.clock += 1;
        self.used[slot] = self.clock;
        let Some(p) = self.parked.iter_mut().find(|p| p.slot == slot) else { return };
        for (c, q) in self.cards.iter_mut().zip(&mut p.parts) {
            swap(&mut c.caches, &mut q.caches);
            if let (Some(a), Some(b)) = (&mut c.ple, &mut q.hist) {
                swap(&mut a.hist, b);
            }
            if let (Some(a), Some(b)) = (&mut c.mtp, &mut q.mtp) {
                swap(&mut a.cache, &mut b.0);
                swap(&mut a.h0, &mut b.1);
                swap(&mut a.upto, &mut b.2);
            }
            if let (Some(a), Some(b)) = (&mut c.dflash, &mut q.rings) {
                swap(&mut a.rings, b);
            }
        }
        swap(&mut self.slot, &mut p.slot);
        swap(&mut self.tokens, &mut p.tokens);
        swap(&mut self.tap_from, &mut p.tap_from);
        swap(&mut self.flip, &mut p.flip);
        swap(&mut self.tail, &mut p.tail);
        swap(&mut self.flight, &mut p.flight);
    }
    /// The tokens conversation `slot` holds.
    fn live_of(&self, slot: usize) -> &[i32] {
        if slot == self.slot { &self.tokens } else { &self.parked.iter().find(|p| p.slot == slot).unwrap().tokens }
    }
    /// The conversation of `free` that `toks` goes on with; when it is a new one, the one left alone longest. A beginning that
    /// is only shared does not count: `resume` copies it, and the conversation it came from can go on too.
    pub fn slot_for(&self, toks: &[i32], free: &[usize]) -> Option<usize> {
        let own = |slot: usize| {
            let live = self.live_of(slot);
            let saved = self.snaps.iter().filter(|s| !s.shared && fits(&s.tokens, toks) && live.starts_with(&s.tokens)).map(|s| s.tokens.len()).max().unwrap_or(0);
            if fits(live, toks) { live.len() } else { saved }
        };
        free.iter().copied().max_by_key(|s| (own(*s), std::cmp::Reverse(self.used[*s])))
    }
    /// How many tokens at the start of `toks` some conversation holds, whether or not there is a state to go on from.
    pub fn common(&self, toks: &[i32]) -> usize {
        (0..self.used.len()).map(|s| same(self.live_of(s), toks)).max().unwrap_or(0)
    }
    /// How many of them need not be read, in any conversation.
    pub fn saved(&self, toks: &[i32]) -> usize {
        self.known(toks).map_or(0, |(i, _)| self.snaps[i].tokens.len())
    }
    pub fn snapshots(&self) -> usize {
        self.snaps.len()
    }
    /// The chunk a prompt of n tokens is read in. Larger ones cost less a token, but the last card idles while the first
    /// chunk is on its way to it, and the first card while the last chunk is: the best size grows with the root of n.
    pub fn chunk_for(&self, n: usize) -> usize {
        let waits = self.cards.len() - 1; // stages of the pipeline after the first: prompts take four on pairs too
        if waits == 0 {
            return self.chunk;
        }
        let root = if geo().flash { CHUNK_ROOT_HOMED } else { CHUNK_ROOT };
        let best = (root * n as f32 / waits as f32).sqrt() as usize;
        best.next_multiple_of(16).clamp(64.min(self.chunk), self.chunk)
    }
    /// Reads `toks` without producing logits. `progress(done)` after each chunk is handed out; false stops.
    pub fn read(&mut self, toks: &[i32], mut progress: impl FnMut(usize) -> bool) -> Result<bool> {
        let mut done = 0;
        self.expect(toks.len());
        for part in toks.chunks(self.chunk_for(toks.len())) {
            self.read_part(part)?;
            done += part.len();
            if !progress(done) {
                self.sync()?;
                return Ok(false);
            }
        }
        Ok(true)
    }
    /// `n` more prompt tokens are about to be read.
    pub fn expect(&mut self, n: usize) {
        self.tap_from = (self.tokens.len() + n).saturating_sub(dflash::SEEN + WINDOW);
    }
    /// Reads up to a chunk of them; does not wait.
    pub fn read_part(&mut self, part: &[i32]) -> Result<()> {
        if part.len() >= 4 {
            return self.run(part, 16, Want::Nothing);
        }
        part.iter().try_for_each(|t| self.run(&[*t], 1, Want::Nothing))
    }
    /// Starts a pass over part of a prompt (`Want::Nothing`, 4 tokens or more) or over a token and its drafts, on all cards but
    /// the last. `approach` gives the last card its part, and `land` waits for the result.
    pub fn launch(&mut self, toks: &[i32], want: Want) -> Result<()> {
        ensure!(self.flight.is_none(), "a pass is still under way");
        let tb = match toks.len() {
            _ if want == Want::Nothing => 16,
            1 => 1,
            n => width(n),
        };
        let f = self.enter(toks, tb, want)?;
        self.through(&f, 0..self.cards.len() - self.last(), false)?;
        self.flight = Some(f);
        Ok(())
    }
    /// Until `land`, nothing else may run on the last card: `best`, `keep` and `guess` need what the pass leaves there.
    pub fn approach(&mut self) -> Result<()> {
        if let Some(f) = self.flight.filter(|f| !f.landing) {
            let n = self.cards.len();
            self.through(&f, n - self.last()..n, false)?;
            self.flight = Some(Flight { landing: true, ..f });
        }
        Ok(())
    }
    /// Finishes what `launch` began. Waits for the result when there is one to wait for.
    pub fn land(&mut self) -> Result<()> {
        self.approach()?;
        match self.flight.take() {
            Some(f) if f.want != Want::Nothing => self.cards.last().unwrap().gpu.sync(),
            _ => Ok(()),
        }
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
        self.sync()?;
        if let Some(x) = &self.exchange {
            ensure!(unsafe { std::ptr::read_volatile(&x.bad[0]) } == 0, "a card did not answer another");
        }
        Ok(())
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
            launch!(c.gpu, "take_row", (geo().d / 64, 1), 64; &c.sc.res, width, n - 1, &m.h0)?;
        }
        Ok(())
    }
    /// Guesses up to `room` tokens after `next`, the token after those the caches hold, with all there is: the draft layer, the
    /// text so far and the DFlash drafter. The rule was chosen by replaying others over `draft-log`s.
    /// `aside`: the prompt as its files read without line numbers (`numbers::strip`), searched for copies as well.
    pub fn guess(&mut self, next: i32, room: usize, aside: &[i32]) -> Result<Guess> {
        let found = self.look_up(next, self.lookup.min(room), aside).to_vec();
        let ready = self.dflash().is_some_and(|d| d.from(self.tokens.len()).is_some());
        if !ready || self.drafts == 0 {
            return self.draft(next, self.drafts.min(room), self.draft_min, self.draft_gain, &found);
        }
        // The layer's first draft is the surer one and cheap. Where it is in doubt, a window does not pay.
        let g = self.draft(next, room.min(1), 0.0, 0.0, &found)?;
        let (Some(first), Some(sure)) = (g.tokens.first().copied(), g.shares.first().copied()) else { return Ok(g) };
        if sure < self.block_from || !self.block(next)? {
            return Ok(Guess::default());
        }
        let mut d = self.block_drafts(next, room);
        if d[0].0 != first && sure >= d[0].1 {
            d = vec![(first, sure)];
        }
        d[0].1 = d[0].1.max(sure);
        // as many as bring the most tokens for the time a window takes
        let cost = if self.exchange.is_some() && self.alone { &COST_SPLIT } else { &COST };
        let (mut chance, mut tokens, mut best, mut n) = (1.0, 0.0, 0.0, 0);
        for (i, c) in d.iter().enumerate() {
            chance *= c.1;
            tokens += chance.powf(OVERSURE);
            let v = tokens - RATE * (cost[i + 1] - cost[0]);
            if v > best {
                (best, n) = (v, i + 1);
            }
        }
        d.truncate(n);
        let (tokens, shares) = d.into_iter().unzip();
        Ok(Guess { tokens, by: By::Block, shares })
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
        let (mut out, mut shares, mut chance, mut expected) = (vec![], vec![], 1.0, 1.0);
        loop {
            let (t, tb) = (toks.len(), if toks.len() == 1 { 1 } else { width(toks.len()) });
            m.put(&c.gpu, &self.pool, t, |i, o| self.tables.embed(toks[i], o))?;
            let p = Pass { g: &c.gpu, sc: &c.sc, t, tb, tbs: 1, pos, pair: None };
            p.mtp_in(m, from)?;
            p.layer(&m.w.layer, &m.cache, 2, None, 0, Tail::default(), None, None)?;
            p.combine(&m.w.hc, 1)?;
            p.hc(&m.w.hc)?;
            p.mm_rows(&h.out, DRAFT_GROUPS.min(h.out.groups), p.sc.mixed.ptr, m.logits.ptr)?;
            p.argmax(&m.logits, DRAFT_GROUPS.min(h.out.groups) * 64, t as i32 - 1, &m.best)?;
            m.fetch(&c.gpu, t - 1)?;
            m.upto = m.upto.max(len + 1);
            chance *= f32::from_bits(m.h_best[1] as u32);
            if out.is_empty() && also.first() == Some(&m.h_best[0]) {
                return Ok(Guess { tokens: also.to_vec(), by: By::Copied, shares: vec![] });
            }
            // even if every further draft were certain, could it still reach `gain`?
            if expected + chance * ((max - out.len()) as f32) < gain {
                return Ok(Guess::default());
            }
            if chance >= min {
                expected += chance;
                out.push(m.h_best[0]);
                shares.push(f32::from_bits(m.h_best[1] as u32));
            }
            if chance < min || out.len() >= max {
                return Ok(if expected < gain { Guess::default() } else { Guess { tokens: out, by: By::Layer, shares } });
            }
            (pos, from) = (pos + t, (tb, t as i32 - 1));
            toks = vec![out[out.len() - 1]];
        }
    }
    /// Runs the DFlash drafter for `next`, the token after those the caches hold. False when it cannot: it is not loaded, or it
    /// has not seen the text so far.
    pub fn block(&mut self, next: i32) -> Result<bool> {
        let pos = self.tokens.len();
        let c = self.cards.last_mut().unwrap();
        let (Some(d), Some((h, _))) = (&mut c.dflash, &c.head) else { return Ok(false) };
        c.gpu.bind()?;
        let p = Pass { g: &c.gpu, sc: &c.sc, t: dflash::BLOCK, tb: dflash::BLOCK, tbs: 1, pos, pair: None };
        d.block(&p, &h.out, DRAFT_GROUPS.min(h.out.groups), |e| self.tables.embed(next, e))
    }
    /// After `block`: up to `max` drafts after `next`, each with the chance the drafter gives it.
    pub fn block_drafts(&self, next: i32, max: usize) -> Vec<(i32, f32)> {
        let Some(d) = self.dflash() else { return vec![] };
        (0..max.min(dflash::BLOCK - 1)).scan(next, |before, j| {
            let c = d.choice(j, *before);
            *before = c.0;
            Some(c)
        }).collect()
    }
    pub fn dflash(&self) -> Option<&Dflash> {
        self.cards.last().unwrap().dflash.as_ref()
    }
    pub fn last_gpu(&self) -> &Gpu {
        &self.cards.last().unwrap().gpu
    }
    pub fn embedding(&self, t: i32) -> Vec<f32> {
        let mut v = vec![0.0; geo().n];
        self.tables.embed(t, &mut v);
        v
    }
    /// For checks: each card's tapped rows of the last call and the sum up to it, as floats in the kernels' layout.
    pub fn taps(&self, tokens: usize) -> Result<Vec<(usize, Vec<f32>, Vec<f32>)>> {
        let n = width(tokens);
        self.cards.iter().filter_map(|c| c.taps.as_ref().map(|m| (c, m))).map(|(c, m)| {
            let (mut x, mut sum) = (vec![0.0; m.w.layers.len() * geo().n * n], vec![0.0; geo().n * n]);
            c.gpu.bind()?;
            c.gpu.get(&mut x, m.x.ptr)?;
            c.gpu.get(&mut sum, m.feat.ptr)?;
            c.gpu.sync()?;
            Ok((m.w.layers.len(), x, sum))
        }).collect()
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
    /// `aside` is searched too, after the context: of two matches as long, its own wins (it holds the text without line
    /// numbers, which an answer that rewrites a file copies).
    pub fn look_up<'a>(&'a self, next: i32, max: usize, aside: &'a [i32]) -> &'a [i32] {
        let t = &self.tokens;
        if max == 0 || t.len() < 3 {
            return &[];
        }
        // where in `s` the context's end and `next` occur, s[i] playing the part of `next`: (matching tokens, after it)
        let search = |s: &[i32], from: usize, to: usize| {
            let (mut best, mut at) = (2, 0);
            for i in (from..to).rev().filter(|i| s[*i] == next) {
                let same = 1 + s[..i].iter().rev().zip(t.iter().rev()).take(31).take_while(|(a, b)| a == b).count();
                if same > best {
                    (best, at) = (same, i + 1);
                    if same == 32 {
                        break;
                    }
                }
            }
            (best, at)
        };
        let (mut best, mut at) = search(t, 2, t.len() - 1);
        let mut from: &[i32] = t;
        if aside.len() > 2 {
            let (b, a) = search(aside, 1, aside.len() - 1);
            if b >= best && b > 2 {
                (best, at, from) = (b, a, aside);
            }
        }
        let n = match best {
            0..3 => 0,
            3..8 => max.min(CHAIN),
            _ => max,
        };
        &from[at..(at + n).min(from.len())]
    }
    pub fn first_gpu(&self) -> &Gpu {
        &self.cards[0].gpu
    }
    pub fn sync(&self) -> Result<()> {
        self.cards.iter().try_for_each(|c| c.gpu.sync())?;
        if let Some(w) = &self.crew {
            ensure!(unsafe { std::ptr::read_volatile(&w.bad[0]) } == 0, "a card did not answer another with the experts' rows");
        }
        ensure!(unsafe { std::ptr::read_volatile(&self.pair_bad[0]) } == 0, "a card of a pair did not answer the other");
        Ok(())
    }

    fn run(&mut self, toks: &[i32], tb: usize, want: Want) -> Result<()> {
        ensure!(self.flight.is_none(), "a pass is still under way");
        let f = self.enter(toks, tb, want)?;
        self.through(&f, 0..self.cards.len(), self.alone)
    }
    /// How many cards run the last layers.
    fn last(&self) -> usize {
        if self.pairs { 2 } else { 1 }
    }
    /// Takes the tokens in; `through` then runs them.
    fn enter(&mut self, toks: &[i32], tb: usize, want: Want) -> Result<Flight> {
        let (t, pos) = (toks.len(), self.tokens.len());
        ensure!(pos + t <= self.max_ctx, "the context is full ({} tokens)", self.max_ctx);
        if let Some(b) = toks.iter().find(|x| **x < 0 || **x as usize >= self.cfg.vocab) {
            bail!("token {b} is outside the vocabulary");
        }
        if let Some(d) = &mut self.cards.last_mut().unwrap().dflash {
            d.back_to(pos);
        }
        self.tokens.extend_from_slice(toks);
        let f = Flight { t, tb, pos, want, inbox: self.slot * INBOX + self.seq % INBOX, feed: self.seq % FEED, flip: self.flip, tail: self.tail, tapped: pos + t > self.tap_from, landing: false };
        self.seq += 1;
        self.flip ^= 1;
        self.tail = if tb == 4 || tb == 8 { Tail { pending: t, off: t, skip: 0, window: t, width: tb } } else { Tail::default() };
        Ok(f)
    }
    /// Hands the pass's work on some of the cards to them. `split`: windows may use all cards for their experts. With
    /// `pairs` the two cards of a pair take their layers together.
    /// Prompts on pairs run on four stages, each card half of its pair's layers (`Card::forward`'s `half`); the cards then
    /// swap the states those leave before the next pass that needs both (`sync_pairs`).
    fn through(&mut self, f: &Flight, on: std::ops::Range<usize>, split: bool) -> Result<()> {
        let Flight { t, tb, pos, want, flip, tail, tapped, .. } = *f;
        let four = self.pairs && tb == 16;
        let stride = if four { 1 } else { self.last() };
        if self.pairs && on.start == 0 {
            if four {
                let d = self.pair_dirty.get_or_insert(pos..pos);
                *d = d.start.min(pos)..d.end.max(pos + t);
            } else {
                self.sync_pairs()?;
            }
        }
        let mut i = on.start;
        while i < on.end {
            let group = i..(i + stride).min(on.end);
            ensure!(group.len() == stride, "the cards of a pair run together");
            let mut mode = 0;
            for j in group.clone() {
                mode = self.take_in(f, j, stride)?;
            }
            let cards = &self.cards;
            if stride == 2 {
                cards[i].forward(Some(&cards[i + 1]), None, &cards[i].tap, t, tb, pos, mode, flip, tail, want, tapped, None)?;
            } else if four {
                // recorded with the pair's first card, as the pair's passes are, so that a layer's records keep their order
                cards[i].forward(None, Some(i % 2), &cards[i & !1].tap, t, tb, pos, mode, flip, tail, want, tapped, None)?;
            } else {
                let c = &cards[i];
                let others = || cards.iter().enumerate().filter(|(k, _)| *k != i).collect();
                let n = cards.len();
                let team = match (&self.exchange, &self.crew) {
                    (Some(x), _) if split && (tb == 4 || tb == 8) && t >= self.split_from => Some(Team { x: Some(x), crew: None, cards: n, home: i, me: None, others: others() }),
                    (_, Some(w)) if split && tb == 1 => Some(Team { x: None, crew: Some(w), cards: n, home: i, me: Some(c), others: others() }),
                    _ => None,
                };
                c.forward(None, None, &c.tap, t, tb, pos, mode, flip, tail, want, tapped, team.as_ref())?;
            }
            for j in group {
                self.hand_on(f, j, stride)?;
            }
            i += stride;
        }
        Ok(())
    }
    /// Card i takes the pass's input: the tokens' embeddings on a first card, the residual from card i - stride on the
    /// others. Returns the mode its first layer runs in.
    fn take_in(&mut self, f: &Flight, i: usize, stride: usize) -> Result<i32> {
        let Flight { t, tb, pos, inbox: slot, feed, tapped, .. } = *f;
        let bytes = t.next_multiple_of(tb) * geo().d * F;
        let (before, rest) = self.cards.split_at_mut(i);
        let c = &mut rest[0];
        c.gpu.bind()?;
        Ok(if let Some(p) = c.ple.as_mut().filter(|_| i < stride) {
            p.fed[feed].wait()?; // this slot's last chunk has left host memory
            self.tables.fill(&self.pool, &self.tokens, pos, t, &mut p.host_embd[feed], &mut p.host_ple[feed]);
            c.gpu.send(p.embd.ptr, &p.host_embd[feed][..t * geo().n])?;
            c.gpu.send(p.ple.ptr, &p.host_ple[feed][..t * geo().n])?;
            c.gpu.record(&p.fed[feed])?;
            launch!(c.gpu, &format!("to_tb_{tb}"), (geo().n / 64, t.div_ceil(tb)), 64; &p.embd, &c.sc.y, geo().n, t)?;
            0
        } else {
            let b = c.inbox.as_ref().unwrap();
            c.gpu.after(&before[i - stride].sent[slot])?;
            c.gpu.copy(c.sc.res.ptr, b.buf[slot].as_ptr() as u64, bytes)?;
            if let (true, Some(f), Some(m)) = (tapped, &b.feat, &c.taps) {
                c.gpu.copy(m.feat.ptr, f[slot].as_ptr() as u64, bytes / model::HC)?;
            }
            c.gpu.record(&b.taken[slot])?;
            2
        })
    }
    /// After card i's layers: the drafters' parts, and the residual to card i + stride.
    fn hand_on(&mut self, f: &Flight, i: usize, stride: usize) -> Result<()> {
        let Flight { t, tb, pos, inbox: slot, tapped, .. } = *f;
        let bytes = t.next_multiple_of(tb) * geo().d * F;
        let (head, rest) = self.cards.split_at_mut(i + 1);
        let c = &mut head[i];
        c.gpu.bind()?;
        if let (true, Some(m)) = (tapped, &c.taps) {
            let p = Pass { g: &c.gpu, sc: &c.sc, t, tb, tbs: t.div_ceil(tb), pos, pair: None };
            p.tap_sum(m)?;
            if let Some(d) = &mut c.dflash {
                d.take(&p, &m.feat)?;
            }
        }
        // the last card's only: on a pair its twin has the layer too, but the draft runs on the last card, and on four
        // stages the twin's would take the place of the residual it hands on
        if (tb == 1 || tb == 16) && rest.is_empty() && let Some(m) = &mut c.mtp {
            // its cache follows the model's, except where `draft` has been already
            let p = Pass { g: &c.gpu, sc: &c.sc, t, tb, tbs: t.div_ceil(tb), pos, pair: None };
            if m.upto < pos + t {
                m.put(&c.gpu, &self.pool, t, |i, o| self.tables.embed(self.tokens[pos + i], o))?;
                p.mtp_read(m)?;
                m.upto = pos + t;
            } else {
                p.mtp_last(m)?;
            }
        }
        if let Some(n) = rest.get(stride - 1) {
            let b = n.inbox.as_ref().unwrap();
            c.gpu.after(&b.taken[slot])?; // the next card has taken this slot's last chunk
            c.gpu.copy(b.buf[slot].as_ptr() as u64, c.sc.res.ptr, bytes)?;
            if let (true, Some(f), Some(m)) = (tapped, &b.feat, &c.taps) {
                c.gpu.copy(f[slot].as_ptr() as u64, m.feat.ptr, bytes / model::HC)?;
            }
            c.gpu.record(&c.sent[slot])?;
        }
        Ok(())
    }
    /// With `pairs`, after prompts read on four stages: each card sends the other of its pair the states of its half of
    /// the layers, the recurrences' and the engram layer's whole and the attention caches' rows of the tokens read so, so
    /// that both have all.
    /// The other card's stream waits for it.
    fn sync_pairs(&mut self) -> Result<()> {
        let Some(d) = self.pair_dirty.take() else { return Ok(()) };
        let ctx = self.max_ctx;
        let (from, to) = (d.start / 4 * 4, d.end.next_multiple_of(4).min(ctx));
        for i in 0..self.cards.len() {
            let (c, o) = (&self.cards[i], &self.cards[i ^ 1]);
            let n = c.layers.len();
            let on = if i % 2 == 0 { 0..n / 2 } else { n / 2..n };
            c.gpu.bind()?;
            // the engram layer's past inputs
            if c.layers[on.clone()].iter().any(|l| l.ple.is_some())
                && let (Some(a), Some(b)) = (&c.ple, &o.ple)
            {
                for (x, y) in a.hist.iter().zip(&b.hist) {
                    c.gpu.copy(y.ptr, x.ptr, x.bytes)?;
                }
            }
            for j in on {
                match (&c.caches[j], &o.caches[j]) {
                    (Cache::Gdn { s, conv, inp }, Cache::Gdn { s: s1, conv: c1, inp: i1 }) => {
                        for (a, b) in [(s, s1), (&conv[0], &c1[0]), (&conv[1], &c1[1]), (&inp[0], &i1[0]), (&inp[1], &i1[1])] {
                            c.gpu.copy(b.ptr, a.ptr, a.bytes)?;
                        }
                    }
                    (Cache::Attn { k, v, idx_raw, idx_pool }, Cache::Attn { k: k1, v: v1, idx_raw: r1, idx_pool: p1 }) => {
                        for (a, b) in [(k, k1), (v, v1), (idx_raw, r1), (idx_pool, p1)] {
                            let per = a.bytes / ctx;
                            c.gpu.copy(b.ptr + (from * per) as u64, a.ptr + (from * per) as u64, (to - from) * per)?;
                        }
                    }
                    _ => unreachable!(),
                }
            }
            c.gpu.record(&c.pair.as_ref().unwrap().synced)?;
        }
        for i in 0..self.cards.len() {
            let c = &self.cards[i];
            c.gpu.bind()?;
            c.gpu.after(&self.cards[i ^ 1].pair.as_ref().unwrap().synced)?;
        }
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
                        launch!(c.gpu, "gdn_core_1", (geo().vheads, 1), 128; s, i, np, i, &c.sc.proj, &w.dt, &w.a, &w.norm, &c.sc.mix_out, 0, 0)?;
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
        Ok(Snapshot { shared: false, bufs, tail: Tail::default(), tokens: vec![], used: 0 })
    }
    /// Keeps the recurrent state as it is now, in place of a snapshot no conversation can use any more, else of the one used
    /// longest ago. `shared`: other conversations are expected to start the same way.
    pub fn save(&mut self, shared: bool) -> Result<()> {
        if self.tokens.is_empty() || self.snaps.is_empty() {
            return Ok(());
        }
        self.settle()?;
        self.sync_pairs()?;
        self.clock += 1;
        let i = match self.snaps.iter().position(|s| s.tokens == self.tokens) {
            Some(i) => i,
            None => (0..self.snaps.len()).min_by_key(|i| (self.holder(*i).is_some(), self.snaps[*i].used)).unwrap(),
        };
        let s = &mut self.snaps[i];
        for (c, dst) in self.cards.iter().zip(&s.bufs) {
            c.gpu.bind()?;
            for (d, b) in dst.iter().zip(c.live(self.flip)) {
                c.gpu.copy(d.ptr, b.ptr, b.bytes)?;
            }
        }
        s.shared = shared;
        s.tail = Tail { window: 0, ..self.tail };
        s.tokens.clone_from(&self.tokens);
        s.used = self.clock;
        Ok(())
    }
    /// A conversation that has the K/V snapshot `i` goes with: its tokens still start with the snapshot's. The selected one
    /// if it has.
    fn holder(&self, i: usize) -> Option<usize> {
        let t = &self.snaps[i].tokens;
        std::iter::once(self.slot).chain(self.parked.iter().map(|p| p.slot)).find(|s| !t.is_empty() && self.live_of(*s).starts_with(t))
    }
    /// The longest usable snapshot that `toks` starts with, and the conversation that has its K/V.
    fn known(&self, toks: &[i32]) -> Option<(usize, usize)> {
        (0..self.snaps.len()).filter(|i| fits(&self.snaps[*i].tokens, toks)).filter_map(|i| Some((i, self.holder(i)?))).max_by_key(|(i, _)| self.snaps[*i].tokens.len())
    }
    /// Goes to the longest known state that `toks` starts with (leaving at least one token to run) and returns its
    /// length. K/V written past it is simply overwritten.
    pub fn resume(&mut self, toks: &[i32]) -> Result<usize> {
        self.flight = None;
        let best = self.known(toks);
        let live = fits(&self.tokens, toks).then_some(self.tokens.len()).unwrap_or(0);
        self.clock += 1;
        for s in self.snaps.iter_mut().filter(|s| s.shared && fits(&s.tokens, toks)) {
            s.used = self.clock; // a beginning stays while conversations that have it go on
        }
        match best {
            Some((i, from)) if self.snaps[i].tokens.len() > live => {
                self.snaps[i].used = self.clock;
                let n = self.snaps[i].tokens.len();
                if from != self.slot {
                    self.copy_start(from, n)?;
                }
                let s = &self.snaps[i];
                for (c, src) in self.cards.iter().zip(&s.bufs) {
                    c.gpu.bind()?;
                    for (b, d) in src.iter().zip(c.live(self.flip)) {
                        c.gpu.copy(d.ptr, b.ptr, b.bytes)?;
                    }
                }
                self.tokens.clear();
                self.tokens.extend_from_slice(&s.tokens);
                self.tail = s.tail;
                if let Some(m) = &mut self.cards.last_mut().unwrap().mtp {
                    m.upto = m.upto.min(n);
                }
            }
            _ if live > 0 => {}
            _ => self.reset()?,
        }
        Ok(self.tokens.len())
    }
    /// Copies what is stored by position of conversation `from`'s first `n` tokens into the selected one. A snapshot of them
    /// exists, so every card has been given the passes that write them, and runs this after those.
    fn copy_start(&mut self, from: usize, n: usize) -> Result<()> {
        let ctx = self.max_ctx;
        let p = self.parked.iter().find(|p| p.slot == from).unwrap();
        for (c, q) in self.cards.iter_mut().zip(&p.parts) {
            let g = &c.gpu;
            g.bind()?;
            let attn = |to: &Cache, of: &Cache| -> Result<()> {
                if let (Cache::Attn { k, v, idx_raw, idx_pool }, Cache::Attn { k: k0, v: v0, idx_raw: r0, idx_pool: p0 }) = (to, of) {
                    for (d, s) in [(k, k0), (v, v0), (idx_raw, r0), (idx_pool, p0)] {
                        g.copy(d.ptr, s.ptr, s.bytes / ctx * n.next_multiple_of(4).min(ctx))?;
                    }
                }
                Ok(())
            };
            c.caches.iter().zip(&q.caches).try_for_each(|(to, of)| attn(to, of))?;
            if let (Some(m), Some((cache, _, upto))) = (&mut c.mtp, &q.mtp) {
                attn(&m.cache, cache)?;
                m.upto = *upto;
            }
            if let (Some(d), Some(r)) = (&mut c.dflash, &q.rings) {
                d.rings.copy(g, r, n)?;
            }
        }
        Ok(())
    }
}

impl Card {
    /// `first`: takes the tokens' embeddings; `inbox`: takes a residual from another card (both on a pair's second card,
    /// which reads prompts as the second of four stages)
    #[allow(clippy::too_many_arguments)]
    fn new(l: Loaded, cfg: &Config, first: bool, inbox: bool, ctx: usize, chunk: usize, parallel: usize, tables: &Tables) -> Result<Self> {
        let Loaded { gpu, layers, head, mtp, taps, dflash, shares, rows } = l;
        let rmem = if rows.is_empty() { None } else { Some(RowMem::new(&gpu)?) };
        let g = &gpu;
        let f = |per_token: usize| g.alloc(chunk * per_token * F);
        let caches = layers.iter().map(|l| Cache::new(g, cfg.attn[l.index], ctx)).collect::<Result<Vec<_>>>()?;
        let mtp = match mtp {
            Some(w) => Some(MtpMem {
                cache: Cache::new(g, true, ctx)?,
                host: (0..MTP_FEED).map(|_| Pinned::new(chunk * geo().n)).collect::<Result<_>>()?,
                fed: (0..MTP_FEED).map(|_| g.event()).collect::<Result<_>>()?,
                next: 0,
                e: f(geo().n)?,
                x: f(4 * 2 * geo().n)?,
                h0: g.zeros(geo().d * F)?,
                logits: g.alloc(WINDOW * DRAFT_GROUPS.min(cfg.vocab.div_ceil(64)) * 64 * F)?,
                best: g.alloc(BEST)?,
                h_best: Pinned::new(2)?,
                upto: 0,
                w,
            }),
            None => None,
        };
        let z = geo();
        let jobs = chunk * z.topk / 16 + z.experts;
        let sc = Scratch {
            res: f(geo().d)?,
            xr: f(geo().d)?,
            // hc_step_8_1 writes a single token's in N / 64 parts: within a chunk's (at least 16) eight
            ssq: f(8)?,
            hc_p: f(4 * 320)?,
            bar: g.zeros(256)?,
            guq: g.zeros((geo().topk + 1) * geo().ff / 64 * (2 * 2 * 64 + 1) * F)?,
            down_half: g.alloc(2 * geo().n * F)?,
            down_cnt: g.zeros(geo().n / 64 * 4)?,
            hc_i: f(4 * 64)?,
            ba: f((2 * z.vheads).next_multiple_of(64))?,
            inj: f(4)?,
            mixed: f(geo().n)?,
            y: f(geo().n)?,
            proj: f(z.gc() + z.val())?,
            conv: f(z.gc())?,
            mix_out: f(z.val())?,
            q: f(z.heads * 256)?,
            att_a: f(4 * z.heads * 256)?.max(g, WINDOW * ATTN_PARTS * z.heads * 256 * F)?,
            att_ml: f(4 * z.heads * 2)?.max(g, WINDOW * ATTN_PARTS * z.heads * 2 * F)?,
            idx_y: f(640)?,
            idx_q: f(512)?,
            idx_sc: f(ctx / 4)?,
            idx_sel: f(512)?,
            rlog: f(geo().n / 512 * z.router_rows())?,
            sel: f(z.topk)?,
            place: f(if z.flash { 4 * z.topk } else { 1 })?, // ROUNDS + 1 of kernels/cache.h
            turns: (0..if z.flash { 4 } else { 0 }).map(|_| g.event()).collect::<Result<_>>()?,
            wsel: f(z.topk + 1)?,
            rows4: g.alloc(WINDOW * geo().n * F)?,
            moe_h: g.alloc(jobs * geo().ff * 16 * F)?,
            njobs: g.alloc(64)?,
            jexp: g.alloc(jobs * 4)?,
            jpair: g.alloc(jobs * 64)?,
            rows: f(geo().n / 2)?,
            jx: g.alloc(jobs * (geo().n / 2 + geo().n / 64) * 16 * F)?,
            jy: f(z.topk * geo().n)?,
            sh_gu: f(3 * geo().ff)?,
            sh_y: f(geo().n)?,
            xh: f(geo().d / 2)?,
            xs: f(geo().d / 64)?,
        };
        let ple = if first {
            let many = |n: usize| (0..FEED).map(|_| Pinned::new(n)).collect::<Result<Vec<_>>>();
            Some(PleMem {
                host_embd: many(chunk * geo().n)?,
                host_ple: many(chunk * geo().n)?,
                fed: (0..FEED).map(|_| g.event()).collect::<Result<_>>()?,
                embd: f(geo().n)?,
                ple: f(geo().n)?,
                ple_tb: f(geo().n)?,
                proj: f(geo().d + geo().n)?,
                gated: f(geo().d)?,
                gn: f(geo().d)?,
                hist: new_hist(g)?,
            })
        } else {
            None
        };
        let inbox = if !inbox {
            None
        } else {
            let places = 0..parallel * INBOX;
            Some(Inbox {
                buf: places.clone().map(|_| Pinned::new(chunk * geo().d)).collect::<Result<_>>()?,
                feat: if taps.as_ref().is_some_and(|t| t.before) { Some(places.clone().map(|_| Pinned::new(chunk * geo().n)).collect::<Result<_>>()?) } else { None },
                taken: places.map(|_| g.event()).collect::<Result<_>>()?,
            })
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
        let sent = (0..parallel * INBOX).map(|_| g.event()).collect::<Result<_>>()?;
        let taps = match taps {
            Some(w) => Some(TapMem { x: f(w.layers.len().max(1) * geo().n)?, feat: f(geo().n)?, own: f(geo().n)?, w }),
            None => None,
        };
        let dflash = match dflash {
            Some(w) => {
                let mut mask = vec![0.0; geo().n];
                tables.embed(w.mask, &mut mask);
                Some(Dflash::new(g, w, chunk, &mask, DRAFT_GROUPS * 64)?)
            }
            None => None,
        };
        Ok(Card { gpu, layers, caches, sc, ple, inbox, sent, head, mtp, taps, dflash, shares, rows, rmem, pair: None, tap: RefCell::new(None) })
    }
    /// Gives what is left of the card's memory to the experts with a home in system RAM, every layer as many slots, and fills them.
    fn open_slots(&mut self) -> Result<()> {
        let homes = || self.layers.iter().chain(self.mtp.iter().map(|m| &m.w.layer)).filter_map(|l| l.moe.home.as_ref());
        let each: usize = homes().map(|h| h.each()).sum();
        if each == 0 {
            return Ok(());
        }
        let (z, g) = (geo(), &self.gpu);
        let slots = (g.mem()?.0.saturating_sub(SPARE) / each).min(z.experts);
        ensure!(slots >= least_slots(), "card {} has room for {slots} of a layer's {} experts and needs a third of them: use a smaller --ctx, --parallel, --snapshots or --chunk", g.dev, z.experts);
        g.bind()?;
        let all: Vec<i32> = (0..slots as i32).collect();
        g.put(self.sc.sel.ptr, &all[..slots.min(self.sc.sel.bytes / 4)])?;
        let warm = slots.min(self.sc.sel.bytes / 4) / z.topk * z.topk;
        for l in self.layers.iter_mut().chain(self.mtp.iter_mut().map(|m| &mut m.w.layer)) {
            let w = &mut l.moe;
            let Some(h) = &mut w.home else { continue };
            h.slots = slots;
            let (gb, db) = (slots * h.gw * 4, slots * h.dw * 4);
            (w.gate.buf, w.up.buf, w.down.buf) = (g.alloc(gb)?, g.alloc(gb)?, g.alloc(db)?);
            let mut books = vec![0i32; 4 + 8 * z.experts]; // see kernels/cache.h
            books[4..][..z.experts].fill(-1); // no expert has a slot,
            books[4 + 3 * z.experts..][..z.experts].fill(-1); // no slot an expert
            h.books = g.upload(&books)?;
            let p = Pass { g, sc: &self.sc, t: warm / z.topk, tb: 1, tbs: 1, pos: 0, pair: None };
            p.fetch(w)?;
        }
        eprintln!("card {}: room for {slots} of each layer's {} experts", g.dev, z.experts);
        Ok(())
    }
    /// Memory for one more conversation.
    fn part(&self, cfg: &Config, ctx: usize) -> Result<Part> {
        let g = &self.gpu;
        Ok(Part {
            caches: self.layers.iter().map(|l| Cache::new(g, cfg.attn[l.index], ctx)).collect::<Result<_>>()?,
            hist: self.ple.as_ref().map(|_| new_hist(g)).transpose()?,
            mtp: self.mtp.as_ref().map(|_| Ok::<_, anyhow::Error>((Cache::new(g, true, ctx)?, g.zeros(geo().d * F)?, 0))).transpose()?,
            rings: self.dflash.as_ref().map(|_| dflash::Rings::new(g)).transpose()?,
        })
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
    /// `twin`: the other card of this card's pair, which runs the same layers a layer behind, so that neither waits long for
    /// the other's half of a product.
    /// `half`: a prompt on four stages, this card the first (0) or second (1) half of its layers; the head is the second's.
    /// `log`: where the experts' steps are recorded, when they are (`Engine::tap`).
    fn forward(&self, twin: Option<&Card>, half: Option<usize>, log: &RefCell<Option<Vec<MoeTap>>>, t: usize, tb: usize, pos: usize, mut mode: i32, flip: usize, tail: Tail, want: Want, tapped: bool, team: Option<&Team>) -> Result<()> {
        let taps = self.taps.as_ref().filter(|_| tapped);
        // single tokens and windows are split, not prompts
        fn pass(c: &Card, t: usize, tb: usize, pos: usize, split: bool) -> Pass<'_> {
            Pass { g: &c.gpu, sc: &c.sc, t, tb, tbs: t.div_ceil(tb), pos, pair: c.pair.as_ref().filter(|_| split) }
        }
        let split = twin.is_some() && tb <= 8 && t <= tb;
        let (p, q) = (pass(self, t, tb, pos, split), twin.map(|c| pass(c, t, tb, pos, split)));
        let n = self.layers.len();
        let on = match half {
            Some(0) => 0..n / 2,
            Some(_) => n / 2..n,
            None => 0..n,
        };
        for (j, (l, cache)) in self.layers.iter().zip(&self.caches).enumerate().take(on.end).skip(on.start) {
            let tap = taps.and_then(|m| Some((m, m.w.layers.iter().position(|i| *i == l.index)?)));
            if twin.is_some() {
                self.gpu.bind()?;
            }
            p.layer(l, cache, mode, self.ple.as_ref(), flip, tail, tap, team)?;
            if let (Some(c), Some(q)) = (twin, &q) {
                c.gpu.bind()?;
                q.layer(&c.layers[j], &c.caches[j], mode, c.ple.as_ref(), flip, tail, None, None)?;
            }
            mode = 1;
            if let Some(tap) = log.borrow_mut().as_mut() {
                self.gpu.bind()?;
                p.record_moe(l.index, &l.moe, tap)?;
            }
        }
        if let (Some(c), Some(q)) = (twin, &q) {
            self.gpu.bind()?;
            self.finish(&p, mode, want, true)?;
            c.gpu.bind()?;
            return c.finish(q, mode, want, true);
        }
        self.finish(&p, mode, want, half != Some(0))
    }
    /// After the layers: the residual on to the next card, or (`head`) the logits.
    fn finish(&self, p: &Pass, mode: i32, want: Want, head: bool) -> Result<()> {
        let (t, tb) = (p.t, p.tb);
        let Some((h, o)) = self.head.as_ref().filter(|_| head) else {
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
        // a window's head is made whole on both cards: half its logits would take longer to pass than to make
        if tb == 1 { p.mm_split(&h.out, self.sc.mixed.ptr, o.logits.ptr)? } else { p.mm(&h.out, 1, self.sc.mixed.ptr, o.logits.ptr)? }
        let n = h.out.groups * 64;
        p.argmax(&o.logits, n, -1, &o.best)?;
        // Pinned memory has a fixed address; the copies land before `sync` returns
        let hb = unsafe { std::slice::from_raw_parts_mut(o.h_best.as_ptr() as *mut i32, 2 * t) };
        p.g.recv(hb, o.best.ptr)?;
        if want == Want::Logits {
            let hl = unsafe { std::slice::from_raw_parts_mut(o.h_logits.as_ptr() as *mut f32, n * t) };
            if tb > 1 {
                launch!(p.g, "logit_rows", (n / 64, 1), 64; &o.logits, tb, &o.rows, n, t)?;
            }
            p.g.recv(hl, if tb > 1 { o.rows.ptr } else { o.logits.ptr })?;
        }
        Ok(())
    }
}

impl MtpMem {
    /// Sends T embeddings to `e`.
    fn put(&mut self, g: &Gpu, pool: &rayon::ThreadPool, t: usize, f: impl Fn(usize, &mut [f32]) + Sync) -> Result<()> {
        let i = self.next % MTP_FEED;
        self.next += 1;
        self.fed[i].wait()?;
        let h = &mut self.host[i][..t * geo().n];
        if t < 8 || pool.current_num_threads() == 1 {
            h.chunks_exact_mut(geo().n).enumerate().for_each(|(i, o)| f(i, o));
        } else {
            pool.install(|| h.par_chunks_exact_mut(geo().n).enumerate().for_each(|(i, o)| f(i, o)));
        }
        g.send(self.e.ptr, &self.host[i][..t * geo().n])?;
        g.record(&self.fed[i])
    }
    /// The draft after the call's i-th token and its share, to `h_best`.
    fn fetch(&mut self, g: &Gpu, i: usize) -> Result<()> {
        g.recv(&mut self.h_best[..2], self.best.ptr + 8 * i as u64)?;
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
pub struct Pass<'a> {
    pub g: &'a Gpu,
    sc: &'a Scratch,
    pub t: usize,
    pub tb: usize,
    pub tbs: usize,
    pub pos: usize,
    /// a single token or a window on a pair of cards: the large products are split between them
    pair: Option<&'a PairMem>,
}

impl Pass<'_> {
    pub fn k(&self, name: &str) -> String {
        format!("{name}_{}", self.tb)
    }
    #[allow(clippy::too_many_arguments)]
    /// One layer: the mixer, then the experts. `mode` as in `Card::forward`. The result is still to be combined.
    fn layer(&self, l: &Layer, cache: &Cache, mut mode: i32, ple: Option<&PleMem>, flip: usize, tail: Tail, tap: Option<(&TapMem, usize)>, team: Option<&Team>) -> Result<()> {
        if let Some(w) = &l.ple {
            self.combine(&l.hc_mix, mode)?;
            self.ple(w, ple.expect("the engram layer's card has its memory"), flip, tail)?;
            mode = 2;
        }
        self.combine_hc(&l.hc_mix, mode)?;
        if let Some((m, k)) = tap {
            let (name, from) = if dflash::shape().mean { ("df_tap_mean", &self.sc.res) } else { ("df_tap", &self.sc.mixed) };
            launch!(self.g, name, (geo().n / 64, self.tbs), 64; from, &m.x, self.tb, m.w.layers.len(), k)?;
        }
        match (&l.mixer, cache) {
            (Mixer::Gdn(w), Cache::Gdn { s, conv, inp }) => self.gdn(w, s, conv, inp, flip, tail)?,
            (Mixer::Attn(w), Cache::Attn { k, v, idx_raw, idx_pool }) => self.attn(w, k, v, idx_raw, idx_pool)?,
            _ => unreachable!(),
        }
        self.combine_hc(&l.hc_ffn, 1)?;
        if self.tb == 16 { self.moe_many(&l.moe) } else { self.moe_few(&l.moe, l.index, team) }
    }
    /// y = m . x over the pass's tokens, the columns in `segs` separate products.
    pub fn mm(&self, m: &Mat, segs: usize, x: u64, y: u64) -> Result<()> {
        self.mm_of(m, m.groups, segs, self.tbs, x, y)
    }
    /// `mm` of one segment. On a pair each card makes half the row groups and takes the other's (kernels/pair.h).
    fn mm_split(&self, m: &Mat, x: u64, y: u64) -> Result<()> {
        let Some(p) = self.pair else { return self.mm(m, 1, x, y) };
        let half = m.groups.div_ceil(2);
        let ((r0, n), (o0, on)) = if p.k == 0 { ((0, half), (half, m.groups - half)) } else { ((half, m.groups - half), (0, half)) };
        ensure!(self.tbs == 1, "a pair splits single tokens and windows");
        let tb = self.tb;
        ensure!(m.groups * 64 * tb <= p.r, "a product of {} rows by {tb} tokens is larger than a pair's mailbox", m.groups * 64);
        let (seq, vals, flags) = p.next();
        let sbs = m.cols / 256;
        let waves = if sbs % 8 == 0 { 8 } else { 4 };
        ensure!(sbs % waves == 0, "no kernel for {} columns", m.cols);
        launch!(self.g, &format!("mmp_{}_{tb}_{waves}", m.ty), (n, 1), 64 * waves; &m.buf, x, y, m.cols, m.groups, r0, vals(p.far), flags(p.far), seq)?;
        launch!(self.g, "pair_take", (on, 1), 64; y, vals(p.mb.ptr), flags(p.mb.ptr), o0, tb, seq, p.bad)
    }
    /// `mm` with only the matrix's first `groups` * 64 rows.
    pub fn mm_rows(&self, m: &Mat, groups: usize, x: u64, y: u64) -> Result<()> {
        self.mm_of(m, groups, 1, self.tbs, x, y)
    }
    fn mm_of(&self, m: &Mat, groups: usize, segs: usize, tbs: usize, x: u64, y: u64) -> Result<()> {
        let sbs = m.cols / segs / 256;
        if self.tb == 16 && tbs * 16 * m.cols * 2 <= self.sc.xh.bytes {
            launch!(self.g, "to_half", (m.cols / 64, tbs), 64; x, &self.sc.xh, &self.sc.xs, m.cols)?;
            return self.mm_half(m, groups, segs, tbs, y);
        }
        let waves = match self.tb {
            1 | 4 | 8 if geo().flash && sbs % 10 == 0 => 10,
            1 | 4 | 8 if sbs % 8 == 0 => 8,
            1 => 4,
            4 | 8 if sbs % 4 == 0 => 4,
            4 => 2,
            16 if sbs % 4 == 0 => 4,
            16 if geo().flash && sbs % 5 == 0 => 5,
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
    /// y = m . the input the last product had, for prompts.
    fn mm_half(&self, m: &Mat, groups: usize, segs: usize, tbs: usize, y: u64) -> Result<()> {
        if m.cols == 640 {
            return launch!(self.g, &format!("mh_{}_2_5", m.ty), (tbs, groups), 128; &m.buf, &self.sc.xh, &self.sc.xs, y, m.cols, 1, groups);
        }
        let sbs = m.cols / segs / 256;
        let waves = if geo().flash && sbs % 5 == 0 { 5 } else if sbs % 4 == 0 { 4 } else if sbs % 2 == 0 { 2 } else { 1 };
        launch!(self.g, &format!("mh_{}_{waves}", m.ty), (tbs, groups * segs), 64 * waves; &m.buf, &self.sc.xh, &self.sc.xs, y, m.cols / segs, segs, groups)
    }
    /// Another product of the input the last one had.
    fn mm_same(&self, m: &Mat, x: u64, y: u64) -> Result<()> {
        if self.tb == 16 { self.mm_half(m, m.groups, 1, self.tbs, y) } else { self.mm(m, 1, x, y) }
    }
    /// As `mm`, but may leave partial sums, each over 512 columns: a small product of few tokens is faster so. Returns how many.
    fn mm_parts(&self, m: &Mat, x: u64, y: u64) -> Result<usize> {
        if self.tb == 16 || m.cols != geo().n || !matches!(m.ty, 0 | 8 | 30) {
            self.mm(m, 1, x, y)?;
            return Ok(1);
        }
        launch!(self.g, &format!("mf_{}_{}_8_1", m.ty, self.tb), (m.groups * (geo().n / 512), 1), 512; &m.buf, x, y, 512usize, geo().n / 512, m.groups)?;
        Ok(geo().n / 512)
    }
    /// Each token's best of n logits into `best`, and the probability token `share` (-1: none) gives its best.
    fn argmax(&self, v: &Buf, n: usize, share: i32, best: &Buf) -> Result<()> {
        let part = best.ptr + 256;
        launch!(self.g, &self.k("argmax"), (256, 1), 64; v, n, share, part)?;
        launch!(self.g, "argmax_all", (self.t, 1), 64; part, share, best)
    }
    /// This card's taps through their part of `fc`, added to what came from the cards before.
    fn tap_sum(&self, m: &TapMem) -> Result<()> {
        let Some(fc) = &m.w.fc else { return Ok(()) };
        if !m.w.before {
            return self.mm(fc, 1, m.x.ptr, m.feat.ptr);
        }
        self.mm(fc, 1, m.x.ptr, m.own.ptr)?;
        launch!(self.g, "df_add", (self.tbs * self.tb * geo().n / 1024, 1), 256; &m.feat, &m.own)
    }
    /// 1 when the pass's tokens may be taken back.
    fn spec(&self) -> i32 {
        (self.tb == 4 || self.tb == 8) as i32
    }
    /// `combine` and then `hc`; a single token's in one launch where it can (`hc_step`).
    fn combine_hc(&self, w: &Hc, mode: i32) -> Result<()> {
        if self.tb == 1 && self.tbs == 1 && !geo().flash && w.inject.is_none() && w.down.ty == 8 && w.up.ty == 8 {
            let s = self.sc;
            return launch!(self.g, "hc_step_8_1", (geo().n / 64, 1), 512; &s.res, &s.y, &s.inj, &w.norm, &s.xr, &s.ssq, mode, &w.down.buf, &s.hc_p, &w.up.buf, &s.mixed, &s.bar);
        }
        self.combine(w, mode)?;
        self.hc(w)
    }
    fn combine(&self, next: &Hc, mode: i32) -> Result<()> {
        let s = self.sc;
        launch!(self.g, &self.k("hc_combine"), (8, self.tbs), geo().n / 8; &s.res, &s.y, &s.inj, &next.norm, &s.xr, &s.ssq, mode)
    }
    /// The mixer's input from the residual: `mixed`, and the weights `inj` its output goes back with.
    fn hc(&self, w: &Hc) -> Result<()> {
        let s = self.sc;
        self.mm(&w.down, 4, s.xr.ptr, s.hc_p.ptr)?;
        // where the products with `inject` are, and how many rows a stream has there
        let (inj, rows) = match &w.inject {
            Some(m) => {
                if self.tb == 16 { self.mm_half(m, m.groups, 4, self.tbs, s.hc_i.ptr)? } else { self.mm(m, 4, s.xr.ptr, s.hc_i.ptr)? }
                (s.hc_i.ptr, 64)
            }
            None => (s.hc_p.f((320 - 64) * self.tb), 320),
        };
        if self.tb == 16 {
            launch!(self.g, "hc_lo", (self.tbs, 1), geo().lr; &s.hc_p, inj, rows, &s.ssq, &s.xh, &s.xs, &s.inj)?;
            return launch!(self.g, &format!("hc_mix_{}", w.up.ty), (self.tbs, geo().n / 64), 256; &w.up.buf, &s.xh, &s.xs, &s.xr, &s.ssq, &s.mixed);
        }
        let block = if w.up.ty == 8 && (self.tb == 1 || self.spec() == 1) { 512 } else { 256 };
        launch!(self.g, &format!("hc_up_{}_{}", w.up.ty, self.tb), (geo().n / 64, self.tbs), block; &w.up.buf, &s.hc_p, inj, rows, &s.xr, &s.ssq, &s.mixed, &s.inj, &s.rows4)
    }
    fn gdn(&self, w: &Gdn, st: &Buf, conv: &[Buf; 2], inp: &[Buf; 2], flip: usize, tail: Tail) -> Result<()> {
        let (s, new, spec) = (self.sc, flip ^ 1, self.spec());
        let c = if self.tb == 16 { &s.conv } else { &inp[new] };
        self.mm_split(&w.qkvz, s.mixed.ptr, s.proj.ptr)?;
        let (vh, qkvz) = (geo().vheads, geo().conv() + geo().val());
        let (ba, rows) = match &w.ba {
            Some(m) => {
                self.mm_same(m, s.mixed.ptr, s.ba.ptr)?;
                (s.ba.ptr, m.groups * 64)
            }
            None => (s.proj.f(qkvz * self.tb), w.qkvz.groups * 64),
        };
        launch!(self.g, &self.k("gdn_conv"), (33 + vh, self.tbs), 128; &s.proj, ba, rows, &w.conv, &conv[flip], &conv[new], c, self.t, tail.off, spec)?;
        if self.tb == 16 {
            if tail.pending > 0 {
                let i = &inp[flip];
                launch!(self.g, "gdn_core_1", (vh, 1), 128; st, i, tail.pending, i, &s.proj, &w.dt, &w.a, &w.norm, &s.mix_out, 0, 0)?;
            }
            launch!(self.g, "gdn_scan", (2 * vh, 1), 256; st, c, &w.dt, &w.a, &s.mix_out, self.t)?;
            launch!(self.g, "gdn_norm", (vh, self.tbs), 128; &s.mix_out, &s.proj, &w.norm, &s.xh, &s.xs, self.t)?;
            return self.mm_half(&w.out, w.out.groups, 1, self.tbs, s.y.ptr);
        }
        launch!(self.g, &self.k("gdn_core"), (vh, 1), 128; st, &inp[flip], tail.pending, c, &s.proj, &w.dt, &w.a, &w.norm, &s.mix_out, self.t, spec)?;
        self.mm_split(&w.out, s.mix_out.ptr, s.y.ptr)
    }
    /// Queries, and the tokens' entries in the attention's caches.
    fn attn_inputs(&self, w: &Attn, k: &Buf, v: &Buf, raw: &Buf, pool: &Buf) -> Result<()> {
        let (s, t, pos) = (self.sc, self.t, self.pos);
        self.mm_split(&w.qkv, s.mixed.ptr, s.proj.ptr)?;
        self.mm_same(&w.idx, s.mixed.ptr, s.idx_y.ptr)?;
        launch!(self.g, &self.k("attn_prep"), (geo().heads + 4, t), 64; &s.proj, &w.q_norm, &w.k_norm, &s.q, k, v, pos)?;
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
        launch!(self.g, "attn", (geo().head_groups * parts, t), 64; &s.q, k, v, &s.idx_sel, pos, parts, &s.att_a, &s.att_ml)?;
        launch!(self.g, &self.k("attn_fin"), (geo().heads, t), 64; &s.att_a, &s.att_ml, &s.proj, &s.mix_out, parts)?;
        self.mm_split(&w.out, s.mix_out.ptr, s.y.ptr)
    }
    fn route(&self, w: &Moe) -> Result<()> {
        let s = self.sc;
        let parts = self.mm_parts(&w.router, s.mixed.ptr, s.rlog.ptr)?;
        launch!(self.g, &self.k("route"), (self.t, 1), 64; &s.rlog, &s.sel, &s.wsel, parts)
    }
    fn record_moe(&self, layer: usize, w: &Moe, tap: &mut Vec<MoeTap>) -> Result<()> {
        let (s, t, tb, padded) = (self.sc, self.t, self.tb, self.tbs * self.tb);
        let k = geo().topk;
        let mut sel = vec![0i32; t * k];
        let (mut router, mut input, mut output) = (vec![0f32; padded * geo().router_rows()], vec![0f32; padded * geo().n], vec![0f32; padded * geo().n]);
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
                sel: sel[i * k..][..k].to_vec(),
                router: row(&router, geo().router_rows(), geo().experts),
                input: row(&input, geo().n, geo().n),
                output: row(&output, geo().n, geo().n),
            });
        }
        Ok(())
    }
    /// For experts that take turns on the card: copies those of the pass's picks that have no slot, and returns where every pick's
    /// expert is. For passes of few tokens, whose picks the slots hold at once.
    fn fetch(&self, w: &Moe) -> Result<u64> {
        let Some(h) = &w.home else { return Ok(self.sc.sel.ptr) };
        self.plan(h, 0, false)?;
        self.copies(w, h, 0, false)?;
        Ok(self.sc.place.ptr)
    }
    fn plan(&self, h: &Home, round: usize, split: bool) -> Result<()> {
        launch!(self.g, "cache_plan", (1, 1), geo().experts; &self.sc.sel, &self.sc.place, &h.books, h.slots, self.t * geo().topk, round, split as i32)
    }
    /// The copies of a round, on the second stream with `side`.
    fn copies(&self, w: &Moe, h: &Home, round: usize, side: bool) -> Result<()> {
        let a = &mut [(&h.books).raw(), h.ram.as_ptr() as u64, (&w.gate.buf).raw(), (&w.up.buf).raw(), (&w.down.buf).raw(), h.gw.raw(), h.dw.raw(), round.raw()];
        if side { self.g.launch_side("cache_fetch", (SIDE_FETCHERS, 1), 256, a) } else { self.g.launch_raw("cache_fetch", (FETCHERS, 1), 256, a) }
    }
    /// On all cards with `team`.
    fn moe_few(&self, w: &Moe, layer: usize, team: Option<&Team>) -> Result<()> {
        let (s, t, tb) = (self.sc, self.t, self.tb);
        self.route(w)?;
        let sel = self.fetch(w)?;
        let (picks, frg, ng, gub) = (geo().topk + 1, geo().ff / 64, geo().n / 64, geo().n / 4);
        let sh_up = w.sh_gu.buf.ptr + w.sh_up_off;
        if tb > 1 {
            let (gu, down) = (format!("moe_guw_{}_{}", w.gate.ty, w.sh_gu.ty), format!("moe_downw_{}_{}", w.down.ty, w.sh_down.ty));
            let jobs = geo().topk * t + t.div_ceil(4);
            if let Some(p) = self.pair {
                return self.moe_pair(w, p, &gu, &down, sel);
            }
            if let Some(m) = team
                && let Some(x) = m.x
            {
                let p = m.cards;
                let seq = x.seq.get().wrapping_add(1);
                x.seq.set(seq);
                let (boxes, flags, bad) = (x.boxes.as_ptr() as u64, x.flags.as_ptr() as u64, x.bad.as_ptr() as u64);
                let of = |c: usize| (boxes + ((c + 1) * BOX * F) as u64, flags + ((c + 1) * FLAG * F) as u64);
                launch!(self.g, "share_post", (t, 1), 256; &s.rows4, &s.sel, &s.wsel, p, m.home, boxes, flags, seq)?;
                for (k, c) in &m.others {
                    let (g, s, e) = (&c.gpu, &c.sc, c.shares[layer].as_ref().context("a card lacks its share of the experts")?);
                    g.bind()?;
                    launch!(g, "share_take", (t, 1), 256; boxes, flags, seq, bad, p, *k, &s.sel, &s.wsel, &s.rows4)?;
                    launch!(g, &gu, (8 * t * 8, 1), 512; &e.gate.buf, &e.up.buf, 0u64, 0u64, &s.sel, &s.rows4, &s.moe_h, t)?;
                    launch!(g, &down, (32, 8 * t), 128; &e.down.buf, 0u64, &s.sel, &s.moe_h, &s.jy, t)?;
                    launch!(g, "share_answer", (t, 1), 512; &s.jy, &s.sel, &s.wsel, of(*k).0, of(*k).1, seq)?;
                }
                self.g.bind()?;
                launch!(self.g, &gu, (jobs * 8, 1), 512; &w.gate.buf, &w.up.buf, &w.sh_gu.buf, sh_up, &s.sel, &s.rows4, &s.moe_h, t)?;
                launch!(self.g, &down, (32, jobs), 128; &w.down.buf, &w.sh_down.buf, &s.sel, &s.moe_h, &s.jy, t)?;
                return launch!(self.g, "share_all", (t, 1), 512; &s.jy, &s.sel, &s.wsel, tb, p, m.home, boxes, BOX, flags, FLAG, seq, bad, &s.y);
            }
            launch!(self.g, &gu, (jobs * frg, 1), gub; &w.gate.buf, &w.up.buf, &w.sh_gu.buf, sh_up, sel, &s.rows4, &s.moe_h, t)?;
            launch!(self.g, &down, (ng, jobs), 128; &w.down.buf, &w.sh_down.buf, sel, &s.moe_h, &s.jy, t)?;
            return launch!(self.g, "moe_sumw", (ng, t), 64; &s.jy, &s.wsel, &s.y, tb);
        }
        if let Some(m) = team
            && let (Some(c), Some(me)) = (m.crew, m.me)
        {
            return self.moe_rows(w, layer, sel, m, c, me);
        }
        if let Some(p) = self.pair {
            return self.moe_pair1(w, p, sel);
        }
        if geo().flash {
            launch!(self.g, &format!("moe_gu1_{}_{}", w.gate.ty, w.sh_gu.ty), (picks * frg, 1), gub; &w.gate.buf, &w.up.buf, &w.sh_gu.buf, sh_up, sel, &s.mixed, &s.moe_h)?;
        } else {
            // kernels/wide.h: each row group's columns over two blocks
            launch!(self.g, &format!("moe_guq_{}_{}", w.gate.ty, w.sh_gu.ty), (picks * frg * 2, 1), gub; &w.gate.buf, &w.up.buf, &w.sh_gu.buf, sh_up, sel, &s.mixed, &s.moe_h, &s.guq)?;
        }
        launch!(self.g, &format!("moe_down2_{}_{}", w.down.ty, w.sh_down.ty), (2 * ng, 1), 64 * picks; &w.down.buf, &w.sh_down.buf, sel, &s.wsel, &s.moe_h, &s.y, &s.down_half, &s.down_cnt)
    }
    /// A window's experts on a pair: each card the picks of half the experts, then the two swap what they made
    /// (kernels/pair.h); y bit for bit as one card makes it.
    fn moe_pair(&self, w: &Moe, p: &PairMem, gu: &str, down: &str, sel: u64) -> Result<()> {
        let (s, t, tb) = (self.sc, self.t, self.tb);
        let (frg, ng, gub, picks) = (geo().ff / 64, geo().n / 64, geo().n / 4, geo().topk + 1);
        ensure!(t * picks * geo().n <= p.r, "a window's experts are larger than a pair's mailbox");
        let (seq, vals, flags) = p.next();
        // card 0 also the shared expert, whose jobs come last
        let jobs = geo().topk * t + if p.k == 0 { t.div_ceil(4) } else { 0 };
        launch!(self.g, "pair_strike", (1, 1), 64; sel, &p.sel, p.k, t)?;
        launch!(self.g, gu, (jobs * frg, 1), gub; &w.gate.buf, &w.up.buf, &w.sh_gu.buf, w.sh_gu.buf.ptr + w.sh_up_off, &p.sel, &s.rows4, &s.moe_h, t)?;
        launch!(self.g, down, (ng, jobs), 128; &w.down.buf, &w.sh_down.buf, &p.sel, &s.moe_h, &s.jy, t)?;
        launch!(self.g, "pair_rows", (t * picks, 1), 256; &s.jy, &p.sel, p.k, vals(p.far), flags(p.far), vals(p.mb.ptr), flags(p.mb.ptr), seq, p.bad)?;
        launch!(self.g, "moe_sumw", (ng, t), 64; &s.jy, &s.wsel, &s.y, tb)
    }
    /// A single token's experts on a pair, each card half the rows of gate | up and of down (kernels/pair.h); y bit for
    /// bit as one card makes it.
    fn moe_pair1(&self, w: &Moe, p: &PairMem, sel: u64) -> Result<()> {
        let s = self.sc;
        let (picks, frg, ng, gub) = (geo().topk + 1, geo().ff / 64, geo().n / 64, geo().n / 4);
        ensure!(frg % 2 == 0 && ng % 2 == 0, "experts of an odd number of row groups");
        let (seq, vals, flags) = p.next();
        let sh_up = w.sh_gu.buf.ptr + w.sh_up_off;
        launch!(self.g, &format!("moe_gu1p_{}_{}", w.gate.ty, w.sh_gu.ty), (picks * frg / 2, 1), gub; &w.gate.buf, &w.up.buf, &w.sh_gu.buf, sh_up, sel, &s.mixed, &s.moe_h, p.k, vals(p.far), flags(p.far), seq)?;
        launch!(self.g, "pair_take_h", (picks * frg / 2, 1), 64; &s.moe_h, vals(p.mb.ptr), flags(p.mb.ptr), 1 - p.k, seq, p.bad)?;
        let (seq, vals, flags) = p.next();
        let (r0, o0) = if p.k == 0 { (0, ng / 2) } else { (ng / 2, 0) };
        launch!(self.g, &format!("moe_down1p_{}_{}", w.down.ty, w.sh_down.ty), (ng / 2, 1), 64 * picks; &w.down.buf, &w.sh_down.buf, sel, &s.wsel, &s.moe_h, &s.y, r0, vals(p.far), flags(p.far), seq)?;
        launch!(self.g, "pair_take", (ng / 2, 1), 64; &s.y, vals(p.mb.ptr), flags(p.mb.ptr), o0, 1usize, seq, p.bad)
    }
    /// One token's experts on all cards, each its rows of them (kernels/rows.h); y as `moe_few` leaves it, bit for bit.
    fn moe_rows(&self, w: &Moe, layer: usize, sel: u64, m: &Team, crew: &Crew, me: &Card) -> Result<()> {
        let (s, p, home) = (self.sc, m.cards, m.home);
        let seq = crew.seq.get().wrapping_add(1);
        crew.seq.set(seq);
        let bad = crew.bad.as_ptr() as u64;
        let (picks, frg, ng, gub) = (geo().topk + 1, geo().ff / 64, geo().n / 64, geo().n / 4);
        let (gu, down) = (format!("moe_gup_{}_{}", w.gate.ty, w.sh_gu.ty), format!("moe_downp_{}_{}", w.down.ty, w.sh_down.ty));
        let run = |g: &Gpu, k: usize, r: &Rows, o: &RowMem, sel: u64, x: u64, ws: u64, y: u64| -> Result<()> {
            g.bind()?;
            launch!(g, &gu, (picks * frg / p, 1), gub; &r.gate.buf, &r.up.buf, &r.sh_gu.buf, r.sh_gu.buf.ptr + r.sh_up_off, sel, x, ws, &o.bx, p, k, home, seq, bad)?;
            launch!(g, &down, (ng / p, 1), 64 * picks; &r.down.buf, &r.sh_down.buf, sel, ws, y, &o.bx, p, k, home, seq, bad)
        };
        for (k, c) in &m.others {
            let o = c.rmem.as_ref().unwrap();
            c.gpu.tag(" other");
            run(&c.gpu, *k, &c.rows[layer], o, o.sel.ptr, 0, o.ws.ptr, 0)?;
            c.gpu.tag("");
        }
        self.g.tag(" home");
        run(self.g, home, &me.rows[layer], me.rmem.as_ref().unwrap(), sel, s.mixed.ptr, s.wsel.ptr, s.y.ptr)?;
        self.g.tag("");
        Ok(())
    }
    fn moe_many(&self, w: &Moe) -> Result<()> {
        let (s, t) = (self.sc, self.t);
        self.route(w)?;
        let (picks, ng, frg) = (t * geo().topk, geo().n / 64, geo().ff / 64);
        // at most this many jobs of 16; a block past the real count leaves at once
        let jobs = picks / 16 + picks.min(geo().experts);
        // `route` has left `mixed` in 16 bits
        let (js, hs) = (s.jx.ptr + (jobs * geo().n * 16 * 2) as u64, s.moe_h.ptr + (jobs * geo().ff * 16 * 2) as u64);
        launch!(self.g, "to_rows16", (ng, self.tbs), 64; &s.xh, &s.rows, geo().n)?;
        // the work of the picks `sel` has a place for
        let work = |sel: u64| -> Result<()> {
            launch!(self.g, "moe_jobs", (1, 1), geo().experts; sel, t, &s.njobs, &s.jexp, &s.jpair)?;
            launch!(self.g, "moe_gather", (ng, jobs), 64; &s.rows, &s.xs, &s.njobs, &s.jpair, &s.jx, js)?;
            launch!(self.g, &format!("moe_gu16_{}", w.gate.ty), (frg, jobs), 256; &w.gate.buf, &w.up.buf, &s.njobs, &s.jexp, &s.jpair, &s.jx, js, &s.moe_h, hs)?;
            launch!(self.g, &format!("moe_down16_{}", w.down.ty), (ng, jobs), 64; &w.down.buf, &s.njobs, &s.jexp, &s.jpair, &s.moe_h, hs, &s.jy)
        };
        if let Some(h) = &w.home {
            // the second stream copies experts while this one works on those that are here: see kernels/cache.h
            let (g, e, at) = (self.g, &s.turns, |k: usize| s.place.ptr + (k * picks * F) as u64);
            self.plan(h, 0, true)?;
            g.side_after(&e[0])?;
            self.copies(w, h, 0, true)?;
            g.record_side(&e[1])?;
            work(at(0))?;
            self.plan(h, 1, true)?;
            g.side_after(&e[2])?;
            self.copies(w, h, 1, true)?;
            g.record_side(&e[3])?;
            g.after(&e[1])?;
            work(at(1))?;
            g.after(&e[3])?;
            work(at(2))?;
            self.plan(h, 2, true)?;
            self.copies(w, h, 2, false)?;
            work(at(3))?;
        } else {
            work(s.sel.ptr)?;
        }
        // last, as it takes the place of `mixed` in 16 bits
        let h = s.sh_gu.f(self.tbs * 16 * 2 * geo().ff);
        self.mm_same(&w.sh_gu, s.mixed.ptr, s.sh_gu.ptr)?;
        launch!(self.g, "swiglu16", (frg, self.tbs), 64; &s.sh_gu, h)?;
        self.mm(&w.sh_down, 1, h, s.sh_y.ptr)?;
        launch!(self.g, "moe_sum16", (ng, self.tbs), 64; &s.jy, &s.sh_y, &s.wsel, &s.y, t)
    }
    fn ple(&self, w: &Ple, m: &PleMem, flip: usize, tail: Tail) -> Result<()> {
        let (s, t) = (self.sc, self.t);
        launch!(self.g, &self.k("to_tb"), (geo().n / 64, self.tbs), 64; &m.ple, &m.ple_tb, geo().n, t)?;
        self.mm(&w.kv, 1, m.ple_tb.ptr, m.proj.ptr)?;
        launch!(self.g, &self.k("ple_gate"), (4, t), 64; &m.proj, &s.res, &w.norm_key, &w.norm_query, &w.norm_conv, &m.gated, &m.gn)?;
        launch!(self.g, &self.k("ple_conv"), (geo().d / 64, t), 64; &m.gated, &m.gn, &w.conv, &m.hist[flip], &m.hist[flip ^ 1], &s.res, t, tail.skip, self.spec())
    }
    /// The draft layer's residual from T embeddings in `e` and the hidden states before them: rows of `res`, stored in
    /// blocks of from.0 tokens, beginning at row from.1 (-1: `h0`, then row 0).
    fn mtp_in(&self, m: &MtpMem, from: (usize, i32)) -> Result<()> {
        launch!(self.g, &self.k("mtp_in"), (5, self.t), 64; &m.e, &self.sc.res, from.0, from.1, &m.h0, &m.w.enorm, &m.w.hnorm, &m.x)?;
        self.mm_of(&m.w.eh, m.w.eh.groups, 1, 4 * self.tbs, m.x.ptr, self.sc.res.ptr)
    }
    /// Keeps the hidden state of the pass's last token.
    fn mtp_last(&self, m: &MtpMem) -> Result<()> {
        launch!(self.g, "take_row", (geo().d / 64, 1), 64; &self.sc.res, self.tb, self.t - 1, &m.h0)
    }
    /// Takes the tokens the model has just read into the draft layer's cache: its attention's inputs, no more.
    fn mtp_read(&self, m: &MtpMem) -> Result<()> {
        let (s, l) = (self.sc, &m.w.layer);
        launch!(self.g, &self.k("mtp_in"), (5, self.t), 64; &m.e, &s.res, self.tb, -1, &m.h0, &m.w.enorm, &m.w.hnorm, &m.x)?;
        self.mtp_last(m)?;
        self.mm_of(&m.w.eh, m.w.eh.groups, 1, 4 * self.tbs, m.x.ptr, s.res.ptr)?;
        self.combine_hc(&l.hc_mix, 2)?;
        let (Mixer::Attn(w), Cache::Attn { k, v, idx_raw, idx_pool }) = (&l.mixer, &m.cache) else { unreachable!() };
        self.attn_inputs(w, k, v, idx_raw, idx_pool)
    }
}
