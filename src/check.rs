//! Checks of the engine against independent references, and its benchmark.
use crate::engine::{Engine, MoeTap, Want};
use crate::gguf::{Gguf, Ty};
use crate::hip::Gpu;
use crate::model::geo;
use crate::{launch, pack};
use anyhow::{Context, Result, ensure};
use rayon::prelude::*;
use serde::Deserialize;
use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;

/// Marks the 16-bit kernels in the list below.
const HALF: usize = 1 << 20;

/// The 16-bit kernels sum up 16 products, the inputs at most 256, before they go on in 32 bits: more than 65504 would
/// overflow. Looks for the largest such sum any matrix of the model allows.
pub fn range(g: &Gguf) -> Result<()> {
    let (mut most, mut of) = (0f32, String::new());
    for name in g.names() {
        let Ok(t) = g.tensor(name) else { continue };
        if t.cols % 256 != 0 || t.rows < 2 || name == "per_layer_token_embd.weight" || name == "token_embd.weight" || pack::super_words(t.ty).is_none() {
            continue;
        }
        let m = (0..t.rows).into_par_iter().map_init(|| vec![0f32; t.cols], |v, r| {
            pack::dequant_row(t.ty, t.row(r), v);
            v.chunks_exact(16).map(|c| c.iter().map(|x| x.abs()).sum::<f32>()).fold(0f32, f32::max)
        }).reduce(|| 0f32, f32::max);
        if m > most {
            (most, of) = (m, name.clone());
        }
    }
    println!("largest sum in 16 bits: {:.0} of 65504 ({of})", most * 256.0);
    ensure!(most * 256.0 < 65504.0, "{of}: too large for the 16-bit kernels");
    Ok(())
}

/// Every matrix kernel against a scalar product over the GGUF's own rows, on one card.
pub fn kernels(g: &Gguf, gpu: &Gpu) -> Result<()> {
    range(g)?;
    let mut seen = vec![];
    let names = [
        "blk.0.attn_qkv_gate.weight", "blk.0.ffn_gate_exps.weight", "blk.24.ffn_gate_exps.weight", "output.weight",
        "blk.0.ffn_gate_inp.weight", "blk.3.indexer.q_proj.weight", "blk.16.ffn_down_exps.weight",
        "blk.1.attn_qkv.weight", "blk.0.ffn_down_shexp.weight", "blk.1.ssm_out.weight",
    ];
    let mut seed = 1u64;
    let mut rnd = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 40) as f32 / (1u64 << 23) as f32 - 1.0
    };
    for name in names {
        // the models name some differently; the types experts alone have are checked with them
        let Ok(t) = g.tensor(name) else { continue };
        let sbs = t.cols / 256;
        if !pack::packs(t.ty, t.cols) || seen.contains(&(t.ty, sbs)) || geo().flash && name.contains("_exps") {
            continue;
        }
        seen.push((t.ty, sbs));
        let rows = 128.min(t.rows);
        let raw: Vec<&[u8]> = (0..rows).map(|r| t.row(r)).collect();
        let p = pack::pack(t.ty, t.cols, &raw);
        let w = gpu.upload(&p.words)?;
        // (tokens, waves, 64s of columns a wave or 0 for an equal share of all)
        let whole = [(1, 4), (1, 8), (4, 2), (4, 4), (4, 8), (8, 4), (8, 8), (16, 1), (16, 4)].map(|(tb, w)| (tb, w, 0));
        let fine = [(1, 8, 1), (4, 8, 1), (8, 8, 1), (4, 16, 2), (8, 16, 2)];
        let halves = [1, 2, 4].map(|w| (16, w, HALF));
        let flash = [(1, 10, 0), (4, 10, 0), (8, 10, 0), (16, 5, 0), (16, 5, HALF)].into_iter().filter(|_| geo().flash);
        for (tb, waves, cells) in whole.into_iter().chain(fine).chain(halves).chain(flash) {
            let (half, cells) = (cells == HALF, cells % HALF);
            let of = if cells == 0 { t.cols } else { waves * cells * 64 };   // columns of one partial sum
            if if cells == 0 { t.cols % (256 * waves) != 0 } else { t.cols % of != 0 || !matches!(t.ty as i32, 0 | 8 | 30) } {
                continue;
            }
            let segs = t.cols / of;
            let x: Vec<f32> = (0..t.cols * tb).map(|_| rnd()).collect();
            let dx = gpu.upload(&x)?;
            let one = p.groups * 64 * tb;
            let dy = gpu.alloc(segs * one * 4)?;
            let name = if half { format!("mh_{}_{waves}", t.ty as i32) } else if cells == 0 { format!("mm_{}_{tb}_{waves}", t.ty as i32) } else { format!("mf_{}_{tb}_{waves}_{cells}", t.ty as i32) };
            if half {
                let (h, c) = (gpu.alloc(x.len() * 2)?, gpu.alloc(x.len() / 16)?);
                launch!(gpu, "to_half", (t.cols / 64, 1), 64; &dx, &h, &c, t.cols)?;
                launch!(gpu, &name, (1, p.groups), 64 * waves; &w, &h, &c, &dy, of, 1usize, p.groups)?;
                gpu.sync()?;
            } else {
                launch!(gpu, &name, (p.groups * segs, 1), 64 * waves; &w, &dx, &dy, of, segs, p.groups)?;
            }
            let mut parts = vec![0f32; segs * one];
            gpu.get(&mut parts, dy.ptr)?;
            gpu.sync()?;
            let y: Vec<f32> = (0..rows * tb).map(|i| parts.iter().skip(i).step_by(one).sum()).collect();
            let (mut row, mut worst) = (vec![0f32; t.cols], 0f64);
            for r in 0..rows {
                pack::dequant_row(t.ty, t.row(r), &mut row);
                for k in 0..tb {
                    let (mut s, mut a) = (0f64, 0f64);
                    for c in 0..t.cols {
                        let v = row[c] as f64 * x[c * tb + k] as f64;
                        s += v;
                        a += v.abs();
                    }
                    worst = worst.max((s - y[r * tb + k] as f64).abs() / a.max(1e-30));
                }
            }
            println!("{:<6} {:>5} cols, {tb:>2} tokens, {waves} waves{}{}: largest error {worst:.1e}", format!("{:?}", t.ty), t.cols, if cells == 0 { String::new() } else { format!(" of {} columns", cells * 64) }, if half { ", 16 bits" } else { "" });
            ensure!(worst < if half { 1e-3 } else { 2e-6 }, "{name}: the kernel does not compute the matrix product");
        }
    }
    ensure!(seen.iter().any(|s| s.0 == Ty::Q8_0), "nothing was checked");
    experts(g, gpu)
}

/// The kernels of the experts against scalar sums over the GGUF's rows: one token, and 16 tokens in 16 bits. Every pair of types
/// the model's layers have, with the first `topk` experts.
fn experts(g: &Gguf, gpu: &Gpu) -> Result<()> {
    let z = geo();
    let (n, ff, k) = (z.n, z.ff, z.topk);
    let mut seen = vec![];
    for l in 0.. {
        let name = |s: &str| format!("blk.{l}.ffn_{s}.weight");
        if !g.has(&name("gate_exps")) {
            break;
        }
        let t = |s: &str| g.tensor(&name(s));
        let of = [t("gate_exps")?, t("up_exps")?, t("down_exps")?, t("gate_shexp")?, t("up_shexp")?, t("down_shexp")?];
        let types = of.each_ref().map(|t| t.ty);
        if seen.contains(&types) {
            continue;
        }
        seen.push(types);
        let rows = |i: usize| [ff, ff, n][i % 3] * if i < 3 { k } else { 1 };
        let mut w = vec![];
        for (i, t) in of.iter().enumerate() {
            let raw: Vec<&[u8]> = (0..rows(i)).map(|r| t.row(r)).collect();
            w.push(gpu.upload(&pack::pack(t.ty, t.cols, &raw).words)?);
        }
        // row r of matrix i times x
        let dot = |i: usize, r: usize, x: &dyn Fn(usize) -> f64| {
            let mut row = vec![0f32; of[i].cols];
            pack::dequant_row(of[i].ty, of[i].row(r), &mut row);
            row.iter().enumerate().map(|(c, v)| *v as f64 * x(c)).sum::<f64>()
        };
        let x: Vec<f32> = (0..n).map(|c| ((c * 7919 + 13) % 1009) as f32 / 504.0 - 1.0).collect();
        let ws: Vec<f32> = (0..=k).map(|e| 0.05 + e as f32 * 0.02).collect();
        let part = |e: usize| if e < k { (0, e) } else { (3, 0) };   // the first matrix and the place in it
        let h: Vec<f64> = (0..(k + 1) * ff).into_par_iter().map(|i| {
            let (m, e) = part(i / ff);
            let (a, b) = (dot(m, e * ff + i % ff, &|c| x[c] as f64), dot(m + 1, e * ff + i % ff, &|c| x[c] as f64));
            a / (1.0 + (-a).exp()) * b
        }).collect();
        let each: Vec<f64> = (0..(k + 1) * n).into_par_iter().map(|i| {
            let (m, e) = part(i / n);
            dot(m + 2, e * n + i % n, &|c| h[i / n * ff + c])
        }).collect();
        let y: Vec<f64> = (0..n).map(|r| (0..=k).map(|e| ws[e] as f64 * each[e * n + r]).sum()).collect();
        let far = |a: &[f32], b: &[f64]| {
            let (d, s) = a.iter().zip(b).fold((0f64, 0f64), |(d, s), (a, b)| (d + (*a as f64 - b).powi(2), s + b * b));
            (d / s).sqrt()
        };
        let sel: Vec<i32> = (0..k as i32).collect();
        let (dsel, dx, dws) = (gpu.upload(&sel)?, gpu.upload(&x)?, gpu.upload(&ws)?);
        let (dh, dy) = (gpu.alloc(h.len() * 4)?, gpu.alloc(n * 4)?);
        let (gu, down) = (format!("{}_{}", types[0] as i32, types[3] as i32), format!("{}_{}", types[2] as i32, types[5] as i32));
        // as the engine runs them (src/engine.rs `moe_few`); moe_down2's counts and moe_guq's start at 0
        let (half, cnt, guq) = (gpu.alloc(2 * n * 4)?, gpu.zeros(n / 64 * 4)?, gpu.zeros((k + 1) * ff / 64 * (2 * 2 * 64 + 1) * 4)?);
        if z.flash {
            launch!(gpu, &format!("moe_gu1_{gu}"), ((k + 1) * ff / 64, 1), n / 4; &w[0], &w[1], &w[3], &w[4], &dsel, &dx, &dh)?;
        } else {
            launch!(gpu, &format!("moe_guq_{gu}"), ((k + 1) * ff / 64 * 2, 1), n / 4; &w[0], &w[1], &w[3], &w[4], &dsel, &dx, &dh, &guq)?;
        }
        launch!(gpu, &format!("moe_down2_{down}"), (n / 32, 1), 64 * (k + 1); &w[2], &w[5], &dsel, &dws, &dh, &dy, &half, &cnt)?;
        let (mut gh, mut gy) = (vec![0f32; h.len()], vec![0f32; n]);
        gpu.get(&mut gh, dh.ptr)?;
        gpu.get(&mut gy, dy.ptr)?;
        // 16 bits: 16 tokens with the input times 1, 1/2, 1 ..., an expert a job
        let rows16: Vec<f32> = (0..16 * n).map(|i| x[i / 16] * if i % 2 == 0 { 1.0 } else { 0.5 }).collect();
        let (d16, xh, xs) = (gpu.upload(&rows16)?, gpu.alloc(16 * n * 2)?, gpu.alloc(n)?);
        launch!(gpu, "to_half", (n / 64, 1), 64; &d16, &xh, &xs, n)?;
        let (jx, js) = (gpu.alloc(k * 16 * n * 2)?, gpu.alloc(k * n)?);
        let (jh, hs, jy) = (gpu.alloc(k * 16 * ff * 2)?, gpu.alloc(k * ff)?, gpu.zeros(16 * k * n * 4)?);
        let (rows, all) = (gpu.alloc(16 * n * 2)?, gpu.upload(&(0..16 * k as i32).map(|p| p % k as i32).collect::<Vec<_>>())?);
        let (nj, je, jp) = (gpu.alloc(4)?, gpu.alloc(4 * (k + z.experts))?, gpu.alloc(64 * (k + z.experts))?);
        launch!(gpu, "to_rows16", (n / 64, 1), 64; &xh, &rows, n)?;
        launch!(gpu, "moe_jobs", (1, 1), z.experts; &all, 16, &nj, &je, &jp)?;
        launch!(gpu, "moe_gather", (n / 64, k), 64; &rows, &xs, &nj, &jp, &jx, &js)?;
        launch!(gpu, &format!("moe_gu16_{}", types[0] as i32), (ff / 64, k), 256; &w[0], &w[1], &nj, &je, &jp, &jx, &js, &jh, &hs)?;
        launch!(gpu, &format!("moe_down16_{}", types[2] as i32), (n / 64, k), 64; &w[2], &nj, &je, &jp, &jh, &hs, &jy)?;
        let mut g16 = vec![0f32; 16 * k * n];
        gpu.get(&mut g16, jy.ptr)?;
        gpu.sync()?;
        let off = [0, 2, 14].map(|t| far(&g16[t * k * n..][..k * n], &each[..k * n])).into_iter().fold(0f64, f64::max);
        println!("experts {:?} {:?}, shared {:?} {:?} (layer {l}): gate and up {:.1e} off, all {:.1e}; 16 tokens in 16 bits {off:.1e}", types[0], types[2], types[3], types[5], far(&gh, &h), far(&gy, &y));
        ensure!(far(&gh, &h) < 2e-6 && far(&gy, &y) < 2e-6 && off < 2e-3, "the kernels do not compute these experts");
    }
    Ok(())
}

#[derive(Deserialize)]
pub struct Reference {
    prompt: Vec<i32>,
    tokens: Vec<i32>,
}

/// Greedy continuation of `prompt`. `chunked`: read the prompt in chunks, else token by token.
pub fn greedy(e: &mut Engine, prompt: &[i32], n: usize, chunked: bool) -> Result<Vec<i32>> {
    e.reset()?;
    let (last, head) = prompt.split_last().context("an empty prompt")?;
    if chunked {
        e.read(head, |_| true)?;
    } else {
        for t in head {
            e.step(*t, Want::Nothing)?;
        }
    }
    e.step(*last, Want::Best)?;
    let mut out = vec![e.best(0)];
    while out.len() < n {
        e.step(*out.last().unwrap(), Want::Best)?;
        out.push(e.best(0));
    }
    Ok(out)
}

/// Greedy streams against another engine's: {"name": {"prompt": [ids], "tokens": [ids]}}.
pub fn compare(e: &mut Engine, file: &Path) -> Result<()> {
    let refs: BTreeMap<String, Reference> = serde_json::from_slice(&std::fs::read(file)?)?;
    for (name, r) in &refs {
        for chunked in [false, true] {
            let out = greedy(e, &r.prompt, r.tokens.len(), chunked)?;
            let same = out.iter().zip(&r.tokens).take_while(|(a, b)| a == b).count();
            println!("{name:<12} {:<14} {same} of {} tokens agree", if chunked { "chunked" } else { "token by token" }, r.tokens.len());
            if same < r.tokens.len() {
                // a real difference, or two candidates the engines' roundings order differently?
                let ctx: Vec<i32> = r.prompt.iter().chain(&out[..same]).copied().collect();
                let l = logits(e, &ctx, chunked)?;
                let (a, b) = (out[same] as usize, r.tokens[same] as usize);
                let rank = l.iter().filter(|v| **v > l[b]).count() + 1;
                println!("    ours {a}, the reference's {b} is our rank {rank}, {:.3} logits behind", l[a] - l[b]);
            }
        }
    }
    Ok(())
}

/// The longest prompt of a reference file, with its continuation.
pub fn longest_prompt(file: &Path) -> Result<Vec<i32>> {
    let refs: BTreeMap<String, Reference> = serde_json::from_slice(&std::fs::read(file)?)?;
    let r = refs.into_values().max_by_key(|r| r.prompt.len()).context("an empty reference file")?;
    Ok([r.prompt, r.tokens].concat())
}

/// Prompt reading at some lengths, then decoding right after each.
pub fn bench(e: &mut Engine, lengths: &[usize], gen_tokens: usize) -> Result<()> {
    // varied ids so that routing and the engram see ordinary spread; fixed, so that runs compare
    let ids = |n: usize| -> Vec<i32> { (0..n).map(|i| 1000 + (((i as u64).wrapping_mul(2654435761) >> 7) % 60000) as i32).collect() };
    e.read(&ids(64), |_| true)?; // warm-up
    e.step(1000, Want::Best)?;
    crate::hip::report(e.first_gpu(), "warm-up", 1);
    println!("{:>8} {:>14} {:>14}", "prompt", "read tok/s", "write tok/s");
    for &n in lengths {
        e.reset()?;
        e.sync()?;
        let p = ids(n);
        let t0 = Instant::now();
        e.read(&p, |_| true)?;
        e.sync()?;
        let read = n as f64 / t0.elapsed().as_secs_f64();
        crate::hip::report(e.first_gpu(), "reading, a token", n);
        e.step(1000, Want::Best)?;
        let t0 = Instant::now();
        for _ in 0..gen_tokens {
            e.step(e.best(0), Want::Best)?;
        }
        println!("{n:>8} {read:>14.1} {:>14.1}", gen_tokens as f64 / t0.elapsed().as_secs_f64());
        crate::hip::report(e.first_gpu(), "writing, a token", gen_tokens);
    }
    Ok(())
}

/// The logits after `toks`.
fn logits(e: &mut Engine, toks: &[i32], chunked: bool) -> Result<Vec<f32>> {
    e.reset()?;
    let (last, head) = toks.split_last().context("no tokens")?;
    if chunked {
        e.read(head, |_| true)?;
    } else {
        for t in head {
            e.step(*t, Want::Nothing)?;
        }
    }
    e.step(*last, Want::Logits)?;
    Ok(e.logits(0).to_vec())
}

/// KL divergence of two next-token distributions.
fn kl(a: &[f32], b: &[f32]) -> f64 {
    let lse = |v: &[f32]| {
        let m = v.iter().cloned().fold(f32::MIN, f32::max) as f64;
        m + v.iter().map(|x| (*x as f64 - m).exp()).sum::<f64>().ln()
    };
    let (za, zb) = (lse(a), lse(b));
    a.iter().zip(b).map(|(x, y)| ((*x as f64 - za).exp()) * ((*x as f64 - za) - (*y as f64 - zb))).sum()
}

/// The prompt path against the one-token path, at lengths on both sides of where the attention turns sparse (2051).
pub fn paths(e: &mut Engine, text: &[i32], lengths: &[usize]) -> Result<()> {
    for n in lengths.iter().copied() {
        let p: Vec<i32> = text.iter().cycle().take(n).copied().collect();
        let (a, b) = (logits(e, &p, false)?, logits(e, &p, true)?);
        let top = |v: &[f32]| (0..v.len()).max_by(|i, j| v[*i].total_cmp(&v[*j])).unwrap();
        let d = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        println!("{n:>6} tokens: KL {:.2e}, largest logit difference {d:.3}, same best token: {}", kl(&a, &b), top(&a) == top(&b));
        if kl(&a, &b) > 1e-3 {
            explain(e, &p)?;
        }
    }
    // a conversation continued from a snapshot equals, to the last bit, one read in the same steps without it. One read in
    // other steps may part from both where rounding decides a tie between experts: that is printed, not judged
    let p: Vec<i32> = text.iter().cycle().take(700).copied().collect();
    let full = logits(e, &p, true)?;
    e.reset()?;
    e.read(&p[..600], |_| true)?;
    e.save(false)?;
    e.read(&[11, 12, 13, 14, 15, 16, 17, 18, 19, 20], |_| true)?;
    let at = e.resume(&p)?;
    ensure!(at == 600, "resumed at {at}, expected 600");
    e.read(&p[600..699], |_| true)?;
    e.step(p[699], Want::Logits)?;
    let resumed = e.logits(0).to_vec();
    e.reset()?;
    e.read(&p[..600], |_| true)?;
    e.read(&p[600..699], |_| true)?;
    e.step(p[699], Want::Logits)?;
    let same = resumed == e.logits(0);
    println!("resumed from a snapshot: {} the same steps without it; KL {:.2e} to one read in full", if same { "identical to" } else { "DIFFERS from" }, kl(&full, &resumed));
    ensure!(same, "a resumed conversation differs from one read in the same steps");
    Ok(())
}

/// How far apart two vectors are, as a share of the first one's length.
fn rel(a: &[f32], b: &[f32]) -> f64 {
    let d: f64 = a.iter().zip(b).map(|(x, y)| ((x - y) as f64).powi(2)).sum();
    (d / a.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().max(1e-30)).sqrt()
}

/// The experts with the best router logits, and by how much the last of them leads the next.
fn choice(router: &[f32]) -> (Vec<usize>, f32) {
    let mut v: Vec<usize> = (0..router.len()).collect();
    v.sort_by(|i, j| router[*j].total_cmp(&router[*i]));
    let k = geo().topk;
    let lead = router[v[k - 1]] - router[v[k]];
    v.truncate(k);
    v.sort();
    (v, lead)
}

/// Why two reads of the same tokens part ways. Where both paths pick the same experts their outputs must agree as well
/// as their inputs do; where they pick different ones, the router logits of the last one picked and the next must be as good as tied.
fn explain(e: &mut Engine, p: &[i32]) -> Result<()> {
    let mut runs = vec![];
    for chunked in [false, true] {
        e.tap(true);
        logits(e, p, chunked)?;
        let mut t = e.tap(false);
        t.sort_by_key(|t| (t.layer, t.token));
        runs.push(t);
    }
    let (mut flips, mut same, mut worst_gain, mut first) = (0, 0, 0f64, vec![]);
    ensure!(runs[0].len() == runs[1].len());
    for (a, b) in runs[0].iter().zip(&runs[1]) {
        let sorted = |t: &[i32]| {
            let mut v = t.to_vec();
            v.sort();
            v
        };
        let input = rel(&a.input, &b.input);
        if sorted(&a.sel) == sorted(&b.sel) {
            same += 1;
            worst_gain = worst_gain.max(rel(&a.output, &b.output) / input.max(1e-6));
        } else {
            flips += 1;
            if first.len() < 4 {
                first.push(format!(
                    "    layer {} token {}: experts differ, router logits of the last pick and the next {:.1e} / {:.1e} apart, inputs {input:.1e} apart",
                    a.layer, a.token, choice(&a.router).1, choice(&b.router).1
                ));
            }
        }
    }
    println!("    same experts {same} times (outputs at most {worst_gain:.1} x as far apart as inputs), different {flips} times; the first:");
    first.iter().for_each(|f| println!("{f}"));
    Ok(())
}

/// What the card gets out of the matrix kernels: big matrices, launches back to back.
pub fn speed(gpu: &Gpu) -> Result<()> {
    let time = |n: usize, mut f: Box<dyn FnMut() -> Result<()> + '_>| -> Result<f64> {
        let mut run = |n: usize| -> Result<f64> {
            gpu.sync()?;
            let t0 = Instant::now();
            for _ in 0..n {
                f()?;
            }
            gpu.sync()?;
            Ok(t0.elapsed().as_secs_f64() / n as f64)
        };
        run(n)?;
        run(n)
    };
    println!("an empty launch: {:.1} us", 1e6 * time(2000, Box::new(|| launch!(gpu, "nothing", (1, 1), 64;)))?);
    for (ty, groups, tbs) in [(Ty::Q8_0, 193, 32), (Ty::Q8_0, 32, 32), (Ty::Q4K, 193, 32), (Ty::Q6K, 193, 32), (Ty::Q8_0, 193, 1)] {
        let bytes = groups * 64 * 8 * pack::super_words(ty).unwrap() * 4;
        let w = gpu.zeros(bytes)?;
        for (tb, waves) in [(1, 8), (4, 2), (4, 8), (8, 8), (16, 4)] {
            let blocks = if tb < 16 { 1 } else { tbs };
            let (x, y) = (gpu.zeros(blocks * tb * 2048 * 4)?, gpu.zeros(blocks * tb * groups * 64 * 4)?);
            let name = format!("mm_{}_{tb}_{waves}", ty as i32);
            let s = time(200, Box::new(|| launch!(gpu, &name, (groups, blocks), 64 * waves; &w, &x, &y, 2048usize, 1usize, groups)))?;
            println!(
                "{:<5} {:>5} x 2048, {:>3} tokens, {waves} waves: {:>7.1} us, {:>5.0} GB/s of weights, {:>5.2} T multiply-adds/s",
                format!("{ty:?}"), groups * 64, blocks * tb, s * 1e6, bytes as f64 / s / 1e9, (groups * 64 * 2048 * blocks * tb) as f64 / s / 1e12
            );
            if tb == 16 {
                let (h, c) = (gpu.zeros(blocks * 16 * 2048 * 2)?, gpu.zeros(blocks * 16 * 32 * 4)?);
                let t = time(200, Box::new(|| launch!(gpu, "to_half", (32, blocks), 64; &x, &h, &c, 2048usize)))?;
                for waves in [1, 2, 4] {
                    let name = format!("mh_{}_{waves}", ty as i32);
                    let s = time(200, Box::new(|| launch!(gpu, &name, (blocks, groups), 64 * waves; &w, &h, &c, &y, 2048usize, 1usize, groups)))?;
                    println!("      in 16 bits, {waves} waves: {:>7.1} us, {:>5.2} T multiply-adds/s, and {:.1} us to convert", s * 1e6, (groups * 64 * 2048 * blocks * tb) as f64 / s / 1e12, t * 1e6);
                }
            }
        }
    }
    Ok(())
}

/// The logits of `p` from `start` on, a token at a time. `tap`: records the expert steps of these tokens.
fn by_steps(e: &mut Engine, p: &[i32], start: usize, tap: bool) -> Result<Vec<Vec<f32>>> {
    e.reset()?;
    e.read(&p[..start], |_| true)?;
    if tap {
        e.sync()?;
        e.tap(true);
    }
    p[start..].iter().map(|t| e.step(*t, Want::Logits).map(|_| e.logits(0).to_vec())).collect()
}

/// The same in windows of drafts: some are the text's own next tokens, the rest wrong; the wrong ones are taken back.
fn by_windows(e: &mut Engine, p: &[i32], start: usize, tap: bool) -> Result<Vec<Vec<f32>>> {
    e.reset()?;
    e.read(&p[..start], |_| true)?;
    if tap {
        e.sync()?;
        e.tap(true);
    }
    let (n, mut round, mut out) = (p.len() - start, 0usize, vec![]);
    while out.len() < n {
        // lengths 1 to 8, every count of right drafts in each; now and then a plain step, a draft, a save
        let at = start + out.len();
        let len = (1 + round % 8).min(p.len() - at);
        let right = (round / 8 % 8 + 1).min(len);
        let mut w = p[at..][..len].to_vec();
        w[right..].iter_mut().for_each(|t| *t = (*t + 4321) % 90000);
        if round % 7 == 3 {
            e.draft(p[at], 3, 0.0, 0.0, &[])?;
        }
        let plain = round % 11 == 5;
        if plain {
            e.step(w[0], Want::Logits)?;
        } else {
            e.window(&w, Want::Logits)?;
        }
        let right = if plain { 1 } else { right };
        for i in 0..right {
            let l = e.logits(i);
            ensure!(l[e.best(i) as usize] == l.iter().copied().fold(f32::MIN, f32::max), "the GPU's best token is not its logits' best");
            out.push(l.to_vec());
        }
        if !plain {
            e.keep(right)?;
        }
        round += 1;
        if round % 13 == 9 && out.len() < n {
            // away and back: the state must survive a snapshot taken right after a window
            e.save(false)?;
            e.read(&[7, 8, 9, 10, 11], |_| true)?;
            let to = e.resume(p)?;
            ensure!(to == start + out.len(), "came back to {to}, expected {}", start + out.len());
        }
    }
    Ok(out)
}

/// Windows of drafts against the one-token path. Every row that counts must predict what the one-token path predicts there.
pub fn windows(e: &mut Engine, text: &[i32], start: usize, n: usize) -> Result<()> {
    let p: Vec<i32> = text.iter().cycle().take(start + n).copied().collect();
    let want = by_steps(e, &p, start, false)?;
    let top = |v: &[f32]| (0..v.len()).max_by(|i, j| v[*i].total_cmp(&v[*j])).unwrap();
    // KL, and by how much the first prefers its best token over the second's when they differ
    let summary = |name: &str, got: &[Vec<f32>]| {
        let d: Vec<(f64, f32)> = want.iter().zip(got).map(|(a, b)| (kl(a, b), a[top(a)] - a[top(b)])).collect();
        let mut k: Vec<f64> = d.iter().map(|x| x.0).collect();
        k.sort_by(f64::total_cmp);
        let q = |f: f64| k[((k.len() - 1) as f64 * f) as usize];
        let flips: Vec<f32> = d.iter().map(|x| x.1).filter(|g| *g > 0.0).collect();
        let gap = flips.iter().copied().fold(0.0, f32::max);
        println!("{name}, {n} tokens after {start}: KL median {:.1e}, 90 % {:.1e}, 99 % {:.1e}, largest {:.1e}; another best token {} times (at most {gap:.2} logits apart)", q(0.5), q(0.9), q(0.99), q(1.0), flips.len());
        (q(0.5), q(0.9))
    };
    // The yardstick: how far apart two correct runs are when only the rounding differs. The same single steps, after the
    // beginning has been read a token at a time instead of in chunks.
    e.reset()?;
    for t in &p[..start] {
        e.step(*t, Want::Nothing)?;
    }
    let yard = p[start..].iter().map(|t| e.step(*t, Want::Logits).map(|_| e.logits(0).to_vec())).collect::<Result<Vec<_>>>()?;
    summary("  yardstick", &yard);
    let got = by_windows(e, &p, start, false)?;
    let (half, most) = summary("  windows  ", &got);
    if half < 1e-4 && most < 1e-2 {
        return Ok(());
    }
    judge(e, &p, start, &want, &got).context("windows do not predict what single tokens do")
}

/// Whether rounding alone has parted windows from single steps. It may where two experts' router logits are as good as tied:
/// from there on the runs differ, in some texts a lot. Without such a tie nothing may part them. Runs both again and looks
/// at every expert step by itself.
fn judge(e: &mut Engine, p: &[i32], start: usize, want: &[Vec<f32>], got: &[Vec<f32>]) -> Result<()> {
    let mut taps = vec![];
    for (run, before) in [(by_steps as fn(&mut Engine, &[i32], usize, bool) -> _, want), (by_windows, got)] {
        let again: Result<Vec<Vec<f32>>> = run(e, p, start, true);
        // by token and layer; what was recorded last is what counts, after wrong drafts and the way back from a snapshot
        let t: BTreeMap<(usize, usize), MoeTap> = e.tap(false).into_iter().map(|t| ((t.token, t.layer), t)).collect();
        ensure!(again? == before, "the same run gave other logits");
        taps.push(t);
    }
    let (mut close, mut ties, mut first) = (0, 0, None);
    for (at, a) in &taps[0] {
        let b = taps[1].get(at).context("a step of the windows was not recorded")?;
        let (input, output) = (rel(&a.input, &b.input), rel(&a.output, &b.output));
        let ((x, u), (y, v)) = (choice(&a.router), choice(&b.router));
        let noise = a.router.iter().zip(&b.router).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        let place = format!("layer {} token {}, inputs {input:.1e} apart", at.1, at.0);
        // what comes before a tie must not part by more than rounding grows to within a token's layers
        ensure!(first.is_some() || input < 1e-2, "{place}, and no tie before");
        if input < 1e-4 {
            close += 1;
            ensure!(x != y || output < 1e-3, "{place}: the same experts, but outputs {output:.1e} apart");
            ensure!(x == y || u.min(v) <= 2.0 * noise, "{place}: other experts without a tie, the last pick leads by {u:.1e} / {v:.1e}, the router logits differ by {noise:.1e}");
        }
        if x != y && input < 1e-2 && u.min(v) <= 2.0 * noise {
            ties += 1;
            first.get_or_insert((at.0, at.1, u, v, noise));
        }
    }
    let part = want.iter().zip(got).position(|(a, b)| kl(a, b) > 1e-3).map(|i| start + i).context("they never part at one token")?;
    let (token, layer, u, v, noise) = first.context("no tie")?;
    ensure!(token <= part, "they part at token {part}, before the first tie at {token}");
    println!("    rounding: {ties} ties between experts, the first at token {token} in layer {layer} (the last pick leads by {u:.1e} / {v:.1e}, the router logits differ by {noise:.1e}); they part at token {part}. All {close} steps with inputs as good as equal agree");
    Ok(())
}

/// The DFlash drafter's block in plain f64 arithmetic from its GGUF, against what the cards computed: the sum over the taps,
/// the context's keys and values, the block's rows and its candidates. After `start` tokens of `text` and a window.
pub fn dflash(e: &mut Engine, g: &Gguf, text: &[i32], start: usize) -> Result<()> {
    use crate::dflash::{BLOCK, LAYERS, RING, SEEN};
    const W: usize = 3; // tokens of the window
    let z = crate::dflash::shape();
    let (share, per) = (geo().n / 16, z.heads / z.kv);
    let w = |name: String| -> Result<Vec<f32>> { Ok(pack::floats(&g.tensor(&name)?)) };
    // rows x [r][cols] through a matrix [rows][cols]
    let mul = |x: &[Vec<f64>], m: &[f32]| -> Vec<Vec<f64>> {
        x.iter().map(|x| m.par_chunks(x.len()).map(|r| r.iter().zip(x).map(|(a, b)| *a as f64 * b).sum()).collect()).collect()
    };
    let rms = |x: &[f64], n: &[f32]| -> Vec<f64> {
        let r = 1.0 / (x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64 + 1e-6).sqrt();
        x.iter().zip(n).map(|(v, n)| v * r * *n as f64).collect()
    };
    let rope = |x: &[f64], pos: usize| -> Vec<f64> {
        (0..128).map(|i| {
            let (s, c) = (pos as f64 * z.rope.powf(-((i & 63) as f64) / 64.0)).sin_cos();
            let (a, b) = (x[i & 63], x[(i & 63) + 64]);
            if i < 64 { a * c - b * s } else { a * s + b * c }
        }).collect()
    };
    let conv = |y: &[Vec<f64>], d: &[Vec<f64>], base: &[f32], side: usize| -> Vec<Vec<f64>> {
        let wt = |t: usize, tap: usize, c: usize| d[t][(side * 2 + tap) * share + c / 16] + base[(side * 2 + tap) * geo().n + c] as f64;
        (0..y.len()).map(|t| (0..geo().n).map(|c| wt(t, 0, c) * y[t][c] + if t > 0 { wt(t, 1, c) * y[t - 1][c] } else { 0.0 }).collect()).collect()
    };
    // the largest difference, as a share of the largest value
    let off = |a: &[Vec<f64>], b: &[Vec<f64>]| {
        let (mut d, mut m) = (0f64, 0f64);
        a.iter().flatten().zip(b.iter().flatten()).for_each(|(a, b)| (d, m) = (d.max((a - b).abs()), m.max(b.abs())));
        d / m
    };
    e.reset()?;
    e.read(&text[..start], |_| true)?;
    e.window(&text[start..start + W], Want::Best)?;
    e.keep(W - 1)?; // the last one is taken back: the block writes over it
    let (p, next) = (start + W - 1, text[start + W - 1]);
    ensure!(e.len() == p, "the engine holds {} tokens, not {p}", e.len());
    // the taps, per card, and their sum
    let taps = e.taps(W)?;
    let fc = w("fc.weight".into())?;
    let cols = |v: &[f32], n: usize, t: usize| (0..n).map(|c| v[c * 4 + t] as f64).collect::<Vec<_>>();
    let tapped: Vec<Vec<f64>> = (0..W - 1).map(|t| taps.iter().flat_map(|(n, x, _)| cols(x, n * geo().n, t)).collect()).collect();
    ensure!(tapped[0].len() == 5 * geo().n, "{} tapped values", tapped[0].len());
    let sum = mul(&tapped, &fc);
    let got: Vec<Vec<f64>> = (0..W - 1).map(|t| cols(&taps.last().unwrap().2, geo().n, t)).collect();
    let mut worst = vec![("the sum over the taps", off(&got, &sum))];
    ensure!(e.block(next)?, "the drafter did not run");
    // the rings
    let d = e.dflash().unwrap();
    let gpu = e.last_gpu();
    gpu.bind()?;
    let (mut kr, mut vr) = (vec![0u16; LAYERS * RING * z.kv * 128], vec![0u16; LAYERS * RING * z.kv * 128]);
    let mut hid = vec![0f32; geo().n * BLOCK];
    let groups = d.logits.bytes / 4 / BLOCK;
    let mut logits = vec![0f32; groups * BLOCK];
    gpu.get(&mut kr, d.rings.k.ptr)?;
    gpu.get(&mut vr, d.rings.v.ptr)?;
    gpu.get(&mut hid, d.hid.ptr)?;
    gpu.get(&mut logits, d.logits.ptr)?;
    gpu.sync()?;
    let ring = |r: &[u16], l: usize, pos: usize, h: usize| -> Vec<f64> {
        r[((l * RING + pos % RING) * z.kv + h) * 128..][..128].iter().map(|v| half::f16::from_bits(*v).to_f64()).collect()
    };
    let norm = w("enc.output_norm.weight".into())?;
    let xin: Vec<Vec<f64>> = sum.iter().map(|x| rms(x, &norm)).collect();
    let (mut dk, mut dv) = (0f64, 0f64);
    let mut x: Vec<Vec<f64>> = (0..BLOCK).map(|t| e.embedding(if t == 0 { next } else { d.w.mask }).iter().map(|v| *v as f64).collect()).collect();
    let silu = |v: f64| v / (1.0 + (-v).exp());
    for l in 0..LAYERS {
        let b = |s: &str| w(format!("blk.{l}.{s}"));
        let (kn, qn) = (b("attn_k_norm.weight")?, b("attn_q_norm.weight")?);
        let (k, v) = (b("attn_k.weight")?, b("attn_v.weight")?);
        let heads = |y: &[f64], pos: usize| (0..z.kv).map(|h| rope(&rms(&y[h * 128..][..128], &kn), pos)).collect::<Vec<_>>();
        for (t, (yk, yv)) in mul(&xin, &k).iter().zip(&mul(&xin, &v)).enumerate() {
            for (h, want) in heads(yk, start + t).iter().enumerate() {
                dk = dk.max(off(&[ring(&kr, l, start + t, h)], std::slice::from_ref(want)));
                dv = dv.max(off(&[ring(&vr, l, start + t, h)], &[yv[h * 128..][..128].to_vec()]));
            }
        }
        // the block
        let (base, n1) = (b("attn_conv_base")?, b("attn_norm.weight")?);
        let xn: Vec<_> = x.iter().map(|x| rms(x, &n1)).collect();
        let dy = mul(&xn, &b("attn_conv_proj.weight")?);
        let c = conv(&xn, &dy, &base, 0);
        let (q, bk, bv) = (mul(&c, &b("attn_q.weight")?), mul(&c, &k), mul(&c, &v));
        let bk: Vec<_> = bk.iter().enumerate().map(|(t, y)| heads(y, p + t)).collect();
        let ao: Vec<Vec<f64>> = (0..BLOCK).into_par_iter().map(|t| {
            let from = (p + t).saturating_sub(SEEN - 1);
            (0..z.heads).flat_map(|h| {
                let (q, g) = (rope(&rms(&q[t][h * 128..][..128], &qn), p + t), h / per);
                let keys = (from..p).map(|i| (ring(&kr, l, i, g), ring(&vr, l, i, g))).chain((0..if z.all { BLOCK } else { t + 1 }).map(|i| (bk[i][g].clone(), bv[i][g * 128..][..128].to_vec())));
                let kv: Vec<_> = keys.map(|(k, v)| (k.iter().zip(&q).map(|(a, b)| a * b).sum::<f64>() / 128f64.sqrt(), v)).collect();
                let top = kv.iter().fold(f64::MIN, |m, x| m.max(x.0));
                let all: f64 = kv.iter().map(|x| (x.0 - top).exp()).sum();
                let mut o = vec![0.0; 128];
                kv.iter().for_each(|(s, v)| o.iter_mut().zip(v).for_each(|(o, v)| *o += (s - top).exp() / all * v));
                o
            }).collect()
        }).collect();
        let add = |x: &mut Vec<Vec<f64>>, o: Vec<Vec<f64>>| x.iter_mut().flatten().zip(o.iter().flatten()).for_each(|(x, o)| *x += o);
        add(&mut x, conv(&mul(&ao, &b("attn_output.weight")?), &dy, &base, 1));
        let (base, n2) = (b("ffn_conv_base")?, b("ffn_norm.weight")?);
        let xn: Vec<_> = x.iter().map(|x| rms(x, &n2)).collect();
        let dy = mul(&xn, &b("ffn_conv_proj.weight")?);
        let c = conv(&xn, &dy, &base, 0);
        let (gt, up) = (mul(&c, &b("ffn_gate.weight")?), mul(&c, &b("ffn_up.weight")?));
        let h: Vec<Vec<f64>> = gt.iter().zip(&up).map(|(g, u)| g.iter().zip(u).map(|(g, u)| silu(*g) * u).collect()).collect();
        add(&mut x, conv(&mul(&h, &b("ffn_down.weight")?), &dy, &base, 1));
    }
    let on = w("output_norm.weight".into())?;
    let want: Vec<Vec<f64>> = x[1..].iter().map(|x| rms(x, &on)).collect();
    let got: Vec<Vec<f64>> = (1..BLOCK).map(|t| (0..geo().n).map(|c| hid[c * BLOCK + t] as f64).collect()).collect();
    worst.extend([("the window's keys", dk), ("its values", dv), ("the block's rows", off(&got, &want))]);
    // the candidates: the 16 largest logits of each row
    for t in 1..BLOCK {
        let mut i: Vec<usize> = (0..groups).collect();
        i.sort_by(|a, b| logits[b * BLOCK + t].total_cmp(&logits[a * BLOCK + t]));
        let v: Vec<f32> = i[..16].iter().map(|i| logits[i * BLOCK + t]).collect();
        let got = d.candidates(t);
        ensure!(got.iter().map(|c| c.0).eq(v) && got.iter().all(|c| logits[c.1 as usize * BLOCK + t] == c.0), "row {t}: not the 16 best candidates");
    }
    println!("drafter after {p} tokens, largest differences: {}; candidates right", worst.iter().map(|(n, v)| format!("{n} {v:.1e}")).collect::<Vec<_>>().join(", "));
    ensure!(worst.iter().all(|w| w.1 < 5e-3), "the drafter's kernels do not compute its graph");
    Ok(())
}

/// What the drafters propose at every position of greedy answers, none of it used: one JSON object a line, to choose rules from.
pub fn draft_log(e: &mut Engine, tok: &crate::tokenizer::Tokenizer, t: &crate::chat::Template, n: usize, extra: &[(String, String)]) -> Result<()> {
    let all = PROMPTS.iter().map(|(a, b)| (a.to_string(), b.to_string())).chain(extra.iter().cloned());
    for (name, text) in all {
        let ids = tok.encode(&t.render(tok, &[serde_json::json!({"role": "user", "content": text})], None, Some("off"))?);
        e.reset()?;
        e.read(&ids[..ids.len() - 1], |_| true)?;
        e.step(ids[ids.len() - 1], Want::Best)?;
        let mut rows = vec![];
        for _ in 0..n {
            let next = e.best(0);
            if tok.eos.contains(&next) {
                break;
            }
            let found = e.look_up(next, crate::engine::WINDOW - 1, &[]).to_vec();
            let g = e.draft(next, 3, 0.0, 0.0, &[])?;
            let b = if e.block(next)? { e.block_drafts(next, 7) } else { vec![] };
            rows.push(serde_json::json!({"t": next, "copy": found, "mtp": g.tokens.iter().zip(&g.shares).collect::<Vec<_>>(), "df": b}));
            e.step(next, Want::Best)?;
        }
        println!("{}", serde_json::json!({"name": name, "rows": rows}));
    }
    Ok(())
}

/// An ordinary text for checks and benchmarks (an early README of this project).
pub const DOC: &str = include_str!("bench_doc.txt");

/// What a run of 1 to 8 tokens costs, and what 1 to 3 drafts do.
fn costs(e: &mut Engine, text: &[i32]) -> Result<()> {
    let at = |i: usize| text[i % text.len()];
    e.reset()?;
    e.read(&text.iter().cycle().take(600).copied().collect::<Vec<_>>(), |_| true)?;
    let (mut i, mut line) = (600, String::new());
    for len in 1..=8 {
        let mut s = 0.0;
        for round in 0..120 {
            let w: Vec<i32> = (0..len).map(|k| at(i + k)).collect();
            let t0 = Instant::now();
            if len == 1 { e.step(w[0], Want::Best)? } else { e.window(&w, Want::Best)? }
            s += if round >= 20 { t0.elapsed().as_secs_f64() } else { 0.0 };
            if len > 1 {
                e.keep(len)?;
            }
            i += len;
        }
        line += &format!(" {:.2}", s * 10.0);
        crate::hip::report(e.first_gpu(), &format!("a run of {len}"), 120);
    }
    line += " ms for 1 to 8 tokens;";
    for n in 1..=3 {
        let mut s = 0.0;
        for _ in 0..50 {
            e.step(at(i), Want::Best)?;
            i += 1;
            let t0 = Instant::now();
            e.draft(at(i), n, 0.0, 0.0, &[])?;
            s += t0.elapsed().as_secs_f64();
        }
        line += &format!(" {:.2}", s * 20.0);
    }
    line += " ms for 1 to 3 drafts";
    crate::hip::report(e.first_gpu(), "drafts", 300);
    if e.dflash().is_some() {
        let mut s = 0.0;
        for _ in 0..50 {
            e.step(at(i), Want::Best)?;
            i += 1;
            let t0 = Instant::now();
            e.block(at(i))?;
            e.block_drafts(at(i), 7);
            s += t0.elapsed().as_secs_f64();
        }
        line += &format!("; {:.2} ms for a DFlash block", s * 20.0);
        crate::hip::report(e.last_gpu(), "a DFlash block", 50);
    }
    println!("{line}");
    Ok(())
}

const PROMPTS: [(&str, &str); 10] = [
    ("prose", "Write a short story about a lighthouse keeper who finds a message in a bottle."),
    ("explain", "Explain how a refrigerator works to a curious teenager."),
    ("code", "Write a Python class for an LRU cache with get and put, and unit tests for it."),
    ("math", "A train leaves at 9:15 and covers 240 km at 80 km/h, waits 25 minutes, then covers 150 km at 100 km/h. When does it arrive? Show each step."),
    ("json", "Give a JSON array of the eight planets with fields name, diameter_km, moons and has_rings."),
    ("chinese", "用中文介绍一下长城的历史。"),
    // answers that repeat parts of the question
    ("edit", concat!("Rename the struct Sampler to TokenPicker in this file and give back the whole file:\n\n", include_str!("sample.rs"))),
    ("extend", concat!("Add a method `mean` with a doc comment that returns the average of the weights, and print the whole class again.\n\nclass Histogram:\n    \"\"\"Counts of values in equal bins.\"\"\"\n\n    def __init__(self, low, high, bins):\n        self.low = low\n        self.high = high\n        self.weights = [0.0] * bins\n\n    def add(self, value, weight=1.0):\n        \"\"\"Adds a value; values outside the range are ignored.\"\"\"\n        if not self.low <= value < self.high:\n            return False\n        index = int((value - self.low) / (self.high - self.low) * len(self.weights))\n        self.weights[index] += weight\n        return True\n\n    def total(self):\n        \"\"\"Returns the sum of the weights.\"\"\"\n        return sum(self.weights)\n")),
    ("summary", concat!("Summarize this document in about 150 words:\n\n", include_str!("bench_doc.txt"))),
    ("quote", concat!("List the limits this document states, quoting each one exactly:\n\n", include_str!("bench_doc.txt"))),
];

/// Two of the prompts that repeat parts of the question again, with their files as `cat -n` and a Read tool show them.
fn numbered() -> Vec<(&'static str, String)> {
    let number = |text: &str, sep: &str| text.lines().enumerate().map(|(i, l)| format!("{:>6}{sep}{l}\n", i + 1)).collect::<String>();
    let (rename, file) = PROMPTS[6].1.split_once("\n\n").unwrap();
    let (add, class) = PROMPTS[7].1.split_once("\n\n").unwrap();
    vec![
        ("edit -n", format!("{} (without the line numbers):\n\n{}", rename.trim_end_matches(':'), number(file, "\t"))),
        ("extend →", format!("{add} Give it back without the line numbers.\n\n{}", number(class, "→"))),
    ]
}

/// Writing speed on real prompts, without drafts and with each rule (`Engine::draft_min`, `draft_gain`, `lookup`).
pub fn drafts(e: &mut Engine, tok: &crate::tokenizer::Tokenizer, t: &crate::chat::Template, p: &crate::sample::Params, n: usize, rules: &[(f32, f32, usize, f32)]) -> Result<()> {
    let max = e.drafts;
    ensure!(max > 0, "drafts are off");
    costs(e, &tok.encode(DOC))?;
    let mut base = vec![];
    println!("temperature {}; tokens a second (tokens a run; drafts stood / tried by place)", p.temperature);
    for rule in std::iter::once(None).chain(rules.iter().copied().map(Some)) {
        let (min, gain, lookup, from) = rule.unwrap_or_default();
        (e.draft_min, e.draft_gain, e.lookup, e.block_from) = (min, gain, lookup, from);
        e.drafts = if rule.is_some() { max } else { 0 };
        println!("{}", rule.map_or("no drafts".into(), |r| format!("least chance {}, gain {}, lookup {}{}", r.0, r.1, r.2, if e.dflash().is_some() { format!(", DFlash from {}", r.3) } else { String::new() })));
        let (mut tokens, mut secs) = ([0; 3], [0.0; 3]);
        let prompts = PROMPTS.iter().map(|(n, t)| (*n, t.to_string())).chain(numbered());
        for (i, (name, text)) in prompts.enumerate() {
            let ids = tok.encode(&t.render(tok, &[serde_json::json!({"role": "user", "content": text})], None, Some("off"))?);
            e.reset()?;
            let mut p = p.clone();
            p.seed = Some(1);
            let s = crate::server::generate(e, tok, &ids, n, p, &[], |_| true)?;
            let w = s.generated - 1;
            let k = if i >= PROMPTS.len() { 2 } else { (i >= 6) as usize };
            tokens[k] += w;
            secs[k] += s.write_s;
            let mut note = String::new();
            if rule.is_none() {
                base.push(s.tokens);
            } else {
                let same = s.tokens.iter().zip(&base[i]).take_while(|(a, b)| a == b).count();
                let show = |k: usize, name: &str| {
                    let n = s.tried[k].iter().rposition(|x| *x > 0).map_or(0, |i| i + 1);
                    if n == 0 { String::new() } else { format!("; {name} {:?} / {:?}", &s.stood[k][..n], &s.tried[k][..n]) }
                };
                note = format!("({:.2}{}{}{})", w as f64 / s.runs as f64, show(0, "layer"), show(1, "copied"), show(2, "DFlash"));
                if same < s.tokens.len().max(base[i].len()) {
                    note += &format!(" same text for {same} of {} tokens", base[i].len());
                }
            }
            println!("    {name:<8} {:>6.1} {note}", w as f64 / s.write_s);
        }
        println!("    all new  {:>6.1}\n    all rest {:>6.1}\n    numbered {:>6.1}", tokens[0] as f64 / secs[0], tokens[1] as f64 / secs[1], tokens[2] as f64 / secs[2]);
        crate::hip::report(e.first_gpu(), "writing, a token", tokens[0] + tokens[1] + tokens[2]);
    }
    Ok(())
}

/// How well the model predicts a text after reading what comes before it: reads `before` tokens as a prompt and
/// takes -ln p of each of the next `n`, again and again through the text. One line a stretch, then the mean.
pub fn score(e: &mut Engine, text: &[i32], before: usize, n: usize) -> Result<()> {
    let mut all = vec![];
    for part in text.chunks_exact(before + n + 1) {
        e.reset()?;
        e.read(&part[..before], |_| true)?;
        let mut v = vec![];
        for w in part[before..].windows(2) {
            e.step(w[0], Want::Logits)?;
            let l = e.logits(0);
            let top = l.iter().cloned().fold(f32::MIN, f32::max) as f64;
            v.push(top + l.iter().map(|x| (*x as f64 - top).exp()).sum::<f64>().ln() - l[w[1] as usize] as f64);
        }
        println!("{:.5}", v.iter().sum::<f64>() / n as f64);
        all.extend(v);
    }
    println!("mean of {} tokens: {:.5}", all.len(), all.iter().sum::<f64>() / all.len().max(1) as f64);
    Ok(())
}
