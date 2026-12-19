//! The host side of the engram (per-layer n-gram embedding): the table (10.7 GiB, or 26.8) stays in system RAM; 16 rows a token
//! are picked by a hash of the last three tokens and sent to the card as floats. Token embeddings live here too.
use crate::gguf::{Gguf, Ty};
use crate::model::{Config, geo};
use crate::pack::dequant_row;
use anyhow::{Context, Result, ensure};
use memmap2::{Mmap, MmapMut, MmapOptions};
use rayon::ThreadPool;
use rayon::prelude::*;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::time::Instant;

const TABLE: &str = "per_layer_token_embd.weight";

enum Mem {
    Ram(MmapMut),
    File(Mmap, usize),
}

pub struct Tables {
    table: Mem,
    table_ty: Ty,
    rows: u64,
    embd: Vec<u8>,
    embd_ty: Ty,
    mult: [u64; 3],
    vocab: [u64; 16],
    off: [u64; 16],
    eos: i32,
}

impl Tables {
    /// `in_ram`: copy the table into this process's own huge pages; otherwise map the file and let the page cache
    /// hold what is used.
    pub fn load(g: &Gguf, cfg: &Config, in_ram: bool) -> Result<Self> {
        let t = g.tensor(TABLE)?;
        ensure!(t.cols == geo().ple_row, "{TABLE} has rows of {}, expected {}", t.cols, geo().ple_row);
        let (path, off, len) = g.locate(TABLE)?;
        let f = File::open(path)?;
        let table = if in_ram {
            let t0 = Instant::now();
            let mut m = MmapOptions::new().len(len).map_anon().context("memory for the engram table")?;
            unsafe { libc::madvise(m.as_mut_ptr() as *mut _, len, libc::MADV_HUGEPAGE) };
            const PART: usize = 16 << 20;
            m.par_chunks_mut(PART).enumerate().try_for_each(|(i, c)| f.read_exact_at(c, (off + i * PART) as u64)).context("reading the engram table")?;
            eprintln!("engram table: {:.1} GiB in system RAM ({:.1} s)", len as f64 / (1u64 << 30) as f64, t0.elapsed().as_secs_f64());
            Mem::Ram(m)
        } else {
            let m = unsafe { Mmap::map(&f)? };
            m.advise(memmap2::Advice::Random)?;
            Mem::File(m, off)
        };
        let e = g.shaped("token_embd.weight", geo().n, cfg.vocab)?;
        let s = Tables {
            table,
            table_ty: t.ty,
            rows: t.rows as u64,
            embd: e.data.to_vec(),
            embd_ty: e.ty,
            mult: cfg.ple_mult[..].try_into()?,
            vocab: cfg.ple_vocab[..].try_into()?,
            off: cfg.ple_off[..].try_into()?,
            eos: cfg.ple_eos,
        };
        for h in 0..16 {
            ensure!(s.vocab[h] > 0 && s.off[h] + s.vocab[h] <= s.rows, "the engram's head {h} reaches past its table");
        }
        Ok(s)
    }
    fn table(&self) -> &[u8] {
        match &self.table {
            Mem::Ram(m) => m,
            Mem::File(m, o) => &m[*o..],
        }
    }
    /// The table rows for `tok` after `prev1`, `prev2` (None: before the start). An end-of-text token cuts the context:
    /// it and everything older read as that token. The token itself never cuts.
    pub fn rows(&self, tok: i32, prev1: Option<i32>, prev2: Option<i32>) -> [u64; 16] {
        let p1 = prev1.unwrap_or(self.eos);
        let p2 = if p1 == self.eos { self.eos } else { prev2.unwrap_or(self.eos) };
        let m = |t: i32, i: usize| (t as i64 as u64).wrapping_mul(self.mult[i]);
        let bi = m(tok, 0) ^ m(p1, 1);
        let tri = bi ^ m(p2, 2);
        std::array::from_fn(|h| (if h < 8 { bi } else { tri }) % self.vocab[h] + self.off[h])
    }
    /// One token's embedding, N floats.
    pub fn embed(&self, t: i32, out: &mut [f32]) {
        let n = self.embd_ty.row_bytes(geo().n);
        dequant_row(self.embd_ty, &self.embd[t as usize * n..][..n], out);
    }
    /// Embeddings of tokens[from..from + n] into `embd` and their engram rows into `ple`, N floats a token each.
    pub fn fill(&self, pool: &ThreadPool, tokens: &[i32], from: usize, n: usize, embd: &mut [f32], ple: &mut [f32]) {
        let tb = self.table_ty.row_bytes(geo().ple_row);
        let one = |(i, (e, p)): (usize, (&mut [f32], &mut [f32]))| {
            let at = from + i;
            let t = tokens[at];
            self.embed(t, e);
            let back = |k: usize| at.checked_sub(k).map(|j| tokens[j]);
            let rows = self.rows(t, back(1), back(2));
            for (r, o) in rows.iter().zip(p.chunks_exact_mut(geo().ple_row)) {
                dequant_row(self.table_ty, &self.table()[*r as usize * tb..][..tb], o);
            }
        };
        let (e, p) = (&mut embd[..n * geo().n], &mut ple[..n * geo().n]);
        if n < 4 || pool.current_num_threads() == 1 {
            e.chunks_exact_mut(geo().n).zip(p.chunks_exact_mut(geo().n)).enumerate().for_each(one);
        } else {
            pool.install(|| e.par_chunks_exact_mut(geo().n).zip(p.par_chunks_exact_mut(geo().n)).enumerate().for_each(one));
        }
    }
}
