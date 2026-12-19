//! Weight formats: dequantization on the host, and the repacking of GGUF rows into the lane-interleaved layout the
//! kernels read (kernels/common.h). Repacking keeps every quantized value and scale exactly.
//!
//! Rows go in groups of 64. A group holds, for each 256 columns, `super_words` 32-bit words per row, word k of all 64
//! rows side by side.
use crate::gguf::{Tensor, Ty};
use half::{bf16, f16};
use rayon::prelude::*;
use std::sync::LazyLock;

pub const IQ4NL: [f32; 16] = [-127., -104., -83., -65., -49., -35., -22., -10., 1., 13., 25., 38., 53., 69., 89., 113.];

/// The magnitudes IQ3_XXS (256 places of 4) and IQ2_S (1024 of 8) choose from, read from the kernels' own tables.
static GRIDS: LazyLock<(Vec<[u8; 4]>, Vec<[u8; 8]>)> = LazyLock::new(|| {
    let w: Vec<u32> = include_str!("../kernels/grids.h").split("0x").skip(1).map(|s| u32::from_str_radix(&s[..8], 16).unwrap()).collect();
    let two = |i: usize| (w[256 + i / 2] >> (16 * (i % 2))) & 0xffff;
    (w[..256].iter().map(|x| x.to_le_bytes()).collect(), (0..1024).map(|i| std::array::from_fn(|j| [8, 25, 43, 0][(two(i) >> (2 * j)) as usize & 3])).collect())
});

/// Whether every 64 columns stand alone in the packed form; else 256 share a first word.
pub fn cells(ty: Ty) -> bool {
    matches!(ty, Ty::F32 | Ty::BF16 | Ty::Q8_0 | Ty::Q5_0 | Ty::Q5_1 | Ty::IQ4NL | Ty::Q2_0)
}
/// Whether kernels read rows of `cols` values of this type.
pub fn packs(ty: Ty, cols: usize) -> bool {
    super_words(ty).is_some() && (cols % 256 == 0 || cells(ty) && cols % 64 == 0)
}
/// Words 64 rows take.
pub fn group_words(ty: Ty, cols: usize) -> usize {
    cols * super_words(ty).unwrap() / 256 * 64
}

/// 32-bit words one row needs for 256 columns.
pub fn super_words(ty: Ty) -> Option<usize> {
    Some(match ty {
        Ty::Q8_0 => 68,
        Ty::Q4K => 37,
        Ty::Q5K => 45,
        Ty::Q6K => 53,
        Ty::BF16 => 128,
        Ty::F32 => 256,
        Ty::Q5_0 => 44,
        Ty::Q5_1 => 48,
        Ty::IQ4NL => 36,
        Ty::Q2_0 => 20,
        Ty::IQ4XS => 37,
        Ty::IQ3XXS => 25,
        Ty::IQ2S => 21,
        Ty::F16 => return None,
    })
}

fn u16_at(b: &[u8], o: usize) -> u32 {
    u16::from_le_bytes([b[o], b[o + 1]]) as u32
}
fn u32_at(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}
fn half_at(b: &[u8], o: usize) -> f32 {
    f16::from_bits(u16_at(b, o) as u16).to_f32()
}

/// A Q4_K / Q5_K block's 6-bit scales and minimums for its 8 runs of 32 values; `s`: the 12 packed bytes.
fn scale_min(s: &[u8]) -> ([u8; 8], [u8; 8]) {
    let (mut sc, mut mn) = ([0; 8], [0; 8]);
    for j in 0..4 {
        sc[j] = s[j] & 63;
        mn[j] = s[j + 4] & 63;
        sc[j + 4] = (s[j + 8] & 15) | ((s[j] >> 6) << 4);
        mn[j + 4] = (s[j + 8] >> 4) | ((s[j + 4] >> 6) << 4);
    }
    (sc, mn)
}

/// The 256 quantized values of a K-quant block.
fn k_values(ty: Ty, b: &[u8]) -> [u8; 256] {
    let mut v = [0u8; 256];
    match ty {
        Ty::Q4K | Ty::Q5K => {
            let qs = if ty == Ty::Q4K { &b[16..144] } else { &b[48..176] };
            for j in 0..4 {
                for l in 0..32 {
                    let q = qs[32 * j + l];
                    let h = if ty == Ty::Q5K { b[16 + l] >> (2 * j) } else { 0 };
                    v[64 * j + l] = (q & 15) | ((h & 1) << 4);
                    v[64 * j + 32 + l] = (q >> 4) | ((h & 2) << 3);
                }
            }
        }
        Ty::Q6K => {
            for n in 0..2 {
                for l in 0..32 {
                    let (a, c, h) = (b[64 * n + l], b[64 * n + 32 + l], b[128 + 32 * n + l]);
                    v[128 * n + l] = (a & 15) | ((h & 3) << 4);
                    v[128 * n + 32 + l] = (c & 15) | (((h >> 2) & 3) << 4);
                    v[128 * n + 64 + l] = (a >> 4) | (((h >> 4) & 3) << 4);
                    v[128 * n + 96 + l] = (c >> 4) | ((h >> 6) << 4);
                }
            }
        }
        _ => unreachable!(),
    }
    v
}

/// The 32 numbers of a Q5_0 or Q5_1 block; `q`: its high bits, then its nibbles.
fn fives(q: &[u8]) -> [u8; 32] {
    let h = u32_at(q, 0);
    std::array::from_fn(|i| ((q[4 + i % 16] >> (4 * (i / 16))) & 15) | (((h >> i) & 1) << 4) as u8)
}
/// The 6-bit scale of run `i` of an IQ4_XS block.
fn xs_scale(b: &[u8], i: usize) -> u8 {
    ((b[4 + i / 2] >> (4 * (i % 2))) & 15) | (((u16_at(b, 2) >> (2 * i)) & 3) << 4) as u8
}

/// One row to floats.
pub fn dequant_row(ty: Ty, row: &[u8], out: &mut [f32]) {
    match ty {
        Ty::F32 => out.iter_mut().enumerate().for_each(|(i, o)| *o = f32::from_bits(u32_at(row, 4 * i))),
        Ty::F16 => out.iter_mut().enumerate().for_each(|(i, o)| *o = half_at(row, 2 * i)),
        Ty::BF16 => out.iter_mut().enumerate().for_each(|(i, o)| *o = bf16::from_bits(u16_at(row, 2 * i) as u16).to_f32()),
        Ty::Q8_0 => {
            for (b, o) in row.chunks_exact(34).zip(out.chunks_exact_mut(32)) {
                let d = half_at(b, 0);
                o.iter_mut().zip(&b[2..]).for_each(|(o, q)| *o = *q as i8 as f32 * d);
            }
        }
        Ty::IQ4NL => {
            for (b, o) in row.chunks_exact(18).zip(out.chunks_exact_mut(32)) {
                let d = half_at(b, 0);
                for l in 0..16 {
                    o[l] = IQ4NL[(b[2 + l] & 15) as usize] * d;
                    o[l + 16] = IQ4NL[(b[2 + l] >> 4) as usize] * d;
                }
            }
        }
        Ty::Q5_0 | Ty::Q5_1 => {
            for (b, o) in row.chunks_exact(ty.block().1).zip(out.chunks_exact_mut(32)) {
                let d = half_at(b, 0);
                let (m, q) = if ty == Ty::Q5_0 { (-16.0 * d, &b[2..]) } else { (half_at(b, 2), &b[4..]) };
                o.iter_mut().zip(fives(q)).for_each(|(o, q)| *o = q as f32 * d + m);
            }
        }
        Ty::Q2_0 => {
            for (b, o) in row.chunks_exact(18).zip(out.chunks_exact_mut(64)) {
                let d = half_at(b, 0);
                o.iter_mut().enumerate().for_each(|(i, o)| *o = (((b[2 + i / 4] >> (2 * (i % 4))) & 3) as f32 - 1.0) * d);
            }
        }
        Ty::IQ4XS => {
            for (b, o) in row.chunks_exact(136).zip(out.chunks_exact_mut(256)) {
                for (i, o) in o.iter_mut().enumerate() {
                    let q = b[8 + i / 32 * 16 + i % 16] >> (4 * (i % 32 / 16));
                    *o = half_at(b, 0) * (xs_scale(b, i / 32) as f32 - 32.0) * IQ4NL[(q & 15) as usize];
                }
            }
        }
        Ty::IQ3XXS => {
            for (b, o) in row.chunks_exact(98).zip(out.chunks_exact_mut(256)) {
                for (i, o) in o.iter_mut().enumerate() {
                    let (run, w) = (i / 32, u32_at(b, 66 + i / 32 * 4));
                    let n = (w >> (i % 32 / 8 * 7)) & 127;
                    let n = n | (n.count_ones() & 1) << 7;
                    let v = half_at(b, 0) * (0.5 + (w >> 28) as f32) * 0.5 * GRIDS.0[b[2 + run * 8 + i % 32 / 4] as usize][i % 4] as f32;
                    *o = if (n >> (i % 8)) & 1 == 1 { -v } else { v };
                }
            }
        }
        Ty::IQ2S => {
            for (b, o) in row.chunks_exact(82).zip(out.chunks_exact_mut(256)) {
                for (i, o) in o.iter_mut().enumerate() {
                    let (k, run) = (i / 8, i / 32);
                    let at = b[2 + k] as usize | ((b[66 + run] >> (2 * (k % 4))) as usize & 3) << 8;
                    let v = half_at(b, 0) * (0.5 + ((b[74 + run] >> (4 * (i % 32 / 16))) & 15) as f32) * 0.25 * GRIDS.1[at][i % 8] as f32;
                    *o = if (b[34 + k] >> (i % 8)) & 1 == 1 { -v } else { v };
                }
            }
        }
        Ty::Q4K | Ty::Q5K => {
            for (b, o) in row.chunks_exact(ty.block().1).zip(out.chunks_exact_mut(256)) {
                let (d, dm, v) = (half_at(b, 0), half_at(b, 2), k_values(ty, b));
                let (sc, mn) = scale_min(&b[4..16]);
                for i in 0..256 {
                    o[i] = v[i] as f32 * (sc[i / 32] as f32 * d) - mn[i / 32] as f32 * dm;
                }
            }
        }
        Ty::Q6K => {
            for (b, o) in row.chunks_exact(210).zip(out.chunks_exact_mut(256)) {
                let (d, v) = (half_at(b, 208), k_values(ty, b));
                for i in 0..256 {
                    o[i] = (v[i] as f32 - 32.0) * (b[192 + i / 16] as i8 as f32 * d);
                }
            }
        }
    }
}

/// A whole tensor as floats.
pub fn floats(t: &Tensor) -> Vec<f32> {
    let mut v = vec![0.0; t.cols * t.rows];
    v.par_chunks_mut(t.cols).enumerate().for_each(|(r, o)| dequant_row(t.ty, t.row(r), o));
    v
}

/// 32 numbers below 16 in 4 words: the first of each 8 that share a word in its bytes' low halves.
fn nibbles(v: &[u8], o: &mut [u32]) {
    for k in 0..4 {
        o[k] = (0..4).fold(0, |a, i| a | ((v[8 * k + i] & 15) as u32) << (8 * i) | ((v[8 * k + 4 + i] & 15) as u32) << (8 * i + 4));
    }
}
/// Packs `n` times 64 columns of one row, 4 of them into `super_words` words; fewer than 4 only for types with `cells`.
fn pack_super(ty: Ty, b: &[u8], w: &mut [u32], n: usize) {
    match ty {
        Ty::F32 => (0..64 * n).for_each(|c| w[c] = u32_at(b, 4 * c)),
        Ty::BF16 => (0..32 * n).for_each(|c| w[c] = u32_at(b, 4 * c)),
        Ty::Q5_0 | Ty::Q5_1 | Ty::IQ4NL => {
            let (size, cw) = (ty.block().1, super_words(ty).unwrap() / 4);
            for (cell, b) in b.chunks_exact(2 * size).take(n).enumerate() {
                let o = &mut w[cw * cell..][..cw];
                o[8..].fill(0);
                for (g, b) in b.chunks_exact(size).enumerate() {
                    let v = if ty == Ty::IQ4NL { std::array::from_fn(|i| (b[2 + i % 16] >> (4 * (i / 16))) & 15) } else { fives(&b[size - 20..]) };
                    nibbles(&v, &mut o[4 * g..]);
                    o[8] |= u16_at(b, 0) << (16 * g);
                    if ty != Ty::IQ4NL {
                        o[9 + g] = (0..32).fold(0, |a, i| a | ((v[i] >> 4) as u32) << (8 * (i % 4) + i / 4));
                    }
                    if ty == Ty::Q5_1 {
                        o[11] |= u16_at(b, 2) << (16 * g);
                    }
                }
            }
        }
        Ty::Q2_0 => {
            for (cell, b) in b.chunks_exact(18).take(n).enumerate() {
                let v = |i: usize| ((b[2 + i / 4] >> (2 * (i % 4))) & 3) as u32;
                for k in 0..4 {
                    w[5 * cell + k] = (0..16).fold(0, |a, i| a | v(16 * k + i) << (8 * (i % 4) + 2 * (i / 4)));
                }
                w[5 * cell + 4] = u16_at(b, 0);
            }
        }
        Ty::IQ4XS => {
            w[0] = u16_at(b, 0);
            for g in 0..8 {
                let o = &mut w[1 + 9 * (g / 2)..];
                let v: [u8; 32] = std::array::from_fn(|i| (b[8 + 16 * g + i % 16] >> (4 * (i / 16))) & 15);
                nibbles(&v, &mut o[4 * (g % 2)..]);
                o[8] = if g % 2 == 0 { 0 } else { o[8] } | (xs_scale(b, g) as u32) << (8 * (g % 2));
            }
        }
        Ty::IQ3XXS => {
            w[0] = u16_at(b, 0);
            for g in 0..8 {
                let o = &mut w[1 + 6 * (g / 2)..];
                (o[2 * (g % 2)], o[2 * (g % 2) + 1], o[4 + g % 2]) = (u32_at(b, 2 + 8 * g), u32_at(b, 6 + 8 * g), u32_at(b, 66 + 4 * g));
            }
        }
        Ty::IQ2S => {
            w[0] = u16_at(b, 0);
            for c in 0..4 {
                let (high, s0, s1) = (u16_at(b, 66 + 2 * c), b[74 + 2 * c] as u32, b[75 + 2 * c] as u32);
                w[1 + 5 * c..][..5].copy_from_slice(&[u32_at(b, 2 + 8 * c), u32_at(b, 6 + 8 * c), u32_at(b, 34 + 8 * c), u32_at(b, 38 + 8 * c), high | s0 << 16 | s1 << 24]);
            }
        }
        Ty::Q8_0 => {
            for cell in 0..n {
                let (b0, b1) = (&b[68 * cell..], &b[68 * cell + 34..]);
                let o = &mut w[17 * cell..];
                for k in 0..8 {
                    o[k] = u32_at(b0, 2 + 4 * k) ^ 0x8080_8080;
                    o[8 + k] = u32_at(b1, 2 + 4 * k) ^ 0x8080_8080;
                }
                o[16] = u16_at(b0, 0) | u16_at(b1, 0) << 16;
            }
        }
        Ty::Q4K | Ty::Q5K | Ty::Q6K => {
            let v = k_values(ty, b);
            let cw = match ty {
                Ty::Q4K => 9,
                Ty::Q5K => 11,
                _ => 13,
            };
            w[0] = if ty == Ty::Q6K { u16_at(b, 208) } else { u32_at(b, 0) };
            let (sc, mn) = if ty == Ty::Q6K { ([0; 8], [0; 8]) } else { scale_min(&b[4..16]) };
            for cell in 0..4 {
                let (o, v) = (&mut w[1 + cw * cell..], &v[64 * cell..]);
                for k in 0..8 {
                    o[k] = (0..4).fold(0, |a, i| a | ((v[8 * k + i] & 15) as u32) << (8 * i) | ((v[8 * k + 4 + i] & 15) as u32) << (8 * i + 4));
                }
                if ty == Ty::Q5K {
                    for g in 0..2 {
                        o[8 + g] = (0..32).fold(0, |a, i| a | ((v[32 * g + i] >> 4) as u32) << (8 * (i % 4) + i / 4));
                    }
                }
                if ty == Ty::Q6K {
                    for r in 0..4 {
                        o[8 + r] = (0..16).fold(0, |a, i| a | ((v[16 * r + i] >> 4) as u32) << (8 * (i % 4) + 2 * (i / 4)));
                    }
                    o[12] = u32_at(b, 192 + 4 * cell);
                } else {
                    let (s, m) = (&sc[2 * cell..], &mn[2 * cell..]);
                    o[cw - 1] = u32::from_le_bytes([s[0], m[0], s[1], m[1]]);
                }
            }
        }
        Ty::F16 => unreachable!("{ty:?} has no packed form"),
    }
}

/// Rows of one type in the kernels' layout, padded with zero rows to whole groups.
pub struct Packed {
    pub ty: Ty,
    pub cols: usize,
    pub groups: usize,
    pub words: Vec<u32>,
}

pub fn pack(ty: Ty, cols: usize, rows: &[&[u8]]) -> Packed {
    let groups = rows.len().div_ceil(64);
    let mut words = vec![0u32; groups * group_words(ty, cols)];
    pack_into(ty, cols, rows, &mut words);
    Packed { ty, cols, groups, words }
}
/// `pack` into memory for whole groups of rows. Words of rows that are not there stay as they are.
pub fn pack_into(ty: Ty, cols: usize, rows: &[&[u8]], words: &mut [u32]) {
    assert!(packs(ty, cols), "{ty:?} rows of {cols} have no packed form");
    let (sw, gw, bytes) = (super_words(ty).unwrap(), group_words(ty, cols), ty.row_bytes(256));
    words.par_chunks_mut(gw).zip(rows.par_chunks(64)).for_each(|(out, rs)| {
        let mut w = [0u32; 256];
        for (lane, row) in rs.iter().enumerate() {
            for (sb, from) in (0..cols).step_by(256).enumerate() {
                let n = ((cols - from) / 64).min(4);
                pack_super(ty, &row[sb * bytes..], &mut w, n);
                let o = &mut out[sb * sw * 64..];
                for (k, v) in w[..sw * n / 4].iter().enumerate() {
                    o[k * 64 + lane] = *v;
                }
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    /// What ggml's own decoder makes of the same pseudo-random blocks: three values, and all 2048 weighted and summed.
    #[test]
    fn formats_decode_as_in_ggml() {
        let want: [(Ty, &[usize], [f64; 3], f64); 7] = [
            (Ty::Q5_0, &[0], [-16.0, 15.0, -30.0], -47654.5),
            (Ty::Q5_1, &[0, 2], [19.0, 3.0, -70.0], -1336173.5),
            (Ty::IQ4NL, &[0], [-83.0, 13.0, -172.5], 122786.5),
            (Ty::Q2_0, &[0], [0.0, 1.0, 2.5], -47635.5),
            (Ty::IQ4XS, &[0], [415.0, 415.0, 150.0], -5553164.0),
            (Ty::IQ3XXS, &[0], [3.0, -15.0, -891.25], 515010.75),
            (Ty::IQ2S, &[0], [-102.125, -102.125, -42.5], -339218.4375),
        ];
        for (ty, scales, some, sum) in want {
            let (mut seed, size) = (1u64, ty.block().1);
            let mut raw: Vec<u8> = (0..ty.row_bytes(2048)).map(|_| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (seed >> 56) as u8
            }).collect();
            for (k, b) in raw.chunks_exact_mut(size).enumerate() {
                for o in scales {
                    b[*o..o + 2].copy_from_slice(if k % 2 == 0 { &[0, 0x3c] } else { &[0, 0xc1] });
                }
            }
            let mut v = vec![0f32; 2048];
            dequant_row(ty, &raw, &mut v);
            assert_eq!([v[1], v[9], v[2047]].map(|x| x as f64), some, "{ty:?}");
            let s: f64 = v.iter().enumerate().map(|(i, x)| *x as f64 * (i * 37 % 101) as f64).sum();
            assert!((s - sum).abs() < 1e-5 * sum.abs().max(1e3), "{ty:?}: {s}, ggml {sum}");
        }
    }
}
