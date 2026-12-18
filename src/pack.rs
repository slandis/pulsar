//! Weight formats: dequantization on the host, and the repacking of GGUF rows into the lane-interleaved layout the
//! kernels read (kernels/common.h). Repacking keeps every quantized value and scale exactly.
//!
//! Rows go in groups of 64. A group holds, for each 256 columns, `super_words` 32-bit words per row, word k of all 64
//! rows side by side.
use crate::gguf::{Tensor, Ty};
use half::{bf16, f16};
use rayon::prelude::*;

pub const IQ4NL: [f32; 16] = [-127., -104., -83., -65., -49., -35., -22., -10., 1., 13., 25., 38., 53., 69., 89., 113.];

/// 32-bit words one row needs for 256 columns.
pub fn super_words(ty: Ty) -> Option<usize> {
    Some(match ty {
        Ty::Q8_0 => 68,
        Ty::Q4K => 37,
        Ty::Q5K => 45,
        Ty::Q6K => 53,
        Ty::BF16 => 128,
        Ty::F32 => 256,
        Ty::F16 | Ty::IQ4NL => return None,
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

/// Packs 256 columns of one row into its `super_words` words.
fn pack_super(ty: Ty, b: &[u8], w: &mut [u32]) {
    match ty {
        Ty::F32 => (0..256).for_each(|c| w[c] = u32_at(b, 4 * c)),
        Ty::BF16 => (0..128).for_each(|c| w[c] = u32_at(b, 4 * c)),
        Ty::Q8_0 => {
            for cell in 0..4 {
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
        _ => unreachable!("{ty:?} has no packed form"),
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
    let sw = super_words(ty).unwrap_or_else(|| panic!("{ty:?} has no packed form"));
    assert_eq!(cols % 256, 0);
    let (sbs, sb_bytes) = (cols / 256, ty.row_bytes(256));
    let groups = rows.len().div_ceil(64);
    let gw = sbs * sw * 64;
    let mut words = vec![0u32; groups * gw];
    words.par_chunks_mut(gw).zip(rows.par_chunks(64)).for_each(|(out, rs)| {
        let mut w = [0u32; 256];
        for (lane, row) in rs.iter().enumerate() {
            for sb in 0..sbs {
                pack_super(ty, &row[sb * sb_bytes..], &mut w[..sw]);
                let o = &mut out[sb * sw * 64..];
                for (k, v) in w[..sw].iter().enumerate() {
                    o[k * 64 + lane] = *v;
                }
            }
        }
    });
    Packed { ty, cols, groups, words }
}
