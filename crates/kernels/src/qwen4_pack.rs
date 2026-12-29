// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! `ASTRAL_Q4_HC_PACK`: the gated residual's BF16 matrices in 12 bits a value and the kernels of `cu/qwen4/hc_pack.cuh` that read them.
//!
//! A value `w` is kept as the f16 of `w 2^s` without its bit 14 and its three low mantissa bits: sign, 4 exponent bits, 7 mantissa
//! bits. `s` puts the matrix's largest exponent at the top of that range, so everything down to `2^-14` of it is exact; smaller values
//! become the nearest f16 subnormal, an error of at most `2^-23` of the largest value's power of two.

use crate::KernelRegistry;
use astral_core::{AstralError, Result};
use astral_gpu::{param, Context, Dev, DevMut, DeviceBuffer, Function, LaunchConfig, Stream};
use std::sync::Arc;

/// The one shape there are kernels for: columns of the down matrix, streams, lowrank.
pub const HC_K: u32 = 8192;
const K: usize = HC_K as usize;
const STREAMS: usize = 4;
const R: usize = 256;
/// Bytes of a packed row of the down and of the up matrix.
const DOWN_ROW: usize = K / 2 * 3;
const UP_ROW: usize = R / 2 * 3;

fn invalid(m: String) -> AstralError {
    AstralError::Invalid(m)
}

/// `s` for BF16 values: their largest exponent goes to f16's 0 (values under 2).
fn shift(v: &[u16]) -> Result<i32> {
    let top = v.iter().map(|x| (x >> 7) & 255).max().unwrap_or(0);
    // Under 2^-100 or not finite: no such matrix.
    if !(27..255).contains(&top) {
        return Err(invalid(format!("hc pack: largest exponent field {top}")));
    }
    Ok(127 - i32::from(top))
}

/// The 12 bits of a BF16 value: bit 11 the sign, then the exponent and the mantissa.
fn code(v: u16, up: f32) -> u16 {
    let x = f32::from_bits(u32::from(v & 0x7fff) << 16) * up;
    let low = if x >= 1.0 / 16384.0 { (x.to_bits() >> 16) as u16 - (112 << 7) } else { (x * 2_097_152.0).round_ties_even() as u16 };
    ((v >> 15) << 11) | low
}

/// The BF16 value of 12 bits.
fn value(c: u16, down: f32) -> u16 {
    let m = c & 0x7ff;
    let x = if m >= 128 { f32::from_bits(u32::from(m + (112 << 7)) << 16) } else { f32::from(m) / 2_097_152.0 };
    ((x * down).to_bits() >> 16) as u16 | ((c >> 11) << 15)
}

/// The values the packed form stands for.
pub fn hc_round(v: &[u16]) -> Result<Vec<u16>> {
    let s = shift(v)?;
    let (up, down) = (2f32.powi(s), 2f32.powi(-s));
    Ok(v.iter().map(|&x| value(code(x, up), down)).collect())
}

/// Where the byte and the nibble (byte, bit) of column `c` lie in a packed row.
fn down_at(c: usize) -> (usize, usize, u32) {
    let (ch, t4, v) = (c / 16, (c % 16) / 4, c % 4);
    let (w, j) = (ch % 32, ch / 32);
    let (q, sub, pair, half) = ((j / 4) * 32 + w, j % 4, v >> 1, v & 1);
    (q * 64 + t4 * 16 + sub * 4 + half * 2 + pair, K + q * 32 + t4 * 8 + (sub / 2) * 4 + half * 2 + ((sub % 2) * 2 + pair) / 2, 4 * (pair as u32))
}

fn up_at(c: usize) -> (usize, usize, u32) {
    let (h, s, q) = (c / 128, (c % 128) / 16, c % 16);
    let (pair, t4, half) = (q / 8, (q % 8) / 2, q & 1);
    (h * 192 + t4 * 32 + s * 4 + half * 2 + pair, h * 192 + 128 + t4 * 16 + (s / 2) * 4 + half * 2 + ((s % 2) * 2 + pair) / 2, 4 * (pair as u32))
}

fn pack(v: &[u16], k: usize, at: fn(usize) -> (usize, usize, u32)) -> Result<(Vec<u8>, f32)> {
    let s = shift(v)?;
    let up = 2f32.powi(s);
    let map: Vec<_> = (0..k).map(at).collect();
    let mut out = vec![0u8; v.len() / 2 * 3];
    for (row, dst) in v.chunks_exact(k).zip(out.chunks_exact_mut(k / 2 * 3)) {
        for (&x, &(byte, nib, bit)) in row.iter().zip(&map) {
            let c = code(x, up);
            dst[byte] = c as u8;
            dst[nib] |= ((c >> 8) as u8) << bit;
        }
    }
    Ok((out, 2f32.powi(-s)))
}

/// A gated residual's down (and inject) and up matrices, packed.
pub struct HcPacked {
    down: DeviceBuffer<u8>,
    up: DeviceBuffer<u8>,
    rows: u32,
    down_scale: f32,
    up_scale: f32,
}

impl HcPacked {
    /// `down`: rows of 8192 (256 and the 4 inject rows); `up`: 4 x 2048 rows of 256.
    pub fn new(ctx: &Arc<Context>, down: &[u16], up: &[u16]) -> Result<Self> {
        if down.is_empty() || !down.len().is_multiple_of(K) || down.len() / K != R + STREAMS || up.len() != K * R {
            return Err(invalid(format!("hc pack: down {} up {} values", down.len(), up.len())));
        }
        let ((d, down_scale), (u, up_scale)) = (pack(down, K, down_at)?, pack(up, R, up_at)?);
        Ok(Self { down: DeviceBuffer::from_slice(ctx, &d)?, up: DeviceBuffer::from_slice(ctx, &u)?, rows: (down.len() / K) as u32, down_scale, up_scale })
    }

    pub fn bytes(&self) -> usize {
        self.down.bytes() + self.up.bytes()
    }

    /// The two planes, for the reading ahead.
    pub fn planes(&self) -> [&DeviceBuffer<u8>; 2] {
        [&self.down, &self.up]
    }
}

pub struct HcPackOps {
    down: Function,
    up: Function,
    unpack_down: Function,
    unpack_up: Function,
}

impl HcPackOps {
    pub fn new(reg: &KernelRegistry) -> Result<Self> {
        let f = |n: &str| reg.function("qwen4", n);
        Ok(Self { down: f("astral_q4_hc_down_p")?, up: f("astral_q4_hc_up_p")?, unpack_down: f("astral_q4_hc_unpack_down")?, unpack_up: f("astral_q4_hc_unpack_up")? })
    }

    /// The dz projection and the mix of `rows` tokens: what `Gemv::launch_bf16_mma` and `astral_q4_hc_mix_s4r256_tc` make of the same values,
    /// bit for bit, at any number of rows. `n`: `[rows][8192]`, `dz`: `[rows][260]`, `input`: `[rows][2048]`, `inj`: `[rows][4]`.
    #[allow(clippy::too_many_arguments)]
    pub fn mix(&self, st: &Stream, m: &HcPacked, n: &impl Dev<f32>, dz: &mut impl DevMut<f32>, input: &mut impl DevMut<f32>, inj: &mut impl DevMut<f32>, rows: u32) -> Result<()> {
        let nt = rows as usize;
        if rows == 0 || n.dlen() < nt * K || n.dptr() % 16 != 0 || dz.dlen() < nt * m.rows as usize || input.dlen() < nt * K / STREAMS || inj.dlen() < nt * STREAMS {
            return Err(invalid(format!("hc pack mix: n {} dz {} input {} inj {} for {rows} rows", n.dlen(), dz.dlen(), input.dlen(), inj.dlen())));
        }
        let (mut pq, mut pn, mut pz, mut nr, mut xs, mut t, mut sc) = (m.down.device_ptr(), n.dptr(), dz.dptr(), m.rows, K as u32, rows, m.down_scale);
        let cfg = LaunchConfig { grid: (m.rows.div_ceil(16), rows.div_ceil(8), 1), block: (1024, 1, 1), shared_mem_bytes: 0 };
        // SAFETY: params match astral_q4_hc_down_p; the plane holds m.rows rows of 12288 bytes (HcPacked::new), x and y were checked above.
        unsafe { self.down.launch(cfg, st, &mut [param(&mut pq), param(&mut pn), param(&mut pz), param(&mut nr), param(&mut xs), param(&mut t), param(&mut sc)])? };
        let (mut pu, mut pi, mut pj, mut h, mut su) = (m.up.device_ptr(), input.dptr(), inj.dptr(), (K / STREAMS) as u32, m.up_scale);
        let cfg = LaunchConfig { grid: (h / 16, rows.div_ceil(8), 1), block: (256, 1, 1), shared_mem_bytes: 0 };
        let mut p = [param(&mut pn), param(&mut pz), param(&mut nr), param(&mut pu), param(&mut pi), param(&mut pj), param(&mut h), param(&mut t), param(&mut su)];
        // SAFETY: params match astral_q4_hc_up_p; the plane holds 4 h rows of 384 bytes, the other buffers were checked above.
        unsafe { self.up.launch(cfg, st, &mut p) }
    }

    /// The values back as BF16: `down` as the bytes of a BF16 matrix's rows.
    pub fn unpack(&self, st: &Stream, m: &HcPacked, down: &mut DeviceBuffer<u8>, up: &mut DeviceBuffer<u16>) -> Result<()> {
        if down.len() < m.rows as usize * K * 2 || up.len() < K * R {
            return Err(invalid(format!("hc unpack: down {} bytes, up {} values", down.len(), up.len())));
        }
        for (f, src, dst, rows, scale, per) in
            [(&self.unpack_down, &m.down, down.device_ptr(), m.rows, m.down_scale, 512), (&self.unpack_up, &m.up, up.device_ptr(), K as u32, m.up_scale, 8)]
        {
            let (mut ps, mut pd, mut r, mut sc) = (src.device_ptr(), dst, rows, scale);
            let cfg = LaunchConfig { grid: ((rows * per).div_ceil(256), 1, 1), block: (256, 1, 1), shared_mem_bytes: 0 };
            // SAFETY: params match astral_q4_hc_unpack_{down,up}; both buffers hold `rows` rows, checked above and by HcPacked::new.
            unsafe { f.launch(cfg, st, &mut [param(&mut ps), param(&mut pd), param(&mut r), param(&mut sc)])? };
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn values_in_range_are_exact_and_smaller_ones_near() {
        let bf = |x: f32| (x.to_bits() >> 16) as u16;
        let v: Vec<u16> = [6.5f32, -4.0, 0.0, 1.0, -0.000_625, 0.000_25, -0.000_1, 1e-9, -1e-9].iter().map(|&x| bf(x)).collect();
        let r = hc_round(&v).unwrap();
        assert_eq!(r[..6], v[..6]);
        for (a, b) in v.iter().zip(&r) {
            let f = |x: u16| f32::from_bits(u32::from(x) << 16);
            assert!((f(*a) - f(*b)).abs() <= 4.0 / 4_194_304.0, "{} {}", f(*a), f(*b));
        }
        assert_eq!(hc_round(&r).unwrap(), r);
        assert!(hc_round(&[0, 0]).is_err() && hc_round(&[bf(f32::INFINITY)]).is_err());
    }

    #[test]
    fn every_value_has_its_own_twelve_bits() {
        for (k, at) in [(K, down_at as fn(usize) -> (usize, usize, u32)), (R, up_at)] {
            let mut seen = vec![0u8; k / 2 * 3];
            for (byte, nib, bit) in (0..k).map(at) {
                assert_eq!(std::mem::replace(&mut seen[byte], 0xff), 0);
                assert_eq!(seen[nib] & (0xf << bit), 0);
                seen[nib] |= 0xf << bit;
            }
            assert!(seen.iter().all(|b| *b == 0xff));
        }
    }
}
