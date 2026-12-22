//! Exact llama.cpp / GGML quantization & dequantization in pure Rust (Q4_K, Q5_K, Q6_K, Q8_0, Q4_0,
//! F16, BF16, F32), ported from ggml/src/ggml-quants.c so GGUF files produced by `llm-rs --convert`
//! are byte-compatible with upstream llama.cpp.
use crate::llm::gguf::GType;
use crate::sys::{bf16, f16};

const QK_K: usize = 256;
const GROUP_MAX_EPS: f32 = 1e-15;

#[inline]
fn nearest_int(v: f32) -> i32 {
    // ggml uses round-to-nearest-even for |fval| < 2^22; round_ties_even matches it.
    v.round_ties_even() as i32
}

#[inline]
fn get_scale_min_k4(j: usize, q: &[u8; 12]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

/// Exact port of ggml `make_qkx2_quants` (weighted least-squares affine quantization for Q4_K / Q5_K).
#[allow(clippy::too_many_arguments)]
fn make_qkx2_quants(
    n: usize,
    nmax: i32,
    x: &[f32],
    weights: &[f32],
    l_out: &mut [u8],
    the_min: &mut f32,
    l_aux: &mut [u8],
    rmin: f32,
    rdelta: f32,
    nstep: i32,
    use_mad: bool,
) -> f32 {
    let mut min = x[0];
    let mut max = x[0];
    let mut sum_w = weights[0];
    let mut sum_x = sum_w * x[0];
    for i in 1..n {
        if x[i] < min {
            min = x[i];
        }
        if x[i] > max {
            max = x[i];
        }
        let w = weights[i];
        sum_w += w;
        sum_x += w * x[i];
    }
    if min > 0.0 {
        min = 0.0;
    }
    if max == min {
        l_out[..n].fill(0);
        *the_min = -min;
        return 0.0;
    }
    let nmax_f = nmax as f32;
    let mut iscale = nmax_f / (max - min);
    let mut scale = 1.0 / iscale;
    let mut best_error = 0.0f32;
    for i in 0..n {
        let l = nearest_int(iscale * (x[i] - min)).clamp(0, nmax) as u8;
        l_out[i] = l;
        let diff = scale * (l as f32) + min - x[i];
        let diff = if use_mad { diff.abs() } else { diff * diff };
        best_error += weights[i] * diff;
    }
    if nstep < 1 {
        *the_min = -min;
        return scale;
    }
    for is in 0..=nstep {
        iscale = (rmin + rdelta * (is as f32) + nmax_f) / (max - min);
        let mut sum_l = 0.0f32;
        let mut sum_l2 = 0.0f32;
        let mut sum_xl = 0.0f32;
        for i in 0..n {
            let l = nearest_int(iscale * (x[i] - min)).clamp(0, nmax);
            l_aux[i] = l as u8;
            let w = weights[i];
            let lf = l as f32;
            sum_l += w * lf;
            sum_l2 += w * lf * lf;
            sum_xl += w * lf * x[i];
        }
        let d = sum_w * sum_l2 - sum_l * sum_l;
        if d > 0.0 {
            let mut this_scale = (sum_w * sum_xl - sum_x * sum_l) / d;
            let mut this_min = (sum_l2 * sum_x - sum_l * sum_xl) / d;
            if this_min > 0.0 {
                this_min = 0.0;
                this_scale = sum_xl / sum_l2;
            }
            let mut cur_error = 0.0f32;
            for i in 0..n {
                let diff = this_scale * (l_aux[i] as f32) + this_min - x[i];
                let diff = if use_mad { diff.abs() } else { diff * diff };
                cur_error += weights[i] * diff;
            }
            if cur_error < best_error {
                l_out[..n].copy_from_slice(&l_aux[..n]);
                best_error = cur_error;
                scale = this_scale;
                min = this_min;
            }
        }
    }
    *the_min = -min;
    scale
}

/// Exact port of ggml `make_qx_quants` (symmetric weighted least-squares for Q6_K).
fn make_qx_quants(n: usize, nmax: i32, x: &[f32], l_out: &mut [i8], rmse_type: i32) -> f32 {
    let mut max = 0.0f32;
    let mut amax = 0.0f32;
    for &xi in &x[..n] {
        let ax = xi.abs();
        if ax > amax {
            amax = ax;
            max = xi;
        }
    }
    if amax < GROUP_MAX_EPS {
        l_out[..n].fill(0);
        return 0.0;
    }
    let mut iscale = -(nmax as f32) / max;
    if rmse_type == 0 {
        for i in 0..n {
            let l = nearest_int(iscale * x[i]).clamp(-nmax, nmax - 1);
            l_out[i] = (nmax + l) as i8;
        }
        return 1.0 / iscale;
    }
    let return_early = rmse_type < 0;
    let rtype = rmse_type.abs();
    let weight_of = |xi: f32| -> f32 {
        match rtype {
            1 => xi * xi,
            2 => 1.0,
            3 => xi.abs(),
            _ => xi.abs().sqrt(),
        }
    };
    let mut sumlx = 0.0f32;
    let mut suml2 = 0.0f32;
    for i in 0..n {
        let l = nearest_int(iscale * x[i]).clamp(-nmax, nmax - 1);
        l_out[i] = (l + nmax) as i8;
        let w = weight_of(x[i]);
        let lf = l as f32;
        sumlx += w * x[i] * lf;
        suml2 += w * lf * lf;
    }
    let mut scale = if suml2 != 0.0 { sumlx / suml2 } else { 0.0 };
    if return_early {
        return if suml2 > 0.0 { 0.5 * (scale + 1.0 / iscale) } else { 1.0 / iscale };
    }
    let mut best = scale * sumlx;
    for is in -9..=9 {
        if is == 0 {
            continue;
        }
        iscale = -(nmax as f32 + 0.1 * (is as f32)) / max;
        sumlx = 0.0;
        suml2 = 0.0;
        for i in 0..n {
            let l = nearest_int(iscale * x[i]).clamp(-nmax, nmax - 1);
            let w = weight_of(x[i]);
            let lf = l as f32;
            sumlx += w * x[i] * lf;
            suml2 += w * lf * lf;
        }
        if suml2 > 0.0 && sumlx * sumlx > best * suml2 {
            for i in 0..n {
                let l = nearest_int(iscale * x[i]).clamp(-nmax, nmax - 1);
                l_out[i] = (nmax + l) as i8;
            }
            scale = sumlx / suml2;
            best = scale * sumlx;
        }
    }
    scale
}

/// Quantize one row of length `k` (multiple of 256) to GGML Q4_K (144 bytes per 256 values).
pub fn quantize_row_q4_k(x: &[f32], dst: &mut [u8]) {
    let k = x.len();
    debug_assert_eq!(k % QK_K, 0);
    let nb = k / QK_K;
    debug_assert_eq!(dst.len(), nb * 144);

    let mut l_buf = [0u8; QK_K];
    let mut l_aux = [0u8; 32];
    let mut weights = [0.0f32; 32];
    let mut mins = [0.0f32; QK_K / 32];
    let mut scales = [0.0f32; QK_K / 32];

    for b in 0..nb {
        let xb = &x[b * QK_K..(b + 1) * QK_K];
        let out = &mut dst[b * 144..(b + 1) * 144];
        let mut max_scale = 0.0f32;
        let mut max_min = 0.0f32;

        for j in 0..8 {
            let xj = &xb[32 * j..32 * j + 32];
            let mut sum_x2 = 0.0f32;
            for &v in xj {
                sum_x2 += v * v;
            }
            let av_x = (sum_x2 / 32.0).sqrt();
            for l in 0..32 {
                weights[l] = av_x + xj[l].abs();
            }
            scales[j] = make_qkx2_quants(
                32,
                15,
                xj,
                &weights,
                &mut l_buf[32 * j..32 * j + 32],
                &mut mins[j],
                &mut l_aux,
                -1.0,
                0.1,
                20,
                false,
            );
            if scales[j] > max_scale {
                max_scale = scales[j];
            }
            if mins[j] > max_min {
                max_min = mins[j];
            }
        }

        let inv_scale = if max_scale > 0.0 { 63.0 / max_scale } else { 0.0 };
        let inv_min = if max_min > 0.0 { 63.0 / max_min } else { 0.0 };
        let mut sc_bytes = [0u8; 12];
        for j in 0..8 {
            let ls = nearest_int(inv_scale * scales[j]).clamp(0, 63) as u8;
            let lm = nearest_int(inv_min * mins[j]).clamp(0, 63) as u8;
            if j < 4 {
                sc_bytes[j] = ls;
                sc_bytes[j + 4] = lm;
            } else {
                sc_bytes[j + 4] = (ls & 0xF) | ((lm & 0xF) << 4);
                sc_bytes[j - 4] |= (ls >> 4) << 6;
                sc_bytes[j] |= (lm >> 4) << 6;
            }
        }

        let d_f16 = f16::from_f32(max_scale / 63.0);
        let dmin_f16 = f16::from_f32(max_min / 63.0);
        let d_val = d_f16.to_f32();
        let dmin_val = dmin_f16.to_f32();

        for j in 0..8 {
            let (sc, m) = get_scale_min_k4(j, &sc_bytes);
            let d = d_val * (sc as f32);
            if d == 0.0 {
                continue;
            }
            let dm = dmin_val * (m as f32);
            let xj = &xb[32 * j..32 * j + 32];
            for ii in 0..32 {
                let l = nearest_int((xj[ii] + dm) / d).clamp(0, 15) as u8;
                l_buf[32 * j + ii] = l;
            }
        }

        // block_q4_K layout: f16 d (2B), f16 dmin (2B), u8 scales[12] (12B), u8 qs[128] (128B)
        out[0..2].copy_from_slice(&d_f16.to_le_bytes());
        out[2..4].copy_from_slice(&dmin_f16.to_le_bytes());
        out[4..16].copy_from_slice(&sc_bytes);
        for chunk in 0..4 {
            let j = chunk * 64;
            let q = &mut out[16 + chunk * 32..16 + (chunk + 1) * 32];
            for l in 0..32 {
                q[l] = l_buf[j + l] | (l_buf[j + l + 32] << 4);
            }
        }
    }
}

/// Quantize one row of length `k` (multiple of 256) to GGML Q5_K (176 bytes per 256 values).
pub fn quantize_row_q5_k(x: &[f32], dst: &mut [u8]) {
    let k = x.len();
    debug_assert_eq!(k % QK_K, 0);
    let nb = k / QK_K;
    debug_assert_eq!(dst.len(), nb * 176);

    let mut l_buf = [0u8; QK_K];
    let mut l_aux = [0u8; 32];
    let mut weights = [0.0f32; 32];
    let mut mins = [0.0f32; QK_K / 32];
    let mut scales = [0.0f32; QK_K / 32];

    for b in 0..nb {
        let xb = &x[b * QK_K..(b + 1) * QK_K];
        let out = &mut dst[b * 176..(b + 1) * 176];
        let mut max_scale = 0.0f32;
        let mut max_min = 0.0f32;

        for j in 0..8 {
            let xj = &xb[32 * j..32 * j + 32];
            let mut sum_x2 = 0.0f32;
            for &v in xj {
                sum_x2 += v * v;
            }
            let av_x = (sum_x2 / 32.0).sqrt();
            for l in 0..32 {
                weights[l] = av_x + xj[l].abs();
            }
            scales[j] = make_qkx2_quants(
                32,
                31,
                xj,
                &weights,
                &mut l_buf[32 * j..32 * j + 32],
                &mut mins[j],
                &mut l_aux,
                -0.5,
                0.1,
                15,
                false,
            );
            if scales[j] > max_scale {
                max_scale = scales[j];
            }
            if mins[j] > max_min {
                max_min = mins[j];
            }
        }

        let inv_scale = if max_scale > 0.0 { 63.0 / max_scale } else { 0.0 };
        let inv_min = if max_min > 0.0 { 63.0 / max_min } else { 0.0 };
        let mut sc_bytes = [0u8; 12];
        for j in 0..8 {
            let ls = nearest_int(inv_scale * scales[j]).clamp(0, 63) as u8;
            let lm = nearest_int(inv_min * mins[j]).clamp(0, 63) as u8;
            if j < 4 {
                sc_bytes[j] = ls;
                sc_bytes[j + 4] = lm;
            } else {
                sc_bytes[j + 4] = (ls & 0xF) | ((lm & 0xF) << 4);
                sc_bytes[j - 4] |= (ls >> 4) << 6;
                sc_bytes[j] |= (lm >> 4) << 6;
            }
        }

        let d_f16 = f16::from_f32(max_scale / 63.0);
        let dmin_f16 = f16::from_f32(max_min / 63.0);
        let d_val = d_f16.to_f32();
        let dmin_val = dmin_f16.to_f32();

        for j in 0..8 {
            let (sc, m) = get_scale_min_k4(j, &sc_bytes);
            let d = d_val * (sc as f32);
            if d == 0.0 {
                continue;
            }
            let dm = dmin_val * (m as f32);
            let xj = &xb[32 * j..32 * j + 32];
            for ii in 0..32 {
                let l = nearest_int((xj[ii] + dm) / d).clamp(0, 31) as u8;
                l_buf[32 * j + ii] = l;
            }
        }

        // block_q5_K layout: f16 d (2B), f16 dmin (2B), u8 scales[12] (12B), u8 qh[32] (32B), u8 qs[128] (128B)
        out[0..2].copy_from_slice(&d_f16.to_le_bytes());
        out[2..4].copy_from_slice(&dmin_f16.to_le_bytes());
        out[4..16].copy_from_slice(&sc_bytes);
        let mut qh = [0u8; 32];
        let mut m1 = 1u8;
        let mut m2 = 2u8;
        for chunk in 0..4 {
            let n = chunk * 64;
            let ql = &mut out[48 + chunk * 32..48 + (chunk + 1) * 32];
            for j in 0..32 {
                let mut l1 = l_buf[n + j];
                if l1 > 15 {
                    l1 -= 16;
                    qh[j] |= m1;
                }
                let mut l2 = l_buf[n + j + 32];
                if l2 > 15 {
                    l2 -= 16;
                    qh[j] |= m2;
                }
                ql[j] = l1 | (l2 << 4);
            }
            m1 <<= 2;
            m2 <<= 2;
        }
        out[16..48].copy_from_slice(&qh);
    }
}

/// Quantize one row of length `k` (multiple of 256) to GGML Q6_K (210 bytes per 256 values).
pub fn quantize_row_q6_k(x: &[f32], dst: &mut [u8]) {
    let k = x.len();
    debug_assert_eq!(k % QK_K, 0);
    let nb = k / QK_K;
    debug_assert_eq!(dst.len(), nb * 210);

    let mut l_buf = [0i8; QK_K];
    let mut scales = [0.0f32; QK_K / 16];

    for b in 0..nb {
        let xb = &x[b * QK_K..(b + 1) * QK_K];
        let out = &mut dst[b * 210..(b + 1) * 210];

        let mut max_scale = 0.0f32;
        let mut max_abs_scale = 0.0f32;
        for ib in 0..16 {
            let scale = make_qx_quants(16, 32, &xb[16 * ib..16 * ib + 16], &mut l_buf[16 * ib..16 * ib + 16], 1);
            scales[ib] = scale;
            let abs_scale = scale.abs();
            if abs_scale > max_abs_scale {
                max_abs_scale = abs_scale;
                max_scale = scale;
            }
        }

        if max_abs_scale < GROUP_MAX_EPS {
            out.fill(0);
            continue;
        }

        let iscale = -128.0 / max_scale;
        let d_f16 = f16::from_f32(1.0 / iscale);
        let d_val = d_f16.to_f32();
        let mut sc_i8 = [0i8; 16];
        for ib in 0..16 {
            sc_i8[ib] = nearest_int(iscale * scales[ib]).clamp(-128, 127) as i8;
        }

        for j in 0..16 {
            let d = d_val * (sc_i8[j] as f32);
            if d == 0.0 {
                continue;
            }
            for ii in 0..16 {
                let l = nearest_int(xb[16 * j + ii] / d).clamp(-32, 31);
                l_buf[16 * j + ii] = (l + 32) as i8;
            }
        }

        // block_q6_K layout: u8 ql[128] (0..128), u8 qh[64] (128..192), i8 scales[16] (192..208), f16 d (208..210)
        for chunk in 0..2 {
            let j = chunk * 128;
            let ql_off = chunk * 64;
            let qh_off = 128 + chunk * 32;
            for l in 0..32 {
                let v0 = l_buf[j + l] as u8;
                let v1 = l_buf[j + l + 32] as u8;
                let v2 = l_buf[j + l + 64] as u8;
                let v3 = l_buf[j + l + 96] as u8;
                out[ql_off + l] = (v0 & 0xF) | ((v2 & 0xF) << 4);
                out[ql_off + l + 32] = (v1 & 0xF) | ((v3 & 0xF) << 4);
                out[qh_off + l] = (v0 >> 4) | ((v1 >> 4) << 2) | ((v2 >> 4) << 4) | ((v3 >> 4) << 6);
            }
        }
        for ib in 0..16 {
            out[192 + ib] = sc_i8[ib] as u8;
        }
        out[208..210].copy_from_slice(&d_f16.to_le_bytes());
    }
}

/// Quantize one row of length `k` (multiple of 32) to GGML Q8_0 (34 bytes per 32 values).
pub fn quantize_row_q8_0(x: &[f32], dst: &mut [u8]) {
    let k = x.len();
    debug_assert_eq!(k % 32, 0);
    let nb = k / 32;
    debug_assert_eq!(dst.len(), nb * 34);
    for b in 0..nb {
        let xb = &x[b * 32..(b + 1) * 32];
        let out = &mut dst[b * 34..(b + 1) * 34];
        let mut amax = 0.0f32;
        for &v in xb {
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        out[0..2].copy_from_slice(&f16::from_f32(d).to_le_bytes());
        for j in 0..32 {
            out[2 + j] = (xb[j] * id).round_ties_even().clamp(-127.0, 127.0) as i8 as u8;
        }
    }
}

/// Quantize one row of length `k` (multiple of 32) to GGML Q4_0 (18 bytes per 32 values).
pub fn quantize_row_q4_0(x: &[f32], dst: &mut [u8]) {
    let k = x.len();
    debug_assert_eq!(k % 32, 0);
    let nb = k / 32;
    debug_assert_eq!(dst.len(), nb * 18);
    for b in 0..nb {
        let xb = &x[b * 32..(b + 1) * 32];
        let out = &mut dst[b * 18..(b + 1) * 18];
        let mut amax = 0.0f32;
        let mut max = 0.0f32;
        for &v in xb {
            let a = v.abs();
            if a > amax {
                amax = a;
                max = v;
            }
        }
        let d = max / -8.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        out[0..2].copy_from_slice(&f16::from_f32(d).to_le_bytes());
        for j in 0..16 {
            let x0 = ((xb[j] * id + 8.5) as i32).clamp(0, 15) as u8;
            let x1 = ((xb[j + 16] * id + 8.5) as i32).clamp(0, 15) as u8;
            out[2 + j] = x0 | (x1 << 4);
        }
    }
}

/// Quantize a whole 2D tensor (`nrows` rows of `k` f32s) in parallel across CPU threads.
pub fn quantize_tensor(src: &[f32], nrows: usize, k: usize, ty: GType) -> Vec<u8> {
    assert_eq!(src.len(), nrows * k);
    let (bs, bb) = ty.block().expect("unsupported quant type");
    assert_eq!(k % bs, 0, "row len {k} not divisible by block size {bs} for {ty:?}");
    let row_bytes = (k / bs) * bb;
    let mut dst = vec![0u8; nrows * row_bytes];

    let n_threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8).min(nrows.max(1));
    let rows_per = nrows.div_ceil(n_threads);

    std::thread::scope(|s| {
        for (ti, dst_chunk) in dst.chunks_mut(rows_per * row_bytes).enumerate() {
            let r0 = ti * rows_per;
            let nr = dst_chunk.len() / row_bytes;
            let src_chunk = &src[r0 * k..(r0 + nr) * k];
            s.spawn(move || {
                for r in 0..nr {
                    let sr = &src_chunk[r * k..(r + 1) * k];
                    let dr = &mut dst_chunk[r * row_bytes..(r + 1) * row_bytes];
                    quantize_row(sr, dr, ty);
                }
            });
        }
    });
    dst
}

pub fn quantize_row(src: &[f32], dst: &mut [u8], ty: GType) {
    match ty {
        GType::F32 => {
            for (i, &v) in src.iter().enumerate() {
                dst[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
            }
        }
        GType::F16 => {
            for (i, &v) in src.iter().enumerate() {
                dst[i * 2..(i + 1) * 2].copy_from_slice(&f16::from_f32(v).to_le_bytes());
            }
        }
        GType::BF16 => {
            for (i, &v) in src.iter().enumerate() {
                dst[i * 2..(i + 1) * 2].copy_from_slice(&bf16::from_f32(v).to_le_bytes());
            }
        }
        GType::Q8_0 => quantize_row_q8_0(src, dst),
        GType::Q4_0 => quantize_row_q4_0(src, dst),
        GType::Q4K => quantize_row_q4_k(src, dst),
        GType::Q5K => quantize_row_q5_k(src, dst),
        GType::Q6K => quantize_row_q6_k(src, dst),
        GType::LQ4_64 | GType::LQ4_64T => quantize_row_lq4_64(src, dst),
        GType::LQ3_64 | GType::LQ3_64T => quantize_row_lq3_64(src, dst),
        other => panic!("quantize_row not implemented for {other:?}"),
    }
}

/// Quantize one row of length `k` (multiple of 512) to llmrquant `LQ4_64` (272 bytes per 512 values, 4.25 bpw).
pub fn quantize_row_lq4_64(x: &[f32], dst: &mut [u8]) {
    const QK_LQ: usize = 512;
    let k = x.len();
    debug_assert_eq!(k % QK_LQ, 0);
    let nb = k / QK_LQ;
    debug_assert_eq!(dst.len(), nb * 272);

    let mut l_buf = [0u8; QK_LQ];
    let mut l_aux = [0u8; 64];
    let mut weights = [0.0f32; 64];
    let mut mins = [0.0f32; 8];
    let mut scales = [0.0f32; 8];

    for b in 0..nb {
        let xb = &x[b * QK_LQ..(b + 1) * QK_LQ];
        let out = &mut dst[b * 272..(b + 1) * 272];
        let mut max_scale = 0.0f32;
        let mut max_min = 0.0f32;

        for j in 0..8 {
            let xj = &xb[64 * j..64 * j + 64];
            let mut sum_x2 = 0.0f32;
            for &v in xj {
                sum_x2 += v * v;
            }
            let av_x = (sum_x2 / 64.0).sqrt();
            for l in 0..64 {
                weights[l] = av_x + xj[l].abs();
            }
            scales[j] = make_qkx2_quants(
                64,
                15,
                xj,
                &weights,
                &mut l_buf[64 * j..64 * j + 64],
                &mut mins[j],
                &mut l_aux,
                -1.0,
                0.1,
                20,
                false,
            );
            if scales[j] > max_scale {
                max_scale = scales[j];
            }
            if mins[j] > max_min {
                max_min = mins[j];
            }
        }

        let inv_scale = if max_scale > 0.0 { 63.0 / max_scale } else { 0.0 };
        let inv_min = if max_min > 0.0 { 63.0 / max_min } else { 0.0 };
        let mut sc_bytes = [0u8; 12];
        for j in 0..8 {
            let ls = nearest_int(inv_scale * scales[j]).clamp(0, 63) as u8;
            let lm = nearest_int(inv_min * mins[j]).clamp(0, 63) as u8;
            if j < 4 {
                sc_bytes[j] = ls;
                sc_bytes[j + 4] = lm;
            } else {
                sc_bytes[j + 4] = (ls & 0xF) | ((lm & 0xF) << 4);
                sc_bytes[j - 4] |= (ls >> 4) << 6;
                sc_bytes[j] |= (lm >> 4) << 6;
            }
        }

        let d_f16 = f16::from_f32(max_scale / 63.0);
        let dmin_f16 = f16::from_f32(max_min / 63.0);
        let d_val = d_f16.to_f32();
        let dmin_val = dmin_f16.to_f32();

        for j in 0..8 {
            let (sc, m) = get_scale_min_k4(j, &sc_bytes);
            let d = d_val * (sc as f32);
            if d == 0.0 {
                continue;
            }
            let dm = dmin_val * (m as f32);
            let xj = &xb[64 * j..64 * j + 64];
            for ii in 0..64 {
                l_buf[64 * j + ii] = nearest_int((xj[ii] + dm) / d).clamp(0, 15) as u8;
            }
        }

        out[0..2].copy_from_slice(&d_f16.to_le_bytes());
        out[2..4].copy_from_slice(&dmin_f16.to_le_bytes());
        out[4..16].copy_from_slice(&sc_bytes);
        for chunk in 0..4 {
            let base = chunk * 128;
            let q = &mut out[16 + chunk * 64..16 + (chunk + 1) * 64];
            for l in 0..64 {
                q[l] = l_buf[base + l] | (l_buf[base + l + 64] << 4);
            }
        }
    }
}

/// Normalized 32-point Walsh-Hadamard transform (self-inverse orthogonal: H32 * H32 = I32).
#[inline]
pub fn fwht32_inplace(x: &mut [f32]) {
    debug_assert_eq!(x.len(), 32);
    let mut step = 1usize;
    while step < 32 {
        let mut i = 0;
        while i < 32 {
            for j in 0..step {
                let a = x[i + j];
                let b = x[i + j + step];
                x[i + j] = a + b;
                x[i + j + step] = a - b;
            }
            i += step * 2;
        }
        step <<= 1;
    }
    const INV_SQRT32: f32 = 0.176_776_7;
    for v in x.iter_mut() {
        *v *= INV_SQRT32;
    }
}

/// Quantize one row of length `k` (multiple of 512) to Hadamard-32 rotated `LQ3_64` (208 B / 512 = 3.25 bpw).
/// Layout per 512-element super-block:
///   [0..16]    header: f16 d, f16 dmin, scales[12] (same 8x 6-bit scale/min packing as LQ4_64)
///   [16..144]  ql[4][32]: low 2 bits of (w0[0..32], w0[32..64], w1[0..32], w1[32..64]) per pair p=0..3
///   [144..208] qh[4][4] as u32 LE: top 1 bit (bit 2) of each 32-element half
pub fn quantize_row_lq3_64(x: &[f32], dst: &mut [u8]) {
    const QK_LQ: usize = 512;
    let k = x.len();
    debug_assert_eq!(k % QK_LQ, 0);
    let nb = k / QK_LQ;
    debug_assert_eq!(dst.len(), nb * 208);

    let mut rot = [0.0f32; QK_LQ];
    let mut l_buf = [0u8; QK_LQ];
    let mut l_aux = [0u8; 64];
    let mut weights = [0.0f32; 64];
    let mut mins = [0.0f32; 8];
    let mut scales = [0.0f32; 8];

    for b in 0..nb {
        rot.copy_from_slice(&x[b * QK_LQ..(b + 1) * QK_LQ]);
        for c in 0..16 {
            fwht32_inplace(&mut rot[c * 32..(c + 1) * 32]);
        }
        let out = &mut dst[b * 208..(b + 1) * 208];
        let mut max_scale = 0.0f32;
        let mut max_min = 0.0f32;

        for j in 0..8 {
            let xj = &rot[64 * j..64 * j + 64];
            let mut sum_x2 = 0.0f32;
            for &v in xj {
                sum_x2 += v * v;
            }
            let av_x = (sum_x2 / 64.0).sqrt();
            for l in 0..64 {
                weights[l] = av_x + xj[l].abs();
            }
            scales[j] = make_qkx2_quants(
                64,
                7,
                xj,
                &weights,
                &mut l_buf[64 * j..64 * j + 64],
                &mut mins[j],
                &mut l_aux,
                -1.0,
                0.1,
                20,
                false,
            );
            if scales[j] > max_scale {
                max_scale = scales[j];
            }
            if mins[j] > max_min {
                max_min = mins[j];
            }
        }

        let inv_scale = if max_scale > 0.0 { 63.0 / max_scale } else { 0.0 };
        let inv_min = if max_min > 0.0 { 63.0 / max_min } else { 0.0 };
        let mut sc_bytes = [0u8; 12];
        for j in 0..8 {
            let ls = nearest_int(inv_scale * scales[j]).clamp(0, 63) as u8;
            let lm = nearest_int(inv_min * mins[j]).clamp(0, 63) as u8;
            if j < 4 {
                sc_bytes[j] = ls;
                sc_bytes[j + 4] = lm;
            } else {
                sc_bytes[j + 4] = (ls & 0xF) | ((lm & 0xF) << 4);
                sc_bytes[j - 4] |= (ls >> 4) << 6;
                sc_bytes[j] |= (lm >> 4) << 6;
            }
        }

        let d_f16 = f16::from_f32(max_scale / 63.0);
        let dmin_f16 = f16::from_f32(max_min / 63.0);
        let d_val = d_f16.to_f32();
        let dmin_val = dmin_f16.to_f32();

        for j in 0..8 {
            let (sc, m) = get_scale_min_k4(j, &sc_bytes);
            let d = d_val * (sc as f32);
            if d == 0.0 {
                continue;
            }
            let dm = dmin_val * (m as f32);
            let xj = &rot[64 * j..64 * j + 64];
            for ii in 0..64 {
                l_buf[64 * j + ii] = nearest_int((xj[ii] + dm) / d).clamp(0, 7) as u8;
            }
        }

        out[0..2].copy_from_slice(&d_f16.to_le_bytes());
        out[2..4].copy_from_slice(&dmin_f16.to_le_bytes());
        out[4..16].copy_from_slice(&sc_bytes);
        for p in 0..4 {
            let base = p * 128;
            let ql = &mut out[16 + p * 32..16 + (p + 1) * 32];
            let mut h0 = 0u32;
            let mut h1 = 0u32;
            let mut h2 = 0u32;
            let mut h3 = 0u32;
            for l in 0..32 {
                let q0 = l_buf[base + l];
                let q1 = l_buf[base + 32 + l];
                let q2 = l_buf[base + 64 + l];
                let q3 = l_buf[base + 96 + l];
                ql[l] = (q0 & 3) | ((q1 & 3) << 2) | ((q2 & 3) << 4) | ((q3 & 3) << 6);
                if (q0 & 4) != 0 { h0 |= 1u32 << l; }
                if (q1 & 4) != 0 { h1 |= 1u32 << l; }
                if (q2 & 4) != 0 { h2 |= 1u32 << l; }
                if (q3 & 4) != 0 { h3 |= 1u32 << l; }
            }
            let qh = &mut out[144 + p * 16..144 + (p + 1) * 16];
            qh[0..4].copy_from_slice(&h0.to_le_bytes());
            qh[4..8].copy_from_slice(&h1.to_le_bytes());
            qh[8..12].copy_from_slice(&h2.to_le_bytes());
            qh[12..16].copy_from_slice(&h3.to_le_bytes());
        }
    }
}

/// Dequantize one row of GGML data into `out` (f32). Useful for host embedding lookup & tests.
pub fn dequantize_row(src: &[u8], out: &mut [f32], ty: GType) {
    let k = out.len();
    match ty {
        GType::F32 => {
            for (i, c) in src.chunks_exact(4).enumerate() {
                out[i] = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            }
        }
        GType::F16 => {
            for (i, c) in src.chunks_exact(2).enumerate() {
                out[i] = f16::from_le_bytes([c[0], c[1]]).to_f32();
            }
        }
        GType::BF16 => {
            for (i, c) in src.chunks_exact(2).enumerate() {
                out[i] = bf16::from_le_bytes([c[0], c[1]]).to_f32();
            }
        }
        GType::Q8_0 => {
            for (b, o) in src.chunks_exact(34).zip(out.chunks_exact_mut(32)) {
                let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
                for j in 0..32 {
                    o[j] = d * (b[2 + j] as i8 as f32);
                }
            }
        }
        GType::Q4_0 => {
            for (b, o) in src.chunks_exact(18).zip(out.chunks_exact_mut(32)) {
                let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
                for j in 0..16 {
                    o[j] = d * ((b[2 + j] & 0xF) as i32 - 8) as f32;
                    o[j + 16] = d * ((b[2 + j] >> 4) as i32 - 8) as f32;
                }
            }
        }
        GType::Q4K => {
            for (b, o) in src.chunks_exact(144).zip(out.chunks_exact_mut(QK_K)) {
                let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
                let dmin = f16::from_le_bytes([b[2], b[3]]).to_f32();
                let sc_bytes: [u8; 12] = b[4..16].try_into().unwrap();
                let mut is = 0usize;
                for chunk in 0..4 {
                    let (sc1, m1) = get_scale_min_k4(is, &sc_bytes);
                    let (sc2, m2) = get_scale_min_k4(is + 1, &sc_bytes);
                    let d1 = d * (sc1 as f32);
                    let min1 = dmin * (m1 as f32);
                    let d2 = d * (sc2 as f32);
                    let min2 = dmin * (m2 as f32);
                    let q = &b[16 + chunk * 32..16 + (chunk + 1) * 32];
                    for l in 0..32 {
                        o[chunk * 64 + l] = d1 * ((q[l] & 0xF) as f32) - min1;
                        o[chunk * 64 + l + 32] = d2 * ((q[l] >> 4) as f32) - min2;
                    }
                    is += 2;
                }
            }
        }
        GType::Q5K => {
            for (b, o) in src.chunks_exact(176).zip(out.chunks_exact_mut(QK_K)) {
                let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
                let dmin = f16::from_le_bytes([b[2], b[3]]).to_f32();
                let sc_bytes: [u8; 12] = b[4..16].try_into().unwrap();
                let qh = &b[16..48];
                let mut is = 0usize;
                let mut u1 = 1u8;
                let mut u2 = 2u8;
                for chunk in 0..4 {
                    let (sc1, m1) = get_scale_min_k4(is, &sc_bytes);
                    let (sc2, m2) = get_scale_min_k4(is + 1, &sc_bytes);
                    let d1 = d * (sc1 as f32);
                    let min1 = dmin * (m1 as f32);
                    let d2 = d * (sc2 as f32);
                    let min2 = dmin * (m2 as f32);
                    let ql = &b[48 + chunk * 32..48 + (chunk + 1) * 32];
                    for l in 0..32 {
                        let h1 = if (qh[l] & u1) != 0 { 16 } else { 0 };
                        let h2 = if (qh[l] & u2) != 0 { 16 } else { 0 };
                        o[chunk * 64 + l] = d1 * (((ql[l] & 0xF) + h1) as f32) - min1;
                        o[chunk * 64 + l + 32] = d2 * (((ql[l] >> 4) + h2) as f32) - min2;
                    }
                    is += 2;
                    u1 <<= 2;
                    u2 <<= 2;
                }
            }
        }
        GType::Q6K => {
            for (b, o) in src.chunks_exact(210).zip(out.chunks_exact_mut(QK_K)) {
                let d = f16::from_le_bytes([b[208], b[209]]).to_f32();
                for chunk in 0..2 {
                    let ql = &b[chunk * 64..chunk * 64 + 64];
                    let qh = &b[128 + chunk * 32..128 + (chunk + 1) * 32];
                    let sc = &b[192 + chunk * 8..192 + (chunk + 1) * 8];
                    let base = chunk * 128;
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = (((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) as i8) - 32;
                        let q2 = (((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) as i8) - 32;
                        let q3 = (((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i8) - 32;
                        let q4 = (((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i8) - 32;
                        o[base + l] = d * (sc[is] as i8 as f32) * (q1 as f32);
                        o[base + l + 32] = d * (sc[is + 2] as i8 as f32) * (q2 as f32);
                        o[base + l + 64] = d * (sc[is + 4] as i8 as f32) * (q3 as f32);
                        o[base + l + 96] = d * (sc[is + 6] as i8 as f32) * (q4 as f32);
                    }
                }
            }
        }
        GType::LQ4_64 | GType::LQ4_64T => {
            for (b, o) in src.chunks_exact(272).zip(out.chunks_exact_mut(512)) {
                let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
                let dmin = f16::from_le_bytes([b[2], b[3]]).to_f32();
                let sc_bytes: [u8; 12] = b[4..16].try_into().unwrap();
                for chunk in 0..4 {
                    let (sc1, m1) = get_scale_min_k4(chunk * 2, &sc_bytes);
                    let (sc2, m2) = get_scale_min_k4(chunk * 2 + 1, &sc_bytes);
                    let d1 = d * (sc1 as f32);
                    let min1 = dmin * (m1 as f32);
                    let d2 = d * (sc2 as f32);
                    let min2 = dmin * (m2 as f32);
                    let q = &b[16 + chunk * 64..16 + (chunk + 1) * 64];
                    for l in 0..64 {
                        o[chunk * 128 + l] = d1 * ((q[l] & 0xF) as f32) - min1;
                        o[chunk * 128 + l + 64] = d2 * ((q[l] >> 4) as f32) - min2;
                    }
                }
            }
        }
        GType::LQ3_64 | GType::LQ3_64T => {
            for (b, o) in src.chunks_exact(208).zip(out.chunks_exact_mut(512)) {
                let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
                let dmin = f16::from_le_bytes([b[2], b[3]]).to_f32();
                let sc_bytes: [u8; 12] = b[4..16].try_into().unwrap();
                for p in 0..4 {
                    let (sc1, m1) = get_scale_min_k4(p * 2, &sc_bytes);
                    let (sc2, m2) = get_scale_min_k4(p * 2 + 1, &sc_bytes);
                    let d1 = d * (sc1 as f32);
                    let min1 = dmin * (m1 as f32);
                    let d2 = d * (sc2 as f32);
                    let min2 = dmin * (m2 as f32);
                    let ql = &b[16 + p * 32..16 + (p + 1) * 32];
                    let qh = &b[144 + p * 16..144 + (p + 1) * 16];
                    let h0 = u32::from_le_bytes(qh[0..4].try_into().unwrap());
                    let h1 = u32::from_le_bytes(qh[4..8].try_into().unwrap());
                    let h2 = u32::from_le_bytes(qh[8..12].try_into().unwrap());
                    let h3 = u32::from_le_bytes(qh[12..16].try_into().unwrap());
                    let base = p * 128;
                    for l in 0..32 {
                        let q0 = (ql[l] & 3) | ((((h0 >> l) & 1) as u8) << 2);
                        let q1 = ((ql[l] >> 2) & 3) | ((((h1 >> l) & 1) as u8) << 2);
                        let q2 = ((ql[l] >> 4) & 3) | ((((h2 >> l) & 1) as u8) << 2);
                        let q3 = ((ql[l] >> 6) & 3) | ((((h3 >> l) & 1) as u8) << 2);
                        o[base + l] = d1 * (q0 as f32) - min1;
                        o[base + 32 + l] = d1 * (q1 as f32) - min1;
                        o[base + 64 + l] = d2 * (q2 as f32) - min2;
                        o[base + 96 + l] = d2 * (q3 as f32) - min2;
                    }
                }
                for c in 0..16 {
                    fwht32_inplace(&mut o[c * 32..(c + 1) * 32]);
                }
            }
        }
        GType::IQ4NL => {
            crate::llm::qwen4::deq_iq4nl(src, out);
        }
        other => panic!("dequantize_row not implemented for {other:?} (len {k})"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic(n: usize) -> Vec<f32> {
        // Deterministic pseudo-Gaussian distribution matching typical LLM weights
        let mut s = 0x1234_5678_9abc_def0u64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0
        };
        (0..n).map(|_| (next() + next() + next()) * 0.05).collect()
    }

    fn rel_rmse(a: &[f32], b: &[f32]) -> f32 {
        let mut e2 = 0.0f64;
        let mut x2 = 0.0f64;
        for (&x, &y) in a.iter().zip(b) {
            e2 += ((x - y) as f64).powi(2);
            x2 += (x as f64).powi(2);
        }
        (e2 / x2).sqrt() as f32
    }

    #[test]
    fn roundtrip_kquants() {
        let x = synthetic(2048);
        for (ty, max_err) in [
            (GType::Q8_0, 0.006),
            (GType::Q6K, 0.020),
            (GType::Q5K, 0.035),
            (GType::Q4K, 0.075),
            (GType::LQ4_64, 0.088),
            (GType::LQ3_64, 0.175),
            (GType::Q4_0, 0.095),
            (GType::BF16, 0.005),
            (GType::F16, 0.001),
        ] {
            let q = quantize_tensor(&x, 4, 512, ty);
            let mut dec = vec![0.0f32; x.len()];
            let (bs, bb) = ty.block().unwrap();
            let rb = 512 / bs * bb;
            for r in 0..4 {
                dequantize_row(&q[r * rb..(r + 1) * rb], &mut dec[r * 512..(r + 1) * 512], ty);
            }
            let err = rel_rmse(&x, &dec);
            assert!(err < max_err, "{ty:?} rel_rmse={err} >= {max_err}");
        }
    }
}
