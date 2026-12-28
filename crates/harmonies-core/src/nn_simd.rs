#![allow(unsafe_code)]

use std::arch::x86_64::*;

#[inline]
pub(crate) fn has_avx2_fma() -> bool {
    std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn hsum256_ps(v: __m256) -> f32 {
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(shuf, sums);
    let sums2 = _mm_add_ss(sums, shuf2);
    _mm_cvtss_f32(sums2)
}

/// Fast, full-f32-precision vectorized `exp(z)` for AVX2+FMA (`|rel err| < 2e-7`).
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn exp256_ps_fast(z: __m256) -> __m256 {
    let z = _mm256_max_ps(
        _mm256_min_ps(z, _mm256_set1_ps(80.0)),
        _mm256_set1_ps(-80.0),
    );
    let log2e = _mm256_set1_ps(1.442_695_04_f32);
    let ln2_hi = _mm256_set1_ps(0.693_359_375_f32);
    let ln2_lo = _mm256_set1_ps(-2.121_944_4e-4_f32);

    let fx = _mm256_round_ps(
        _mm256_mul_ps(z, log2e),
        _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC,
    );
    let r = _mm256_fnmadd_ps(fx, ln2_hi, z);
    let r = _mm256_fnmadd_ps(fx, ln2_lo, r);

    // Degree-6 Taylor polynomial on [-ln(2)/2, ln(2)/2]
    let c6 = _mm256_set1_ps(1.388_888_9e-3_f32);
    let c5 = _mm256_set1_ps(8.333_333_8e-3_f32);
    let c4 = _mm256_set1_ps(4.166_666_8e-2_f32);
    let c3 = _mm256_set1_ps(1.666_666_7e-1_f32);
    let c2 = _mm256_set1_ps(0.5_f32);
    let one = _mm256_set1_ps(1.0_f32);

    let mut p = _mm256_fmadd_ps(c6, r, c5);
    p = _mm256_fmadd_ps(p, r, c4);
    p = _mm256_fmadd_ps(p, r, c3);
    p = _mm256_fmadd_ps(p, r, c2);
    p = _mm256_fmadd_ps(p, r, one);
    p = _mm256_fmadd_ps(p, r, one);

    let ki = _mm256_cvtps_epi32(fx);
    let pow2n = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(ki, _mm256_set1_epi32(127)), 23));
    _mm256_mul_ps(p, pow2n)
}

/// Fast AVX2+FMA in-place softmax over a contiguous slice of finite logits.
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn softmax_inplace_avx2(scores: &mut [f32]) {
    let len = scores.len();
    if len == 0 {
        return;
    }
    let ptr = scores.as_mut_ptr();
    let mut max_s = *ptr;
    let mut i = 1usize;
    while i < len {
        let v = *ptr.add(i);
        if v > max_s {
            max_s = v;
        }
        i += 1;
    }

    let vmax = _mm256_set1_ps(max_s);
    let mut vsum = _mm256_setzero_ps();
    i = 0;
    while i + 8 <= len {
        let x = _mm256_sub_ps(_mm256_loadu_ps(ptr.add(i)), vmax);
        let e = exp256_ps_fast(x);
        _mm256_storeu_ps(ptr.add(i), e);
        vsum = _mm256_add_ps(vsum, e);
        i += 8;
    }
    let mut sum = hsum256_ps(vsum);
    while i < len {
        let e = (*ptr.add(i) - max_s).exp();
        *ptr.add(i) = e;
        sum += e;
        i += 1;
    }

    let inv_sum = 1.0f32 / sum;
    let vinv = _mm256_set1_ps(inv_sum);
    i = 0;
    while i + 8 <= len {
        let e = _mm256_loadu_ps(ptr.add(i));
        _mm256_storeu_ps(ptr.add(i), _mm256_mul_ps(e, vinv));
        i += 8;
    }
    while i < len {
        *ptr.add(i) *= inv_sum;
        i += 1;
    }
}

#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn silu_inplace_avx2(buf: &mut [f32]) {
    let len = buf.len();
    let ptr = buf.as_mut_ptr();
    let one = _mm256_set1_ps(1.0);
    let zero = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= len {
        let x = _mm256_loadu_ps(ptr.add(i));
        let neg_x = _mm256_sub_ps(zero, x);
        let denom = _mm256_add_ps(one, exp256_ps_fast(neg_x));
        let y = _mm256_div_ps(x, denom);
        _mm256_storeu_ps(ptr.add(i), y);
        i += 8;
    }
    while i < len {
        let x = *ptr.add(i);
        *ptr.add(i) = x / (1.0 + (-x).exp());
        i += 1;
    }
}

#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn add_bias_silu_inplace_avx2(buf: &mut [f32], bias: &[f32]) {
    assert_eq!(buf.len(), bias.len());
    let len = buf.len();
    let ptr = buf.as_mut_ptr();
    let bptr = bias.as_ptr();
    let one = _mm256_set1_ps(1.0);
    let zero = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= len {
        let x = _mm256_add_ps(_mm256_loadu_ps(ptr.add(i)), _mm256_loadu_ps(bptr.add(i)));
        let neg_x = _mm256_sub_ps(zero, x);
        let denom = _mm256_add_ps(one, exp256_ps_fast(neg_x));
        let y = _mm256_div_ps(x, denom);
        _mm256_storeu_ps(ptr.add(i), y);
        i += 8;
    }
    while i < len {
        let x = *ptr.add(i) + *bptr.add(i);
        *ptr.add(i) = x / (1.0 + (-x).exp());
        i += 1;
    }
}

#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn dot_avx2(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let len = a.len();
    let pa = a.as_ptr();
    let pb = b.as_ptr();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= len {
        let va0 = _mm256_loadu_ps(pa.add(i));
        let vb0 = _mm256_loadu_ps(pb.add(i));
        let va1 = _mm256_loadu_ps(pa.add(i + 8));
        let vb1 = _mm256_loadu_ps(pb.add(i + 8));
        acc0 = _mm256_fmadd_ps(va0, vb0, acc0);
        acc1 = _mm256_fmadd_ps(va1, vb1, acc1);
        i += 16;
    }
    while i + 8 <= len {
        let va = _mm256_loadu_ps(pa.add(i));
        let vb = _mm256_loadu_ps(pb.add(i));
        acc0 = _mm256_fmadd_ps(va, vb, acc0);
        i += 8;
    }
    let mut s = hsum256_ps(_mm256_add_ps(acc0, acc1));
    while i < len {
        s += *pa.add(i) * *pb.add(i);
        i += 1;
    }
    s
}

#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn axpy_avx2(dst: &mut [f32], src: &[f32], alpha: f32) {
    assert_eq!(dst.len(), src.len());
    let len = dst.len();
    let pd = dst.as_mut_ptr();
    let ps = src.as_ptr();
    let va = _mm256_set1_ps(alpha);
    let mut i = 0usize;
    while i + 16 <= len {
        let d0 = _mm256_loadu_ps(pd.add(i));
        let s0 = _mm256_loadu_ps(ps.add(i));
        let d1 = _mm256_loadu_ps(pd.add(i + 8));
        let s1 = _mm256_loadu_ps(ps.add(i + 8));
        _mm256_storeu_ps(pd.add(i), _mm256_fmadd_ps(va, s0, d0));
        _mm256_storeu_ps(pd.add(i + 8), _mm256_fmadd_ps(va, s1, d1));
        i += 16;
    }
    while i + 8 <= len {
        let d0 = _mm256_loadu_ps(pd.add(i));
        let s0 = _mm256_loadu_ps(ps.add(i));
        _mm256_storeu_ps(pd.add(i), _mm256_fmadd_ps(va, s0, d0));
        i += 8;
    }
    while i < len {
        *pd.add(i) += alpha * *ps.add(i);
        i += 1;
    }
}

#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn add_inplace_avx2(dst: &mut [f32], src: &[f32]) {
    assert_eq!(dst.len(), src.len());
    let len = dst.len();
    let pd = dst.as_mut_ptr();
    let ps = src.as_ptr();
    let mut i = 0usize;
    while i + 16 <= len {
        let d0 = _mm256_loadu_ps(pd.add(i));
        let s0 = _mm256_loadu_ps(ps.add(i));
        let d1 = _mm256_loadu_ps(pd.add(i + 8));
        let s1 = _mm256_loadu_ps(ps.add(i + 8));
        _mm256_storeu_ps(pd.add(i), _mm256_add_ps(d0, s0));
        _mm256_storeu_ps(pd.add(i + 8), _mm256_add_ps(d1, s1));
        i += 16;
    }
    while i + 8 <= len {
        let d0 = _mm256_loadu_ps(pd.add(i));
        let s0 = _mm256_loadu_ps(ps.add(i));
        _mm256_storeu_ps(pd.add(i), _mm256_add_ps(d0, s0));
        i += 8;
    }
    while i < len {
        *pd.add(i) += *ps.add(i);
        i += 1;
    }
}

#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn hex_dw_accum_avx2(
    nbsum: &mut [f32],
    dw: &mut [f32],
    y_nb: &[f32],
    dw_w: &[f32],
) {
    let len = nbsum.len();
    assert_eq!(dw.len(), len);
    assert_eq!(y_nb.len(), len);
    assert_eq!(dw_w.len(), len);
    let pn = nbsum.as_mut_ptr();
    let pd = dw.as_mut_ptr();
    let py = y_nb.as_ptr();
    let pw = dw_w.as_ptr();
    let mut i = 0usize;
    while i + 8 <= len {
        let yv = _mm256_loadu_ps(py.add(i));
        let nv = _mm256_loadu_ps(pn.add(i));
        let dv = _mm256_loadu_ps(pd.add(i));
        let wv = _mm256_loadu_ps(pw.add(i));
        _mm256_storeu_ps(pn.add(i), _mm256_add_ps(nv, yv));
        _mm256_storeu_ps(pd.add(i), _mm256_fmadd_ps(wv, yv, dv));
        i += 8;
    }
    while i < len {
        let y = *py.add(i);
        *pn.add(i) += y;
        *pd.add(i) += *pw.add(i) * y;
        i += 1;
    }
}

#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn layernorm_avx2(
    input: &[f32],
    weight: &[f32],
    bias: &[f32],
    output: &mut [f32],
    eps: f32,
) {
    let dim = input.len();
    assert_eq!(weight.len(), dim);
    assert_eq!(bias.len(), dim);
    assert_eq!(output.len(), dim);
    let px = input.as_ptr();
    let pw = weight.as_ptr();
    let pb = bias.as_ptr();
    let po = output.as_mut_ptr();

    let mut vsum = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= dim {
        vsum = _mm256_add_ps(vsum, _mm256_loadu_ps(px.add(i)));
        i += 8;
    }
    let mut sum = hsum256_ps(vsum);
    while i < dim {
        sum += *px.add(i);
        i += 1;
    }
    let inv_n = 1.0f32 / (dim as f32);
    let mean = sum * inv_n;
    let vmean = _mm256_set1_ps(mean);

    let mut vvar = _mm256_setzero_ps();
    i = 0;
    while i + 8 <= dim {
        let d = _mm256_sub_ps(_mm256_loadu_ps(px.add(i)), vmean);
        vvar = _mm256_fmadd_ps(d, d, vvar);
        i += 8;
    }
    let mut var_sum = hsum256_ps(vvar);
    while i < dim {
        let d = *px.add(i) - mean;
        var_sum += d * d;
        i += 1;
    }
    let inv_std = 1.0f32 / (var_sum * inv_n + eps).sqrt();
    let vinv = _mm256_set1_ps(inv_std);

    i = 0;
    while i + 8 <= dim {
        let d = _mm256_sub_ps(_mm256_loadu_ps(px.add(i)), vmean);
        let n = _mm256_mul_ps(d, vinv);
        let y = _mm256_fmadd_ps(n, _mm256_loadu_ps(pw.add(i)), _mm256_loadu_ps(pb.add(i)));
        _mm256_storeu_ps(po.add(i), y);
        i += 8;
    }
    while i < dim {
        *po.add(i) = (*px.add(i) - mean) * inv_std * *pw.add(i) + *pb.add(i);
        i += 1;
    }
}

#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn layernorm_inplace_avx2(
    buf: &mut [f32],
    weight: &[f32],
    bias: &[f32],
    eps: f32,
) {
    let dim = buf.len();
    assert_eq!(weight.len(), dim);
    assert_eq!(bias.len(), dim);
    let px = buf.as_mut_ptr();
    let pw = weight.as_ptr();
    let pb = bias.as_ptr();

    let mut vsum = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= dim {
        vsum = _mm256_add_ps(vsum, _mm256_loadu_ps(px.add(i)));
        i += 8;
    }
    let mut sum = hsum256_ps(vsum);
    while i < dim {
        sum += *px.add(i);
        i += 1;
    }
    let inv_n = 1.0f32 / (dim as f32);
    let mean = sum * inv_n;
    let vmean = _mm256_set1_ps(mean);

    let mut vvar = _mm256_setzero_ps();
    i = 0;
    while i + 8 <= dim {
        let d = _mm256_sub_ps(_mm256_loadu_ps(px.add(i)), vmean);
        vvar = _mm256_fmadd_ps(d, d, vvar);
        i += 8;
    }
    let mut var_sum = hsum256_ps(vvar);
    while i < dim {
        let d = *px.add(i) - mean;
        var_sum += d * d;
        i += 1;
    }
    let inv_std = 1.0f32 / (var_sum * inv_n + eps).sqrt();
    let vinv = _mm256_set1_ps(inv_std);

    i = 0;
    while i + 8 <= dim {
        let d = _mm256_sub_ps(_mm256_loadu_ps(px.add(i)), vmean);
        let n = _mm256_mul_ps(d, vinv);
        let y = _mm256_fmadd_ps(n, _mm256_loadu_ps(pw.add(i)), _mm256_loadu_ps(pb.add(i)));
        _mm256_storeu_ps(px.add(i), y);
        i += 8;
    }
    while i < dim {
        *px.add(i) = (*px.add(i) - mean) * inv_std * *pw.add(i) + *pb.add(i);
        i += 1;
    }
}

/// Packed BLIS-style AVX2+FMA single-row matrix-vector multiply (`[in_dim] -> [out_dim]`).
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn linear_forward_one_avx2(
    weight: &[f32],
    bias: &[f32],
    in_dim: usize,
    out_dim: usize,
    input: &[f32],
    output: &mut [f32],
) {
    assert_eq!(weight.len(), out_dim * in_dim);
    assert_eq!(bias.len(), out_dim);
    assert_eq!(input.len(), in_dim);
    assert_eq!(output.len(), out_dim);

    let w_base = weight.as_ptr();
    let b_ptr = bias.as_ptr();
    let x_ptr = input.as_ptr();
    let y_ptr = output.as_mut_ptr();

    let o16 = out_dim & !15;
    let o8 = out_dim & !7;

    let mut o = 0usize;
    while o + 32 <= o16 {
        let mut c0 = _mm256_loadu_ps(b_ptr.add(o));
        let mut c1 = _mm256_loadu_ps(b_ptr.add(o + 8));
        let mut c2 = _mm256_loadu_ps(b_ptr.add(o + 16));
        let mut c3 = _mm256_loadu_ps(b_ptr.add(o + 24));
        let mut wp0 = w_base.add(o * in_dim);
        let mut wp1 = w_base.add((o + 16) * in_dim);
        for k in 0..in_dim {
            let xv = _mm256_broadcast_ss(&*x_ptr.add(k));
            let w0 = _mm256_loadu_ps(wp0);
            let w1 = _mm256_loadu_ps(wp0.add(8));
            let w2 = _mm256_loadu_ps(wp1);
            let w3 = _mm256_loadu_ps(wp1.add(8));
            c0 = _mm256_fmadd_ps(xv, w0, c0);
            c1 = _mm256_fmadd_ps(xv, w1, c1);
            c2 = _mm256_fmadd_ps(xv, w2, c2);
            c3 = _mm256_fmadd_ps(xv, w3, c3);
            wp0 = wp0.add(16);
            wp1 = wp1.add(16);
        }
        _mm256_storeu_ps(y_ptr.add(o), c0);
        _mm256_storeu_ps(y_ptr.add(o + 8), c1);
        _mm256_storeu_ps(y_ptr.add(o + 16), c2);
        _mm256_storeu_ps(y_ptr.add(o + 24), c3);
        o += 32;
    }

    while o < o16 {
        let mut c0 = _mm256_loadu_ps(b_ptr.add(o));
        let mut c1 = _mm256_loadu_ps(b_ptr.add(o + 8));
        let mut wp = w_base.add(o * in_dim);
        for k in 0..in_dim {
            let xv = _mm256_broadcast_ss(&*x_ptr.add(k));
            c0 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(wp), c0);
            c1 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(wp.add(8)), c1);
            wp = wp.add(16);
        }
        _mm256_storeu_ps(y_ptr.add(o), c0);
        _mm256_storeu_ps(y_ptr.add(o + 8), c1);
        o += 16;
    }

    if o < o8 {
        let mut c0 = _mm256_loadu_ps(b_ptr.add(o));
        let mut wp = w_base.add(o * in_dim);
        for k in 0..in_dim {
            let xv = _mm256_broadcast_ss(&*x_ptr.add(k));
            c0 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(wp), c0);
            wp = wp.add(8);
        }
        _mm256_storeu_ps(y_ptr.add(o), c0);
        o += 8;
    }

    while o < out_dim {
        let w_row = std::slice::from_raw_parts(w_base.add(o * in_dim), in_dim);
        *y_ptr.add(o) = *b_ptr.add(o) + dot_avx2(w_row, input);
        o += 1;
    }
}

/// Packed BLIS-style AVX2+FMA batched matrix multiply (`[rows, in_dim] -> [rows, out_dim]`).
/// Uses 6x16 register blocking (12 YMM accumulators, 2 weight loads, 1 broadcast = 15/16 YMM regs).
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn linear_forward_rows_avx2(
    weight: &[f32],
    bias: &[f32],
    in_dim: usize,
    out_dim: usize,
    inputs: &[f32],
    outputs: &mut [f32],
    rows: usize,
) {
    assert_eq!(weight.len(), out_dim * in_dim);
    assert_eq!(bias.len(), out_dim);
    assert!(inputs.len() >= rows * in_dim);
    assert!(outputs.len() >= rows * out_dim);

    let w_base = weight.as_ptr();
    let b_ptr = bias.as_ptr();
    let x_base = inputs.as_ptr();
    let y_base = outputs.as_mut_ptr();

    let o16 = out_dim & !15;
    let o8 = out_dim & !7;

    let mut o = 0usize;
    while o < o16 {
        let w_panel = w_base.add(o * in_dim);
        let b0 = _mm256_loadu_ps(b_ptr.add(o));
        let b1 = _mm256_loadu_ps(b_ptr.add(o + 8));

        let mut r = 0usize;
        while r + 6 <= rows {
            let mut c00 = b0;
            let mut c01 = b1;
            let mut c10 = b0;
            let mut c11 = b1;
            let mut c20 = b0;
            let mut c21 = b1;
            let mut c30 = b0;
            let mut c31 = b1;
            let mut c40 = b0;
            let mut c41 = b1;
            let mut c50 = b0;
            let mut c51 = b1;

            let x0 = x_base.add(r * in_dim);
            let x1 = x_base.add((r + 1) * in_dim);
            let x2 = x_base.add((r + 2) * in_dim);
            let x3 = x_base.add((r + 3) * in_dim);
            let x4 = x_base.add((r + 4) * in_dim);
            let x5 = x_base.add((r + 5) * in_dim);

            let mut wp = w_panel;
            for k in 0..in_dim {
                let w0 = _mm256_loadu_ps(wp);
                let w1 = _mm256_loadu_ps(wp.add(8));
                wp = wp.add(16);

                let v0 = _mm256_broadcast_ss(&*x0.add(k));
                c00 = _mm256_fmadd_ps(v0, w0, c00);
                c01 = _mm256_fmadd_ps(v0, w1, c01);

                let v1 = _mm256_broadcast_ss(&*x1.add(k));
                c10 = _mm256_fmadd_ps(v1, w0, c10);
                c11 = _mm256_fmadd_ps(v1, w1, c11);

                let v2 = _mm256_broadcast_ss(&*x2.add(k));
                c20 = _mm256_fmadd_ps(v2, w0, c20);
                c21 = _mm256_fmadd_ps(v2, w1, c21);

                let v3 = _mm256_broadcast_ss(&*x3.add(k));
                c30 = _mm256_fmadd_ps(v3, w0, c30);
                c31 = _mm256_fmadd_ps(v3, w1, c31);

                let v4 = _mm256_broadcast_ss(&*x4.add(k));
                c40 = _mm256_fmadd_ps(v4, w0, c40);
                c41 = _mm256_fmadd_ps(v4, w1, c41);

                let v5 = _mm256_broadcast_ss(&*x5.add(k));
                c50 = _mm256_fmadd_ps(v5, w0, c50);
                c51 = _mm256_fmadd_ps(v5, w1, c51);
            }

            _mm256_storeu_ps(y_base.add(r * out_dim + o), c00);
            _mm256_storeu_ps(y_base.add(r * out_dim + o + 8), c01);
            _mm256_storeu_ps(y_base.add((r + 1) * out_dim + o), c10);
            _mm256_storeu_ps(y_base.add((r + 1) * out_dim + o + 8), c11);
            _mm256_storeu_ps(y_base.add((r + 2) * out_dim + o), c20);
            _mm256_storeu_ps(y_base.add((r + 2) * out_dim + o + 8), c21);
            _mm256_storeu_ps(y_base.add((r + 3) * out_dim + o), c30);
            _mm256_storeu_ps(y_base.add((r + 3) * out_dim + o + 8), c31);
            _mm256_storeu_ps(y_base.add((r + 4) * out_dim + o), c40);
            _mm256_storeu_ps(y_base.add((r + 4) * out_dim + o + 8), c41);
            _mm256_storeu_ps(y_base.add((r + 5) * out_dim + o), c50);
            _mm256_storeu_ps(y_base.add((r + 5) * out_dim + o + 8), c51);
            r += 6;
        }

        while r + 4 <= rows {
            let mut c00 = b0;
            let mut c01 = b1;
            let mut c10 = b0;
            let mut c11 = b1;
            let mut c20 = b0;
            let mut c21 = b1;
            let mut c30 = b0;
            let mut c31 = b1;

            let x0 = x_base.add(r * in_dim);
            let x1 = x_base.add((r + 1) * in_dim);
            let x2 = x_base.add((r + 2) * in_dim);
            let x3 = x_base.add((r + 3) * in_dim);

            let mut wp = w_panel;
            for k in 0..in_dim {
                let w0 = _mm256_loadu_ps(wp);
                let w1 = _mm256_loadu_ps(wp.add(8));
                wp = wp.add(16);

                let v0 = _mm256_broadcast_ss(&*x0.add(k));
                c00 = _mm256_fmadd_ps(v0, w0, c00);
                c01 = _mm256_fmadd_ps(v0, w1, c01);

                let v1 = _mm256_broadcast_ss(&*x1.add(k));
                c10 = _mm256_fmadd_ps(v1, w0, c10);
                c11 = _mm256_fmadd_ps(v1, w1, c11);

                let v2 = _mm256_broadcast_ss(&*x2.add(k));
                c20 = _mm256_fmadd_ps(v2, w0, c20);
                c21 = _mm256_fmadd_ps(v2, w1, c21);

                let v3 = _mm256_broadcast_ss(&*x3.add(k));
                c30 = _mm256_fmadd_ps(v3, w0, c30);
                c31 = _mm256_fmadd_ps(v3, w1, c31);
            }

            _mm256_storeu_ps(y_base.add(r * out_dim + o), c00);
            _mm256_storeu_ps(y_base.add(r * out_dim + o + 8), c01);
            _mm256_storeu_ps(y_base.add((r + 1) * out_dim + o), c10);
            _mm256_storeu_ps(y_base.add((r + 1) * out_dim + o + 8), c11);
            _mm256_storeu_ps(y_base.add((r + 2) * out_dim + o), c20);
            _mm256_storeu_ps(y_base.add((r + 2) * out_dim + o + 8), c21);
            _mm256_storeu_ps(y_base.add((r + 3) * out_dim + o), c30);
            _mm256_storeu_ps(y_base.add((r + 3) * out_dim + o + 8), c31);
            r += 4;
        }

        while r + 2 <= rows {
            let mut c00 = b0;
            let mut c01 = b1;
            let mut c10 = b0;
            let mut c11 = b1;
            let x0 = x_base.add(r * in_dim);
            let x1 = x_base.add((r + 1) * in_dim);
            let mut wp = w_panel;
            for k in 0..in_dim {
                let w0 = _mm256_loadu_ps(wp);
                let w1 = _mm256_loadu_ps(wp.add(8));
                wp = wp.add(16);
                let v0 = _mm256_broadcast_ss(&*x0.add(k));
                c00 = _mm256_fmadd_ps(v0, w0, c00);
                c01 = _mm256_fmadd_ps(v0, w1, c01);
                let v1 = _mm256_broadcast_ss(&*x1.add(k));
                c10 = _mm256_fmadd_ps(v1, w0, c10);
                c11 = _mm256_fmadd_ps(v1, w1, c11);
            }
            _mm256_storeu_ps(y_base.add(r * out_dim + o), c00);
            _mm256_storeu_ps(y_base.add(r * out_dim + o + 8), c01);
            _mm256_storeu_ps(y_base.add((r + 1) * out_dim + o), c10);
            _mm256_storeu_ps(y_base.add((r + 1) * out_dim + o + 8), c11);
            r += 2;
        }

        if r < rows {
            let mut c00 = b0;
            let mut c01 = b1;
            let x0 = x_base.add(r * in_dim);
            let mut wp = w_panel;
            for k in 0..in_dim {
                let w0 = _mm256_loadu_ps(wp);
                let w1 = _mm256_loadu_ps(wp.add(8));
                wp = wp.add(16);
                let v0 = _mm256_broadcast_ss(&*x0.add(k));
                c00 = _mm256_fmadd_ps(v0, w0, c00);
                c01 = _mm256_fmadd_ps(v0, w1, c01);
            }
            _mm256_storeu_ps(y_base.add(r * out_dim + o), c00);
            _mm256_storeu_ps(y_base.add(r * out_dim + o + 8), c01);
        }

        o += 16;
    }

    if o < o8 {
        let w_panel = w_base.add(o * in_dim);
        let b0 = _mm256_loadu_ps(b_ptr.add(o));
        let mut r = 0usize;
        while r + 4 <= rows {
            let mut c0 = b0;
            let mut c1 = b0;
            let mut c2 = b0;
            let mut c3 = b0;
            let x0 = x_base.add(r * in_dim);
            let x1 = x_base.add((r + 1) * in_dim);
            let x2 = x_base.add((r + 2) * in_dim);
            let x3 = x_base.add((r + 3) * in_dim);
            let mut wp = w_panel;
            for k in 0..in_dim {
                let w0 = _mm256_loadu_ps(wp);
                wp = wp.add(8);
                c0 = _mm256_fmadd_ps(_mm256_broadcast_ss(&*x0.add(k)), w0, c0);
                c1 = _mm256_fmadd_ps(_mm256_broadcast_ss(&*x1.add(k)), w0, c1);
                c2 = _mm256_fmadd_ps(_mm256_broadcast_ss(&*x2.add(k)), w0, c2);
                c3 = _mm256_fmadd_ps(_mm256_broadcast_ss(&*x3.add(k)), w0, c3);
            }
            _mm256_storeu_ps(y_base.add(r * out_dim + o), c0);
            _mm256_storeu_ps(y_base.add((r + 1) * out_dim + o), c1);
            _mm256_storeu_ps(y_base.add((r + 2) * out_dim + o), c2);
            _mm256_storeu_ps(y_base.add((r + 3) * out_dim + o), c3);
            r += 4;
        }
        while r < rows {
            let mut c0 = b0;
            let x0 = x_base.add(r * in_dim);
            let mut wp = w_panel;
            for k in 0..in_dim {
                let w0 = _mm256_loadu_ps(wp);
                wp = wp.add(8);
                c0 = _mm256_fmadd_ps(_mm256_broadcast_ss(&*x0.add(k)), w0, c0);
            }
            _mm256_storeu_ps(y_base.add(r * out_dim + o), c0);
            r += 1;
        }
        o += 8;
    }

    while o < out_dim {
        let w_row = std::slice::from_raw_parts(w_base.add(o * in_dim), in_dim);
        let b = *b_ptr.add(o);
        for r in 0..rows {
            let x_row = std::slice::from_raw_parts(x_base.add(r * in_dim), in_dim);
            *y_base.add(r * out_dim + o) = b + dot_avx2(w_row, x_row);
        }
        o += 1;
    }
}

/// Quantize `rows` contiguous `f32` activation rows of length `in_dim` into per-row
/// unsigned 7-bit integers `u8 in [0, 127]` padded to `k_pad = (in_dim + 3) & !3`.
///
/// Using `[0, 127]` guarantees `127 * 127 * 2 = 32,258 < 32,767 = i16::MAX`, so
/// `_mm256_maddubs_epi16(u8, i8)` can never saturate.
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn quantize_rows_u8_avx2(
    inputs: &[f32],
    rows: usize,
    in_dim: usize,
    k_pad: usize,
    q_x: &mut [u8],
    scales: &mut [f32],
    mins: &mut [f32],
) {
    assert!(k_pad >= in_dim && k_pad % 4 == 0);
    assert!(inputs.len() >= rows * in_dim);
    assert!(q_x.len() >= rows * k_pad);
    assert!(scales.len() >= rows);
    assert!(mins.len() >= rows);

    let x_base = inputs.as_ptr();
    let q_base = q_x.as_mut_ptr();
    let vzero = _mm256_setzero_ps();
    let v127 = _mm256_set1_ps(127.0);

    for r in 0..rows {
        let px = x_base.add(r * in_dim);
        let pq = q_base.add(r * k_pad);

        // 1. Find min/max across row
        let mut vmin = _mm256_set1_ps(f32::INFINITY);
        let mut vmax = _mm256_set1_ps(f32::NEG_INFINITY);
        let mut k = 0usize;
        while k + 8 <= in_dim {
            let v = _mm256_loadu_ps(px.add(k));
            vmin = _mm256_min_ps(vmin, v);
            vmax = _mm256_max_ps(vmax, v);
            k += 8;
        }
        let mut tmp_min = [0.0f32; 8];
        let mut tmp_max = [0.0f32; 8];
        _mm256_storeu_ps(tmp_min.as_mut_ptr(), vmin);
        _mm256_storeu_ps(tmp_max.as_mut_ptr(), vmax);
        let mut min_v = tmp_min[0];
        let mut max_v = tmp_max[0];
        for i in 1..8 {
            if tmp_min[i] < min_v {
                min_v = tmp_min[i];
            }
            if tmp_max[i] > max_v {
                max_v = tmp_max[i];
            }
        }
        while k < in_dim {
            let v = *px.add(k);
            if v < min_v {
                min_v = v;
            }
            if v > max_v {
                max_v = v;
            }
            k += 1;
        }

        let span = max_v - min_v;
        *mins.get_unchecked_mut(r) = min_v;
        if !(span > 1e-8) {
            *scales.get_unchecked_mut(r) = 0.0;
            std::ptr::write_bytes(pq, 0, k_pad);
            continue;
        }

        let scale = span * (1.0f32 / 127.0);
        let inv_scale = 127.0f32 / span;
        *scales.get_unchecked_mut(r) = scale;

        let vmin_b = _mm256_set1_ps(min_v);
        let vinv_b = _mm256_set1_ps(inv_scale);
        k = 0;
        while k + 8 <= in_dim {
            let v = _mm256_loadu_ps(px.add(k));
            let qf = _mm256_mul_ps(_mm256_sub_ps(v, vmin_b), vinv_b);
            let qc = _mm256_min_ps(_mm256_max_ps(qf, vzero), v127);
            let qi = _mm256_cvtps_epi32(qc);
            let lo = _mm256_castsi256_si128(qi);
            let hi = _mm256_extracti128_si256(qi, 1);
            let p16 = _mm_packus_epi32(lo, hi);
            let p8 = _mm_packus_epi16(p16, p16);
            std::ptr::write_unaligned(pq.add(k) as *mut i64, _mm_cvtsi128_si64(p8));
            k += 8;
        }
        while k < in_dim {
            let qf = ((*px.add(k) - min_v) * inv_scale).round().clamp(0.0, 127.0);
            *pq.add(k) = qf as u8;
            k += 1;
        }
        while k < k_pad {
            *pq.add(k) = 0;
            k += 1;
        }
    }
}

/// W8A8 AVX2+FMA single-row GEMV (`rows == 1`).
/// `q_weight` is packed in `[N/16, K_pad/4, 2, 8, 4]` panels (plus optional `NR=8` and scalar tail).
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn linear_q8_forward_one_avx2(
    q_weight: &[i8],
    w_scale: &[f32],
    w_sum_scaled: &[f32],
    bias: &[f32],
    in_dim: usize,
    out_dim: usize,
    k_pad: usize,
    input: &[f32],
    output: &mut [f32],
    q_x: &mut [u8],
) {
    assert!(k_pad >= in_dim && k_pad % 4 == 0);
    assert_eq!(q_weight.len(), out_dim * k_pad);
    assert_eq!(w_scale.len(), out_dim);
    assert_eq!(w_sum_scaled.len(), out_dim);
    assert_eq!(bias.len(), out_dim);
    assert_eq!(input.len(), in_dim);
    assert_eq!(output.len(), out_dim);
    assert!(q_x.len() >= k_pad);

    let mut scales = [0.0f32; 1];
    let mut mins = [0.0f32; 1];
    quantize_rows_u8_avx2(input, 1, in_dim, k_pad, q_x, &mut scales, &mut mins);
    let sx = scales[0];
    let xm = mins[0];
    let vsx = _mm256_set1_ps(sx);
    let vxm = _mm256_set1_ps(xm);
    let ones16 = _mm256_set1_epi16(1);

    let k_groups = k_pad / 4;
    let o32 = out_dim & !31;
    let o16 = out_dim & !15;
    let o8 = out_dim & !7;

    let w_base = q_weight.as_ptr();
    let ws_ptr = w_scale.as_ptr();
    let wsum_ptr = w_sum_scaled.as_ptr();
    let b_ptr = bias.as_ptr();
    let qx_ptr = q_x.as_ptr();
    let y_ptr = output.as_mut_ptr();

    let mut o = 0usize;
    while o < o32 {
        let mut a0 = _mm256_setzero_si256();
        let mut a1 = _mm256_setzero_si256();
        let mut a2 = _mm256_setzero_si256();
        let mut a3 = _mm256_setzero_si256();
        let mut wp0 = w_base.add(o * k_pad);
        let mut wp1 = w_base.add((o + 16) * k_pad);
        for kg in 0..k_groups {
            let x_b = _mm256_set1_epi32(std::ptr::read_unaligned(qx_ptr.add(kg * 4) as *const i32));
            let w0 = _mm256_loadu_si256(wp0 as *const __m256i);
            let w1 = _mm256_loadu_si256(wp0.add(32) as *const __m256i);
            let w2 = _mm256_loadu_si256(wp1 as *const __m256i);
            let w3 = _mm256_loadu_si256(wp1.add(32) as *const __m256i);
            wp0 = wp0.add(64);
            wp1 = wp1.add(64);
            a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_maddubs_epi16(x_b, w0), ones16));
            a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_maddubs_epi16(x_b, w1), ones16));
            a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(_mm256_maddubs_epi16(x_b, w2), ones16));
            a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(_mm256_maddubs_epi16(x_b, w3), ones16));
        }
        let y0 = _mm256_fmadd_ps(
            _mm256_cvtepi32_ps(a0),
            _mm256_mul_ps(vsx, _mm256_loadu_ps(ws_ptr.add(o))),
            _mm256_fmadd_ps(vxm, _mm256_loadu_ps(wsum_ptr.add(o)), _mm256_loadu_ps(b_ptr.add(o))),
        );
        let y1 = _mm256_fmadd_ps(
            _mm256_cvtepi32_ps(a1),
            _mm256_mul_ps(vsx, _mm256_loadu_ps(ws_ptr.add(o + 8))),
            _mm256_fmadd_ps(vxm, _mm256_loadu_ps(wsum_ptr.add(o + 8)), _mm256_loadu_ps(b_ptr.add(o + 8))),
        );
        let y2 = _mm256_fmadd_ps(
            _mm256_cvtepi32_ps(a2),
            _mm256_mul_ps(vsx, _mm256_loadu_ps(ws_ptr.add(o + 16))),
            _mm256_fmadd_ps(vxm, _mm256_loadu_ps(wsum_ptr.add(o + 16)), _mm256_loadu_ps(b_ptr.add(o + 16))),
        );
        let y3 = _mm256_fmadd_ps(
            _mm256_cvtepi32_ps(a3),
            _mm256_mul_ps(vsx, _mm256_loadu_ps(ws_ptr.add(o + 24))),
            _mm256_fmadd_ps(vxm, _mm256_loadu_ps(wsum_ptr.add(o + 24)), _mm256_loadu_ps(b_ptr.add(o + 24))),
        );
        _mm256_storeu_ps(y_ptr.add(o), y0);
        _mm256_storeu_ps(y_ptr.add(o + 8), y1);
        _mm256_storeu_ps(y_ptr.add(o + 16), y2);
        _mm256_storeu_ps(y_ptr.add(o + 24), y3);
        o += 32;
    }

    while o < o16 {
        let mut a0 = _mm256_setzero_si256();
        let mut a1 = _mm256_setzero_si256();
        let mut wp = w_base.add(o * k_pad);
        for kg in 0..k_groups {
            let x_b = _mm256_set1_epi32(std::ptr::read_unaligned(qx_ptr.add(kg * 4) as *const i32));
            let w0 = _mm256_loadu_si256(wp as *const __m256i);
            let w1 = _mm256_loadu_si256(wp.add(32) as *const __m256i);
            wp = wp.add(64);
            a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_maddubs_epi16(x_b, w0), ones16));
            a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_maddubs_epi16(x_b, w1), ones16));
        }
        let y0 = _mm256_fmadd_ps(
            _mm256_cvtepi32_ps(a0),
            _mm256_mul_ps(vsx, _mm256_loadu_ps(ws_ptr.add(o))),
            _mm256_fmadd_ps(vxm, _mm256_loadu_ps(wsum_ptr.add(o)), _mm256_loadu_ps(b_ptr.add(o))),
        );
        let y1 = _mm256_fmadd_ps(
            _mm256_cvtepi32_ps(a1),
            _mm256_mul_ps(vsx, _mm256_loadu_ps(ws_ptr.add(o + 8))),
            _mm256_fmadd_ps(vxm, _mm256_loadu_ps(wsum_ptr.add(o + 8)), _mm256_loadu_ps(b_ptr.add(o + 8))),
        );
        _mm256_storeu_ps(y_ptr.add(o), y0);
        _mm256_storeu_ps(y_ptr.add(o + 8), y1);
        o += 16;
    }

    if o < o8 {
        let mut a0 = _mm256_setzero_si256();
        let mut wp = w_base.add(o * k_pad);
        for kg in 0..k_groups {
            let x_b = _mm256_set1_epi32(std::ptr::read_unaligned(qx_ptr.add(kg * 4) as *const i32));
            let w0 = _mm256_loadu_si256(wp as *const __m256i);
            wp = wp.add(32);
            a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_maddubs_epi16(x_b, w0), ones16));
        }
        let y0 = _mm256_fmadd_ps(
            _mm256_cvtepi32_ps(a0),
            _mm256_mul_ps(vsx, _mm256_loadu_ps(ws_ptr.add(o))),
            _mm256_fmadd_ps(vxm, _mm256_loadu_ps(wsum_ptr.add(o)), _mm256_loadu_ps(b_ptr.add(o))),
        );
        _mm256_storeu_ps(y_ptr.add(o), y0);
        o += 8;
    }

    while o < out_dim {
        let w_row = w_base.add(o * k_pad);
        let mut acc = 0i32;
        for k in 0..in_dim {
            acc += (*qx_ptr.add(k) as i32) * (*w_row.add(k) as i32);
        }
        *y_ptr.add(o) = (acc as f32) * (sx * *ws_ptr.add(o)) + (xm * *wsum_ptr.add(o) + *b_ptr.add(o));
        o += 1;
    }
}

/// W8A8 AVX2+FMA multi-row GEMM (`MR=4, NR=16` microkernel).
/// Zero-saturation `u8 [0, 127] x i8 [-127, 127]` with exact `x_min * w_sum` correction.
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn linear_q8_forward_rows_avx2(
    q_weight: &[i8],
    w_scale: &[f32],
    w_sum_scaled: &[f32],
    bias: &[f32],
    in_dim: usize,
    out_dim: usize,
    k_pad: usize,
    inputs: &[f32],
    outputs: &mut [f32],
    rows: usize,
    q_x: &mut [u8],
    q_scales: &mut [f32],
    q_mins: &mut [f32],
) {
    assert!(k_pad >= in_dim && k_pad % 4 == 0);
    assert_eq!(q_weight.len(), out_dim * k_pad);
    assert_eq!(w_scale.len(), out_dim);
    assert_eq!(w_sum_scaled.len(), out_dim);
    assert_eq!(bias.len(), out_dim);
    assert!(inputs.len() >= rows * in_dim);
    assert!(outputs.len() >= rows * out_dim);
    assert!(q_x.len() >= rows * k_pad);
    assert!(q_scales.len() >= rows);
    assert!(q_mins.len() >= rows);

    if rows == 0 {
        return;
    }
    quantize_rows_u8_avx2(inputs, rows, in_dim, k_pad, q_x, q_scales, q_mins);

    let k_groups = k_pad / 4;
    let o16 = out_dim & !15;
    let o8 = out_dim & !7;
    let ones16 = _mm256_set1_epi16(1);

    let w_base = q_weight.as_ptr();
    let ws_ptr = w_scale.as_ptr();
    let wsum_ptr = w_sum_scaled.as_ptr();
    let b_ptr = bias.as_ptr();
    let qx_base = q_x.as_ptr();
    let y_base = outputs.as_mut_ptr();

    let mut o = 0usize;
    while o < o16 {
        let w_panel = w_base.add(o * k_pad);
        let ws0 = _mm256_loadu_ps(ws_ptr.add(o));
        let ws1 = _mm256_loadu_ps(ws_ptr.add(o + 8));
        let wsum0 = _mm256_loadu_ps(wsum_ptr.add(o));
        let wsum1 = _mm256_loadu_ps(wsum_ptr.add(o + 8));
        let b0 = _mm256_loadu_ps(b_ptr.add(o));
        let b1 = _mm256_loadu_ps(b_ptr.add(o + 8));

        let mut r = 0usize;
        while r + 4 <= rows {
            let mut a00 = _mm256_setzero_si256();
            let mut a01 = _mm256_setzero_si256();
            let mut a10 = _mm256_setzero_si256();
            let mut a11 = _mm256_setzero_si256();
            let mut a20 = _mm256_setzero_si256();
            let mut a21 = _mm256_setzero_si256();
            let mut a30 = _mm256_setzero_si256();
            let mut a31 = _mm256_setzero_si256();

            let qx0 = qx_base.add(r * k_pad);
            let qx1 = qx_base.add((r + 1) * k_pad);
            let qx2 = qx_base.add((r + 2) * k_pad);
            let qx3 = qx_base.add((r + 3) * k_pad);

            let mut wp = w_panel;
            for kg in 0..k_groups {
                let w0 = _mm256_loadu_si256(wp as *const __m256i);
                let w1 = _mm256_loadu_si256(wp.add(32) as *const __m256i);
                wp = wp.add(64);
                let ko = kg * 4;

                let x0 = _mm256_set1_epi32(std::ptr::read_unaligned(qx0.add(ko) as *const i32));
                a00 = _mm256_add_epi32(a00, _mm256_madd_epi16(_mm256_maddubs_epi16(x0, w0), ones16));
                a01 = _mm256_add_epi32(a01, _mm256_madd_epi16(_mm256_maddubs_epi16(x0, w1), ones16));

                let x1 = _mm256_set1_epi32(std::ptr::read_unaligned(qx1.add(ko) as *const i32));
                a10 = _mm256_add_epi32(a10, _mm256_madd_epi16(_mm256_maddubs_epi16(x1, w0), ones16));
                a11 = _mm256_add_epi32(a11, _mm256_madd_epi16(_mm256_maddubs_epi16(x1, w1), ones16));

                let x2 = _mm256_set1_epi32(std::ptr::read_unaligned(qx2.add(ko) as *const i32));
                a20 = _mm256_add_epi32(a20, _mm256_madd_epi16(_mm256_maddubs_epi16(x2, w0), ones16));
                a21 = _mm256_add_epi32(a21, _mm256_madd_epi16(_mm256_maddubs_epi16(x2, w1), ones16));

                let x3 = _mm256_set1_epi32(std::ptr::read_unaligned(qx3.add(ko) as *const i32));
                a30 = _mm256_add_epi32(a30, _mm256_madd_epi16(_mm256_maddubs_epi16(x3, w0), ones16));
                a31 = _mm256_add_epi32(a31, _mm256_madd_epi16(_mm256_maddubs_epi16(x3, w1), ones16));
            }

            let vsx0 = _mm256_set1_ps(*q_scales.get_unchecked(r));
            let vxm0 = _mm256_set1_ps(*q_mins.get_unchecked(r));
            _mm256_storeu_ps(
                y_base.add(r * out_dim + o),
                _mm256_fmadd_ps(_mm256_cvtepi32_ps(a00), _mm256_mul_ps(vsx0, ws0), _mm256_fmadd_ps(vxm0, wsum0, b0)),
            );
            _mm256_storeu_ps(
                y_base.add(r * out_dim + o + 8),
                _mm256_fmadd_ps(_mm256_cvtepi32_ps(a01), _mm256_mul_ps(vsx0, ws1), _mm256_fmadd_ps(vxm0, wsum1, b1)),
            );

            let vsx1 = _mm256_set1_ps(*q_scales.get_unchecked(r + 1));
            let vxm1 = _mm256_set1_ps(*q_mins.get_unchecked(r + 1));
            _mm256_storeu_ps(
                y_base.add((r + 1) * out_dim + o),
                _mm256_fmadd_ps(_mm256_cvtepi32_ps(a10), _mm256_mul_ps(vsx1, ws0), _mm256_fmadd_ps(vxm1, wsum0, b0)),
            );
            _mm256_storeu_ps(
                y_base.add((r + 1) * out_dim + o + 8),
                _mm256_fmadd_ps(_mm256_cvtepi32_ps(a11), _mm256_mul_ps(vsx1, ws1), _mm256_fmadd_ps(vxm1, wsum1, b1)),
            );

            let vsx2 = _mm256_set1_ps(*q_scales.get_unchecked(r + 2));
            let vxm2 = _mm256_set1_ps(*q_mins.get_unchecked(r + 2));
            _mm256_storeu_ps(
                y_base.add((r + 2) * out_dim + o),
                _mm256_fmadd_ps(_mm256_cvtepi32_ps(a20), _mm256_mul_ps(vsx2, ws0), _mm256_fmadd_ps(vxm2, wsum0, b0)),
            );
            _mm256_storeu_ps(
                y_base.add((r + 2) * out_dim + o + 8),
                _mm256_fmadd_ps(_mm256_cvtepi32_ps(a21), _mm256_mul_ps(vsx2, ws1), _mm256_fmadd_ps(vxm2, wsum1, b1)),
            );

            let vsx3 = _mm256_set1_ps(*q_scales.get_unchecked(r + 3));
            let vxm3 = _mm256_set1_ps(*q_mins.get_unchecked(r + 3));
            _mm256_storeu_ps(
                y_base.add((r + 3) * out_dim + o),
                _mm256_fmadd_ps(_mm256_cvtepi32_ps(a30), _mm256_mul_ps(vsx3, ws0), _mm256_fmadd_ps(vxm3, wsum0, b0)),
            );
            _mm256_storeu_ps(
                y_base.add((r + 3) * out_dim + o + 8),
                _mm256_fmadd_ps(_mm256_cvtepi32_ps(a31), _mm256_mul_ps(vsx3, ws1), _mm256_fmadd_ps(vxm3, wsum1, b1)),
            );

            r += 4;
        }
        while r + 2 <= rows {
            let mut a00 = _mm256_setzero_si256();
            let mut a01 = _mm256_setzero_si256();
            let mut a10 = _mm256_setzero_si256();
            let mut a11 = _mm256_setzero_si256();
            let qx0 = qx_base.add(r * k_pad);
            let qx1 = qx_base.add((r + 1) * k_pad);
            let mut wp = w_panel;
            for kg in 0..k_groups {
                let w0 = _mm256_loadu_si256(wp as *const __m256i);
                let w1 = _mm256_loadu_si256(wp.add(32) as *const __m256i);
                wp = wp.add(64);
                let ko = kg * 4;

                let x0 = _mm256_set1_epi32(std::ptr::read_unaligned(qx0.add(ko) as *const i32));
                a00 = _mm256_add_epi32(a00, _mm256_madd_epi16(_mm256_maddubs_epi16(x0, w0), ones16));
                a01 = _mm256_add_epi32(a01, _mm256_madd_epi16(_mm256_maddubs_epi16(x0, w1), ones16));

                let x1 = _mm256_set1_epi32(std::ptr::read_unaligned(qx1.add(ko) as *const i32));
                a10 = _mm256_add_epi32(a10, _mm256_madd_epi16(_mm256_maddubs_epi16(x1, w0), ones16));
                a11 = _mm256_add_epi32(a11, _mm256_madd_epi16(_mm256_maddubs_epi16(x1, w1), ones16));
            }
            let vsx0 = _mm256_set1_ps(*q_scales.get_unchecked(r));
            let vxm0 = _mm256_set1_ps(*q_mins.get_unchecked(r));
            _mm256_storeu_ps(
                y_base.add(r * out_dim + o),
                _mm256_fmadd_ps(_mm256_cvtepi32_ps(a00), _mm256_mul_ps(vsx0, ws0), _mm256_fmadd_ps(vxm0, wsum0, b0)),
            );
            _mm256_storeu_ps(
                y_base.add(r * out_dim + o + 8),
                _mm256_fmadd_ps(_mm256_cvtepi32_ps(a01), _mm256_mul_ps(vsx0, ws1), _mm256_fmadd_ps(vxm0, wsum1, b1)),
            );

            let vsx1 = _mm256_set1_ps(*q_scales.get_unchecked(r + 1));
            let vxm1 = _mm256_set1_ps(*q_mins.get_unchecked(r + 1));
            _mm256_storeu_ps(
                y_base.add((r + 1) * out_dim + o),
                _mm256_fmadd_ps(_mm256_cvtepi32_ps(a10), _mm256_mul_ps(vsx1, ws0), _mm256_fmadd_ps(vxm1, wsum0, b0)),
            );
            _mm256_storeu_ps(
                y_base.add((r + 1) * out_dim + o + 8),
                _mm256_fmadd_ps(_mm256_cvtepi32_ps(a11), _mm256_mul_ps(vsx1, ws1), _mm256_fmadd_ps(vxm1, wsum1, b1)),
            );
            r += 2;
        }
        if r < rows {
            let mut a00 = _mm256_setzero_si256();
            let mut a01 = _mm256_setzero_si256();
            let qx0 = qx_base.add(r * k_pad);
            let mut wp = w_panel;
            for kg in 0..k_groups {
                let w0 = _mm256_loadu_si256(wp as *const __m256i);
                let w1 = _mm256_loadu_si256(wp.add(32) as *const __m256i);
                wp = wp.add(64);
                let x0 = _mm256_set1_epi32(std::ptr::read_unaligned(qx0.add(kg * 4) as *const i32));
                a00 = _mm256_add_epi32(a00, _mm256_madd_epi16(_mm256_maddubs_epi16(x0, w0), ones16));
                a01 = _mm256_add_epi32(a01, _mm256_madd_epi16(_mm256_maddubs_epi16(x0, w1), ones16));
            }
            let vsx0 = _mm256_set1_ps(*q_scales.get_unchecked(r));
            let vxm0 = _mm256_set1_ps(*q_mins.get_unchecked(r));
            _mm256_storeu_ps(
                y_base.add(r * out_dim + o),
                _mm256_fmadd_ps(_mm256_cvtepi32_ps(a00), _mm256_mul_ps(vsx0, ws0), _mm256_fmadd_ps(vxm0, wsum0, b0)),
            );
            _mm256_storeu_ps(
                y_base.add(r * out_dim + o + 8),
                _mm256_fmadd_ps(_mm256_cvtepi32_ps(a01), _mm256_mul_ps(vsx0, ws1), _mm256_fmadd_ps(vxm0, wsum1, b1)),
            );
        }
        o += 16;
    }

    if o < o8 {
        let w_panel = w_base.add(o * k_pad);
        let ws0 = _mm256_loadu_ps(ws_ptr.add(o));
        let wsum0 = _mm256_loadu_ps(wsum_ptr.add(o));
        let b0 = _mm256_loadu_ps(b_ptr.add(o));
        for r in 0..rows {
            let mut a0 = _mm256_setzero_si256();
            let qx0 = qx_base.add(r * k_pad);
            let mut wp = w_panel;
            for kg in 0..k_groups {
                let w0 = _mm256_loadu_si256(wp as *const __m256i);
                wp = wp.add(32);
                let x0 = _mm256_set1_epi32(std::ptr::read_unaligned(qx0.add(kg * 4) as *const i32));
                a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_maddubs_epi16(x0, w0), ones16));
            }
            let vsx0 = _mm256_set1_ps(*q_scales.get_unchecked(r));
            let vxm0 = _mm256_set1_ps(*q_mins.get_unchecked(r));
            _mm256_storeu_ps(
                y_base.add(r * out_dim + o),
                _mm256_fmadd_ps(_mm256_cvtepi32_ps(a0), _mm256_mul_ps(vsx0, ws0), _mm256_fmadd_ps(vxm0, wsum0, b0)),
            );
        }
        o += 8;
    }

    while o < out_dim {
        let w_row = w_base.add(o * k_pad);
        let ws = *ws_ptr.add(o);
        let wsum = *wsum_ptr.add(o);
        let b = *b_ptr.add(o);
        for r in 0..rows {
            let qx0 = qx_base.add(r * k_pad);
            let mut acc = 0i32;
            for k in 0..in_dim {
                acc += (*qx0.add(k) as i32) * (*w_row.add(k) as i32);
            }
            let sx = *q_scales.get_unchecked(r);
            let xm = *q_mins.get_unchecked(r);
            *y_base.add(r * out_dim + o) = (acc as f32) * (sx * ws) + (xm * wsum + b);
        }
        o += 1;
    }
}
