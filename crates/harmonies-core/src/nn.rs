use crate::action::NUM_ACTIONS;
use crate::geometry::{HEX_COUNT, MAX_HEXES, NEIGHBORS, NO_HEX};
use crate::obs::{
    ObsV1, OBS_CARD_DIM, OBS_CARD_DIM_V1, OBS_CARD_SLOTS, OBS_CARD_VOCAB, OBS_GLOBAL_DIM,
    OBS_HEX_COUNT, OBS_HEX_DIM, OBS_HEX_DIM_V1, OBS_HOLE_COUNT, OBS_HOLE_DIM, OBS_MODE_DIM,
    OBS_OPP_ACTIVE_CARDS, OBS_OPP_COUNT, OBS_OPP_DIM, OBS_VERSION_V1, OBS_VERSION_V2,
};
use crate::state::{Rng, MAX_PLAYERS};

pub const HRM1_MAGIC: [u8; 4] = *b"HRM1";
pub const HRM1_VERSION_V1: u32 = 1;
pub const HRM1_VERSION_V2: u32 = 2;
pub const HRM1_VERSION: u32 = HRM1_VERSION_V2;
pub const HRM1_QUANT_F16: u32 = 0;
pub const HRM1_HEADER_BYTES: usize = 64;

pub const FILM_HID: usize = 32;
pub const TRUNK_RES_BLOCKS: usize = 2;
pub const ENTITY_TOKENS: usize = OBS_CARD_SLOTS + OBS_HOLE_COUNT + OBS_OPP_COUNT; // 22
pub const SCORE_PMF_BINS: usize = 40;
pub const SCORE_PMF_MIN: f32 = 20.0;
pub const SCORE_PMF_STEP: f32 = 5.0;

const LN_EPS: f32 = 1e-5;
const MASKED_LOGIT: f32 = -1.0e9;

// ============================================================================
// IEEE-754 f16 Codec & IEEE 802.3 CRC-32 (Zero Dependencies)
// ============================================================================

/// Converts IEEE-754 binary16 bits to `f32`.
#[inline]
pub fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let frac = (bits & 0x03FF) as u32;

    let f32_bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut m = frac;
            let mut e: i32 = -14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            let exp32 = ((e + 127) as u32) << 23;
            sign | exp32 | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (frac << 13)
    } else {
        let exp32 = (exp + 112) << 23;
        sign | exp32 | (frac << 13)
    };
    f32::from_bits(f32_bits)
}

/// Converts `f32` to IEEE-754 binary16 bits (round-to-nearest-even).
#[inline]
pub fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;

    if exp == 255 {
        if frac != 0 {
            return sign | 0x7E00 | ((frac >> 13) as u16);
        }
        return sign | 0x7C00;
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7C00;
    }
    if unbiased < -24 {
        return sign;
    }
    if unbiased < -14 {
        let shift = (-14 - unbiased) as u32;
        let mant = 0x0080_0000 | frac;
        let half = 1u32 << (shift + 12);
        let round_up = (mant & ((1u32 << (shift + 13)) - 1)) > half
            || ((mant & ((1u32 << (shift + 13)) - 1)) == half && ((mant >> (shift + 13)) & 1) != 0);
        let mut sub = (mant >> (shift + 13)) as u16;
        if round_up {
            sub += 1;
        }
        return sign | sub;
    }

    let mut exp16 = (unbiased + 15) as u16;
    let mut frac16 = (frac >> 13) as u16;
    let rem = frac & 0x1FFF;
    if rem > 0x1000 || (rem == 0x1000 && (frac16 & 1) != 0) {
        frac16 += 1;
        if frac16 == 0x0400 {
            frac16 = 0;
            exp16 += 1;
            if exp16 >= 31 {
                return sign | 0x7C00;
            }
        }
    }
    sign | (exp16 << 10) | frac16
}

const CRC32_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            c = if (c & 1) != 0 {
                0xEDB8_8320 ^ (c >> 1)
            } else {
                c >> 1
            };
            k += 1;
        }
        table[i] = c;
        i += 1;
    }
    table
};

/// Standard IEEE 802.3 CRC-32 matching Python `zlib.crc32(data) & 0xFFFFFFFF`.
#[inline]
pub fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc = CRC32_TABLE[((crc ^ b as u32) & 0xFF) as usize] ^ (crc >> 8);
    }
    !crc
}

// ============================================================================
// HRM1 Architecture Config & Parameter Accounting
// ============================================================================

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct Hrm1Config {
    pub d_hex: usize,
    pub hex_blocks: usize,
    pub d_card: usize,
    pub attn_layers: usize,
    pub attn_heads: usize,
    pub d_trunk: usize,
    pub d_v: usize,
}

impl Default for Hrm1Config {
    fn default() -> Self {
        Self::base()
    }
}

impl Hrm1Config {
    pub const fn base() -> Self {
        Self {
            d_hex: 96,
            hex_blocks: 6,
            d_card: 64,
            attn_layers: 2,
            attn_heads: 4,
            d_trunk: 256,
            d_v: 64,
        }
    }

    pub const fn medium() -> Self {
        Self {
            d_hex: 128,
            hex_blocks: 8,
            d_card: 96,
            attn_layers: 2,
            attn_heads: 4,
            d_trunk: 320,
            d_v: 96,
        }
    }

    pub const fn large() -> Self {
        Self {
            d_hex: 192,
            hex_blocks: 10,
            d_card: 128,
            attn_layers: 3,
            attn_heads: 8,
            d_trunk: 512,
            d_v: 128,
        }
    }

    pub const fn xlarge() -> Self {
        Self {
            d_hex: 256,
            hex_blocks: 12,
            d_card: 160,
            attn_layers: 4,
            attn_heads: 8,
            d_trunk: 640,
            d_v: 160,
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        self.validate_for_version(HRM1_VERSION)
    }

    pub fn validate_for_version(&self, version: u32) -> Result<(), String> {
        for (name, val) in [
            ("d_hex", self.d_hex),
            ("d_card", self.d_card),
            ("d_trunk", self.d_trunk),
            ("d_v", self.d_v),
        ] {
            if val == 0 || val % 4 != 0 {
                return Err(format!("HRM1 {name} must be a positive multiple of 4 (got {val})"));
            }
        }
        if self.hex_blocks == 0 || self.hex_blocks > 64 {
            return Err(format!("HRM1 hex_blocks out of range (got {})", self.hex_blocks));
        }
        if self.attn_layers == 0 || self.attn_layers > 32 {
            return Err(format!("HRM1 attn_layers out of range (got {})", self.attn_layers));
        }
        if self.attn_heads == 0 || self.d_card % self.attn_heads != 0 {
            return Err(format!(
                "HRM1 d_card ({}) must be divisible by attn_heads ({})",
                self.d_card, self.attn_heads
            ));
        }
        if version >= HRM1_VERSION_V2 && self.d_hex % self.attn_heads != 0 {
            return Err(format!(
                "HRM1 v2 d_hex ({}) must be divisible by attn_heads ({})",
                self.d_hex, self.attn_heads
            ));
        }
        Ok(())
    }

    #[inline]
    pub const fn d_head(&self) -> usize {
        self.d_card / self.attn_heads
    }

    #[inline]
    pub const fn d_head_hex(&self) -> usize {
        self.d_hex / self.attn_heads
    }

    #[inline]
    pub const fn trunk_in_dim(&self) -> usize {
        2 * self.d_hex + 4 * self.d_card + OBS_GLOBAL_DIM
    }

    /// Exact inference parameter count serialized in the `HRM1` binary payload (current version).
    pub fn expected_param_count(&self) -> Result<usize, String> {
        self.expected_param_count_for_version(HRM1_VERSION)
    }

    /// Exact inference parameter count serialized for a specific `HRM1` format version (`1` or `2`).
    pub fn expected_param_count_for_version(&self, version: u32) -> Result<usize, String> {
        if version != HRM1_VERSION_V1 && version != HRM1_VERSION_V2 {
            return Err(format!("unsupported HRM1 version {version}"));
        }
        self.validate_for_version(version)?;
        let dh = self.d_hex;
        let dc = self.d_card;
        let dt = self.d_trunk;
        let dv = self.d_v;
        let obs_hex_dim = if version == HRM1_VERSION_V1 {
            OBS_HEX_DIM_V1
        } else {
            OBS_HEX_DIM
        };
        let obs_card_dim = if version == HRM1_VERSION_V1 {
            OBS_CARD_DIM_V1
        } else {
            OBS_CARD_DIM
        };
        let lin = |i: usize, o: usize| i * o + o;
        let ln = |d: usize| 2 * d;

        let p_film = lin(OBS_MODE_DIM, FILM_HID)
            + lin(FILM_HID, 2 * dh)
            + lin(FILM_HID, 2 * dt);

        let p_hex_blk = ln(dh) + 7 * dh + lin(2 * dh, dh) + lin(3 * dh, dh) + lin(dh, dh);
        let p_hex = lin(obs_hex_dim, dh) + self.hex_blocks * p_hex_blk + ln(dh);

        let p_card_emb = OBS_CARD_VOCAB * dc;

        let p_card_tok = lin(dc + obs_card_dim, dc) + ln(dc) + lin(dc, dc) + ln(dc) + OBS_CARD_SLOTS * dc;
        let p_hole_tok = lin(OBS_HOLE_DIM, dc) + ln(dc) + lin(dc, dc) + ln(dc) + OBS_HOLE_COUNT * dc;
        let p_opp_tok = lin(dc + OBS_OPP_DIM, dc) + ln(dc) + lin(dc, dc) + ln(dc);

        let p_cross = ln(dc)
            + ln(dh)
            + lin(dc, dc)
            + lin(dh, 2 * dc)
            + lin(dc, dc)
            + ln(dc)
            + lin(dc, 2 * dc)
            + lin(2 * dc, dc);

        let p_self_layer = ln(dc)
            + lin(dc, 3 * dc)
            + lin(dc, dc)
            + ln(dc)
            + lin(dc, 2 * dc)
            + lin(2 * dc, dc);
        let p_self = self.attn_layers * p_self_layer;

        let p_rev_cross = if version >= HRM1_VERSION_V2 {
            ln(dh)
                + ln(dc)
                + lin(dh, dh)
                + lin(dc, 2 * dh)
                + lin(dh, dh)
                + ln(dh)
                + lin(dh, 2 * dh)
                + lin(2 * dh, dh)
        } else {
            0
        };

        let p_trunk_blk = ln(dt) + lin(dt, dt) + lin(dt, dt);
        let p_trunk = lin(self.trunk_in_dim(), dt)
            + ln(dt)
            + TRUNK_RES_BLOCKS * p_trunk_blk
            + ln(dt);

        let p_pol = 4 * lin(dc + dt, 1)
            + lin(dh, dh)
            + lin(dt, dh)
            + lin(dh, 6)
            + lin(dc, dv)
            + lin(dh, dv)
            + 1
            + lin(dc + dt, 1)
            + lin(dt, 1)
            + lin(dc + dt, 1);

        let p_val_head = lin(dc, dv) + lin(dt, dv) + lin(dv, 1) + lin(dv, SCORE_PMF_BINS);
        let p_val = lin(dt, dc) + 2 * p_val_head;

        Ok(p_film
            + p_hex
            + p_card_emb
            + p_card_tok
            + p_hole_tok
            + p_opp_tok
            + p_cross
            + p_self
            + p_rev_cross
            + p_trunk
            + p_pol
            + p_val)
    }
}

// ============================================================================
// Core Primitives (Linear, LayerNorm, SiLU)
// ============================================================================

#[inline]
fn detect_avx2_fma() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        crate::nn_simd::has_avx2_fma()
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
#[allow(unsafe_code)]
fn silu_inplace(buf: &mut [f32], avx2: bool) {
    #[cfg(target_arch = "x86_64")]
    if avx2 {
        unsafe { crate::nn_simd::silu_inplace_avx2(buf) };
        return;
    }
    let _ = avx2;
    for v in buf.iter_mut() {
        *v = silu(*v);
    }
}

#[inline]
#[allow(unsafe_code)]
fn add_bias_silu_inplace(buf: &mut [f32], bias: &[f32], avx2: bool) {
    debug_assert_eq!(buf.len(), bias.len());
    #[cfg(target_arch = "x86_64")]
    if avx2 {
        unsafe { crate::nn_simd::add_bias_silu_inplace_avx2(buf, bias) };
        return;
    }
    let _ = avx2;
    for c in 0..buf.len() {
        buf[c] = silu(buf[c] + bias[c]);
    }
}

#[inline]
#[allow(unsafe_code)]
fn add_inplace(dst: &mut [f32], src: &[f32], avx2: bool) {
    debug_assert_eq!(dst.len(), src.len());
    #[cfg(target_arch = "x86_64")]
    if avx2 {
        unsafe { crate::nn_simd::add_inplace_avx2(dst, src) };
        return;
    }
    let _ = avx2;
    for i in 0..dst.len() {
        dst[i] += src[i];
    }
}

#[inline]
#[allow(unsafe_code)]
fn dot_slice(a: &[f32], b: &[f32], avx2: bool) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "x86_64")]
    if avx2 {
        return unsafe { crate::nn_simd::dot_avx2(a, b) };
    }
    let _ = avx2;
    let mut dot = 0.0f32;
    for i in 0..a.len() {
        dot += a[i] * b[i];
    }
    dot
}

#[inline]
#[allow(unsafe_code)]
fn softmax_inplace(scores: &mut [f32], avx2: bool) {
    #[cfg(target_arch = "x86_64")]
    if avx2 {
        unsafe { crate::nn_simd::softmax_inplace_avx2(scores) };
        return;
    }
    let _ = avx2;
    if scores.is_empty() {
        return;
    }
    let mut max_s = f32::NEG_INFINITY;
    for &v in scores.iter() {
        if v > max_s {
            max_s = v;
        }
    }
    let mut sum_exp = 0.0f32;
    for v in scores.iter_mut() {
        let e = (*v - max_s).exp();
        *v = e;
        sum_exp += e;
    }
    let inv = 1.0f32 / sum_exp;
    for v in scores.iter_mut() {
        *v *= inv;
    }
}

#[inline]
#[allow(unsafe_code)]
fn axpy_slice(dst: &mut [f32], src: &[f32], alpha: f32, avx2: bool) {
    debug_assert_eq!(dst.len(), src.len());
    #[cfg(target_arch = "x86_64")]
    if avx2 {
        unsafe { crate::nn_simd::axpy_avx2(dst, src, alpha) };
        return;
    }
    let _ = avx2;
    for i in 0..dst.len() {
        dst[i] += alpha * src[i];
    }
}

#[inline]
#[allow(unsafe_code)]
fn hex_dw_accum(nbsum: &mut [f32], dw: &mut [f32], y_nb: &[f32], dw_w: &[f32], avx2: bool) {
    #[cfg(target_arch = "x86_64")]
    if avx2 {
        unsafe { crate::nn_simd::hex_dw_accum_avx2(nbsum, dw, y_nb, dw_w) };
        return;
    }
    let _ = avx2;
    for c in 0..nbsum.len() {
        nbsum[c] += y_nb[c];
        dw[c] += dw_w[c] * y_nb[c];
    }
}

/// Packs row-major `[out_dim, in_dim]` weights into contiguous `NR=16` / `NR=8` column panels
/// with any remaining `out_dim % 8` rows kept row-major. Total length is unchanged (`out_dim * in_dim`).
fn pack_linear_weights(row_major: &[f32], in_dim: usize, out_dim: usize) -> Vec<f32> {
    debug_assert_eq!(row_major.len(), out_dim * in_dim);
    let o16 = out_dim & !15;
    let o8 = out_dim & !7;
    if o8 == 0 {
        return row_major.to_vec();
    }
    let mut packed = vec![0.0f32; out_dim * in_dim];
    let mut o = 0usize;
    while o < o16 {
        let base = o * in_dim;
        for k in 0..in_dim {
            let dst = base + k * 16;
            for j in 0..16 {
                packed[dst + j] = row_major[(o + j) * in_dim + k];
            }
        }
        o += 16;
    }
    if o < o8 {
        let base = o * in_dim;
        for k in 0..in_dim {
            let dst = base + k * 8;
            for j in 0..8 {
                packed[dst + j] = row_major[(o + j) * in_dim + k];
            }
        }
        o += 8;
    }
    if o < out_dim {
        let tail = o * in_dim;
        packed[tail..].copy_from_slice(&row_major[tail..]);
    }
    packed
}

fn unpack_linear_weights(packed: &[f32], in_dim: usize, out_dim: usize) -> Vec<f32> {
    debug_assert_eq!(packed.len(), out_dim * in_dim);
    let o16 = out_dim & !15;
    let o8 = out_dim & !7;
    if o8 == 0 {
        return packed.to_vec();
    }
    let mut row_major = vec![0.0f32; out_dim * in_dim];
    let mut o = 0usize;
    while o < o16 {
        let base = o * in_dim;
        for k in 0..in_dim {
            let src = base + k * 16;
            for j in 0..16 {
                row_major[(o + j) * in_dim + k] = packed[src + j];
            }
        }
        o += 16;
    }
    if o < o8 {
        let base = o * in_dim;
        for k in 0..in_dim {
            let src = base + k * 8;
            for j in 0..8 {
                row_major[(o + j) * in_dim + k] = packed[src + j];
            }
        }
        o += 8;
    }
    if o < out_dim {
        let tail = o * in_dim;
        row_major[tail..].copy_from_slice(&packed[tail..]);
    }
    row_major
}

#[inline]
fn next_uniform_sym(rng: &mut Rng) -> f32 {
    let u = ((rng.next_u64() >> 40) as f32) * (1.0 / ((1u32 << 24) as f32));
    u * 2.0 - 1.0
}

#[derive(Clone, Debug)]
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
struct QLinearWeights {
    k_pad: usize,
    /// Packed `i8` weights in `[N/16, k_pad/4, 2, 8, 4]` panels (+ `NR=8` + scalar tail).
    q_weight: Vec<i8>,
    /// Per-output-channel symmetric scale `max(|w_o|) / 127.0`.
    w_scale: Vec<f32>,
    /// Precomputed `sum_k(q_weight[o, k]) * w_scale[o]` for exact `x_min` zero-point correction.
    w_sum_scaled: Vec<f32>,
}

impl QLinearWeights {
    fn from_packed_f32(packed_f32: &[f32], in_dim: usize, out_dim: usize) -> Self {
        let row_major = unpack_linear_weights(packed_f32, in_dim, out_dim);
        let k_pad = (in_dim + 3) & !3;
        let k_groups = k_pad / 4;
        let mut q_row_major = vec![0i8; out_dim * k_pad];
        let mut w_scale = vec![0.0f32; out_dim];
        let mut w_sum_scaled = vec![0.0f32; out_dim];

        for o in 0..out_dim {
            let row = &row_major[o * in_dim..(o + 1) * in_dim];
            let mut max_abs = 0.0f32;
            for &v in row {
                let a = v.abs();
                if a > max_abs {
                    max_abs = a;
                }
            }
            let scale = (max_abs / 127.0f32).max(1e-8);
            let inv_scale = 1.0f32 / scale;
            w_scale[o] = scale;
            let dst = &mut q_row_major[o * k_pad..(o + 1) * k_pad];
            let mut sum_q = 0i32;
            for k in 0..in_dim {
                let q = (row[k] * inv_scale).round().clamp(-127.0, 127.0) as i8;
                dst[k] = q;
                sum_q += q as i32;
            }
            w_sum_scaled[o] = (sum_q as f32) * scale;
        }

        // Pack into [N/16, k_groups, 2, 8, 4] + [NR=8] + scalar tail
        let mut q_weight = vec![0i8; out_dim * k_pad];
        let o16 = out_dim & !15;
        let o8 = out_dim & !7;
        let mut o = 0usize;
        while o < o16 {
            let panel = o * k_pad;
            for kg in 0..k_groups {
                let dst = panel + kg * 64;
                for j in 0..8 {
                    let src = (o + j) * k_pad + kg * 4;
                    for t in 0..4 {
                        q_weight[dst + j * 4 + t] = q_row_major[src + t];
                    }
                }
                for j in 0..8 {
                    let src = (o + 8 + j) * k_pad + kg * 4;
                    for t in 0..4 {
                        q_weight[dst + 32 + j * 4 + t] = q_row_major[src + t];
                    }
                }
            }
            o += 16;
        }
        if o < o8 {
            let panel = o * k_pad;
            for kg in 0..k_groups {
                let dst = panel + kg * 32;
                for j in 0..8 {
                    let src = (o + j) * k_pad + kg * 4;
                    for t in 0..4 {
                        q_weight[dst + j * 4 + t] = q_row_major[src + t];
                    }
                }
            }
            o += 8;
        }
        while o < out_dim {
            let off = o * k_pad;
            q_weight[off..off + k_pad].copy_from_slice(&q_row_major[off..off + k_pad]);
            o += 1;
        }

        Self {
            k_pad,
            q_weight,
            w_scale,
            w_sum_scaled,
        }
    }
}

#[derive(Clone, Debug)]
struct Linear {
    in_dim: usize,
    out_dim: usize,
    weight: Vec<f32>,
    bias: Vec<f32>,
    q: Option<QLinearWeights>,
}

impl Linear {
    fn init_xavier(rng: &mut Rng, in_dim: usize, out_dim: usize) -> Self {
        let limit = (6.0f32 / ((in_dim + out_dim) as f32)).sqrt();
        let mut raw = Vec::with_capacity(out_dim * in_dim);
        for _ in 0..(out_dim * in_dim) {
            raw.push(next_uniform_sym(rng) * limit);
        }
        let weight = pack_linear_weights(&raw, in_dim, out_dim);
        let bias = vec![0.0f32; out_dim];
        Self {
            in_dim,
            out_dim,
            weight,
            bias,
            q: None,
        }
    }

    fn read_from(reader: &mut F16Reader<'_>, in_dim: usize, out_dim: usize) -> Result<Self, String> {
        let raw = reader.read_vec(out_dim * in_dim)?;
        let weight = pack_linear_weights(&raw, in_dim, out_dim);
        let bias = reader.read_vec(out_dim)?;
        Ok(Self {
            in_dim,
            out_dim,
            weight,
            bias,
            q: None,
        })
    }

    fn ensure_quantized(&mut self) {
        if self.q.is_none() {
            self.q = Some(QLinearWeights::from_packed_f32(
                &self.weight,
                self.in_dim,
                self.out_dim,
            ));
        }
    }

    #[inline]
    #[allow(unsafe_code)]
    fn forward_one_maybe_q8(
        &self,
        input: &[f32],
        output: &mut [f32],
        avx2: bool,
        int8: bool,
        q_x: &mut [u8],
    ) {
        #[cfg(target_arch = "x86_64")]
        if int8 && avx2 {
            if let Some(q) = &self.q {
                unsafe {
                    crate::nn_simd::linear_q8_forward_one_avx2(
                        &q.q_weight,
                        &q.w_scale,
                        &q.w_sum_scaled,
                        &self.bias,
                        self.in_dim,
                        self.out_dim,
                        q.k_pad,
                        input,
                        output,
                        q_x,
                    );
                }
                return;
            }
        }
        let _ = (int8, q_x);
        self.forward_one(input, output, avx2);
    }

    #[inline]
    #[allow(unsafe_code, clippy::too_many_arguments)]
    fn forward_rows_maybe_q8(
        &self,
        inputs: &[f32],
        outputs: &mut [f32],
        rows: usize,
        avx2: bool,
        int8: bool,
        q_x: &mut [u8],
        q_scales: &mut [f32],
        q_mins: &mut [f32],
    ) {
        #[cfg(target_arch = "x86_64")]
        if int8 && avx2 {
            if let Some(q) = &self.q {
                unsafe {
                    crate::nn_simd::linear_q8_forward_rows_avx2(
                        &q.q_weight,
                        &q.w_scale,
                        &q.w_sum_scaled,
                        &self.bias,
                        self.in_dim,
                        self.out_dim,
                        q.k_pad,
                        inputs,
                        outputs,
                        rows,
                        q_x,
                        q_scales,
                        q_mins,
                    );
                }
                return;
            }
        }
        let _ = (int8, q_x, q_scales, q_mins);
        self.forward_rows(inputs, outputs, rows, avx2);
    }

    fn write_to(&self, out: &mut Vec<u8>) {
        let row_major = unpack_linear_weights(&self.weight, self.in_dim, self.out_dim);
        write_f16_slice(&row_major, out);
        write_f16_slice(&self.bias, out);
    }

    #[inline]
    #[allow(unsafe_code)]
    fn forward_one(&self, input: &[f32], output: &mut [f32], avx2: bool) {
        debug_assert_eq!(input.len(), self.in_dim);
        debug_assert_eq!(output.len(), self.out_dim);
        #[cfg(target_arch = "x86_64")]
        if avx2 {
            unsafe {
                crate::nn_simd::linear_forward_one_avx2(
                    &self.weight,
                    &self.bias,
                    self.in_dim,
                    self.out_dim,
                    input,
                    output,
                );
            }
            return;
        }
        let _ = avx2;
        let in_dim = self.in_dim;
        let out_dim = self.out_dim;
        let o16 = out_dim & !15;
        let o8 = out_dim & !7;

        let mut o = 0usize;
        while o < o16 {
            let mut acc = [0.0f32; 16];
            acc.copy_from_slice(&self.bias[o..o + 16]);
            let panel = &self.weight[o * in_dim..(o + 16) * in_dim];
            for k in 0..in_dim {
                let x = input[k];
                let w = &panel[k * 16..k * 16 + 16];
                for j in 0..16 {
                    acc[j] += w[j] * x;
                }
            }
            output[o..o + 16].copy_from_slice(&acc);
            o += 16;
        }
        if o < o8 {
            let mut acc = [0.0f32; 8];
            acc.copy_from_slice(&self.bias[o..o + 8]);
            let panel = &self.weight[o * in_dim..(o + 8) * in_dim];
            for k in 0..in_dim {
                let x = input[k];
                let w = &panel[k * 8..k * 8 + 8];
                for j in 0..8 {
                    acc[j] += w[j] * x;
                }
            }
            output[o..o + 8].copy_from_slice(&acc);
            o += 8;
        }
        while o < out_dim {
            let row = &self.weight[o * in_dim..(o + 1) * in_dim];
            let mut acc = self.bias[o];
            for k in 0..in_dim {
                acc += row[k] * input[k];
            }
            output[o] = acc;
            o += 1;
        }
    }

    #[inline]
    #[allow(unsafe_code)]
    fn forward_rows(&self, inputs: &[f32], outputs: &mut [f32], rows: usize, avx2: bool) {
        debug_assert!(inputs.len() >= rows * self.in_dim);
        debug_assert!(outputs.len() >= rows * self.out_dim);
        #[cfg(target_arch = "x86_64")]
        if avx2 {
            unsafe {
                crate::nn_simd::linear_forward_rows_avx2(
                    &self.weight,
                    &self.bias,
                    self.in_dim,
                    self.out_dim,
                    inputs,
                    outputs,
                    rows,
                );
            }
            return;
        }
        let _ = avx2;
        let in_dim = self.in_dim;
        let out_dim = self.out_dim;
        let o16 = out_dim & !15;
        let o8 = out_dim & !7;
        let r2 = rows & !1;

        let mut o = 0usize;
        while o < o16 {
            let panel = &self.weight[o * in_dim..(o + 16) * in_dim];
            let b = &self.bias[o..o + 16];
            let mut r = 0usize;
            while r < r2 {
                let x0 = &inputs[r * in_dim..(r + 1) * in_dim];
                let x1 = &inputs[(r + 1) * in_dim..(r + 2) * in_dim];
                let mut a0 = [0.0f32; 16];
                let mut a1 = [0.0f32; 16];
                a0.copy_from_slice(b);
                a1.copy_from_slice(b);
                for k in 0..in_dim {
                    let v0 = x0[k];
                    let v1 = x1[k];
                    let w = &panel[k * 16..k * 16 + 16];
                    for j in 0..16 {
                        a0[j] += w[j] * v0;
                        a1[j] += w[j] * v1;
                    }
                }
                outputs[r * out_dim + o..r * out_dim + o + 16].copy_from_slice(&a0);
                outputs[(r + 1) * out_dim + o..(r + 1) * out_dim + o + 16].copy_from_slice(&a1);
                r += 2;
            }
            if r < rows {
                let x0 = &inputs[r * in_dim..(r + 1) * in_dim];
                let mut a0 = [0.0f32; 16];
                a0.copy_from_slice(b);
                for k in 0..in_dim {
                    let v0 = x0[k];
                    let w = &panel[k * 16..k * 16 + 16];
                    for j in 0..16 {
                        a0[j] += w[j] * v0;
                    }
                }
                outputs[r * out_dim + o..r * out_dim + o + 16].copy_from_slice(&a0);
            }
            o += 16;
        }
        if o < o8 {
            let panel = &self.weight[o * in_dim..(o + 8) * in_dim];
            let b = &self.bias[o..o + 8];
            for r in 0..rows {
                let x0 = &inputs[r * in_dim..(r + 1) * in_dim];
                let mut a0 = [0.0f32; 8];
                a0.copy_from_slice(b);
                for k in 0..in_dim {
                    let v0 = x0[k];
                    let w = &panel[k * 8..k * 8 + 8];
                    for j in 0..8 {
                        a0[j] += w[j] * v0;
                    }
                }
                outputs[r * out_dim + o..r * out_dim + o + 8].copy_from_slice(&a0);
            }
            o += 8;
        }
        while o < out_dim {
            let row = &self.weight[o * in_dim..(o + 1) * in_dim];
            let bias = self.bias[o];
            for r in 0..rows {
                let xr = &inputs[r * in_dim..(r + 1) * in_dim];
                let mut acc = bias;
                for k in 0..in_dim {
                    acc += row[k] * xr[k];
                }
                outputs[r * out_dim + o] = acc;
            }
            o += 1;
        }
    }

    #[inline]
    fn forward_scalar(&self, input: &[f32], avx2: bool) -> f32 {
        debug_assert_eq!(self.out_dim, 1);
        debug_assert_eq!(input.len(), self.in_dim);
        self.bias[0] + dot_slice(&self.weight, input, avx2)
    }

    /// Dot product of a 1-output Linear against concatenated `[a, b]` without copying.
    #[inline]
    fn forward_scalar_concat(&self, a: &[f32], b: &[f32], avx2: bool) -> f32 {
        debug_assert_eq!(self.out_dim, 1);
        debug_assert_eq!(a.len() + b.len(), self.in_dim);
        self.bias[0]
            + dot_slice(&self.weight[..a.len()], a, avx2)
            + dot_slice(&self.weight[a.len()..], b, avx2)
    }
}

#[derive(Clone, Debug)]
struct LayerNorm {
    dim: usize,
    weight: Vec<f32>,
    bias: Vec<f32>,
}

impl LayerNorm {
    fn init_ones(dim: usize) -> Self {
        Self {
            dim,
            weight: vec![1.0f32; dim],
            bias: vec![0.0f32; dim],
        }
    }

    fn read_from(reader: &mut F16Reader<'_>, dim: usize) -> Result<Self, String> {
        let weight = reader.read_vec(dim)?;
        let bias = reader.read_vec(dim)?;
        Ok(Self { dim, weight, bias })
    }

    fn write_to(&self, out: &mut Vec<u8>) {
        write_f16_slice(&self.weight, out);
        write_f16_slice(&self.bias, out);
    }

    #[inline]
    #[allow(unsafe_code)]
    fn forward_one(&self, input: &[f32], output: &mut [f32], avx2: bool) {
        debug_assert_eq!(input.len(), self.dim);
        debug_assert_eq!(output.len(), self.dim);
        #[cfg(target_arch = "x86_64")]
        if avx2 {
            unsafe {
                crate::nn_simd::layernorm_avx2(input, &self.weight, &self.bias, output, LN_EPS);
            }
            return;
        }
        let _ = avx2;
        let inv_n = 1.0f32 / (self.dim as f32);
        let mut sum = 0.0f32;
        for &v in input {
            sum += v;
        }
        let mean = sum * inv_n;
        let mut var_sum = 0.0f32;
        for &v in input {
            let d = v - mean;
            var_sum += d * d;
        }
        let inv_std = 1.0f32 / (var_sum * inv_n + LN_EPS).sqrt();
        for i in 0..self.dim {
            output[i] = (input[i] - mean) * inv_std * self.weight[i] + self.bias[i];
        }
    }

    #[inline]
    #[allow(unsafe_code)]
    fn forward_inplace(&self, buf: &mut [f32], avx2: bool) {
        debug_assert_eq!(buf.len(), self.dim);
        #[cfg(target_arch = "x86_64")]
        if avx2 {
            unsafe {
                crate::nn_simd::layernorm_inplace_avx2(buf, &self.weight, &self.bias, LN_EPS);
            }
            return;
        }
        let _ = avx2;
        let inv_n = 1.0f32 / (self.dim as f32);
        let mut sum = 0.0f32;
        for &v in buf.iter() {
            sum += v;
        }
        let mean = sum * inv_n;
        let mut var_sum = 0.0f32;
        for &v in buf.iter() {
            let d = v - mean;
            var_sum += d * d;
        }
        let inv_std = 1.0f32 / (var_sum * inv_n + LN_EPS).sqrt();
        for i in 0..self.dim {
            buf[i] = (buf[i] - mean) * inv_std * self.weight[i] + self.bias[i];
        }
    }
}

struct F16Reader<'a> {
    bytes: &'a [u8],
    offset: usize,
}

impl<'a> F16Reader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, offset: 0 }
    }

    fn read_vec(&mut self, len: usize) -> Result<Vec<f32>, String> {
        let need = len * 2;
        if self.offset + need > self.bytes.len() {
            return Err(format!(
                "HRM1 payload truncated at byte {} (need {} bytes, have {})",
                self.offset,
                need,
                self.bytes.len() - self.offset
            ));
        }
        let mut v = Vec::with_capacity(len);
        let slice = &self.bytes[self.offset..self.offset + need];
        for chunk in slice.chunks_exact(2) {
            let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
            v.push(f16_bits_to_f32(bits));
        }
        self.offset += need;
        Ok(v)
    }

    fn remaining(&self) -> usize {
        self.bytes.len() - self.offset
    }
}

fn write_f16_slice(src: &[f32], out: &mut Vec<u8>) {
    for &v in src {
        out.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
    }
}

// ============================================================================
// Network Blocks
// ============================================================================

#[derive(Clone, Debug)]
struct HexResBlock {
    ln: LayerNorm,
    /// `[7, d_hex]` directional depthwise weights: `0` = center, `1..=6` = neighbors `0..6`.
    dw_w: Vec<f32>,
    gp_proj: Linear,
    pw1: Linear,
    pw2: Linear,
}

#[derive(Clone, Debug)]
struct CrossAttnBlock {
    q_ln: LayerNorm,
    kv_ln: LayerNorm,
    q_proj: Linear,
    kv_proj: Linear,
    out_proj: Linear,
    ffn_ln: LayerNorm,
    ffn1: Linear,
    ffn2: Linear,
}

#[derive(Clone, Debug)]
struct ReverseCrossAttnBlock {
    q_ln: LayerNorm,
    kv_ln: LayerNorm,
    q_proj: Linear,
    kv_proj: Linear,
    out_proj: Linear,
    ffn_ln: LayerNorm,
    ffn1: Linear,
    ffn2: Linear,
}

#[derive(Clone, Debug)]
struct SelfAttnLayer {
    ln1: LayerNorm,
    qkv_proj: Linear,
    out_proj: Linear,
    ln2: LayerNorm,
    ffn1: Linear,
    ffn2: Linear,
}

#[derive(Clone, Debug)]
struct TrunkResBlock {
    ln: LayerNorm,
    fc1: Linear,
    fc2: Linear,
}

#[derive(Clone, Debug)]
struct ValueHead {
    seat_proj: Linear,
    glob_proj: Linear,
    win_out: Linear,
    pmf_out: Linear,
}

// ============================================================================
// Caller-Owned Zero-Allocation Scratch & Output
// ============================================================================

#[derive(Clone, Debug)]
pub struct NnOutput {
    pub policy_logits: [f32; NUM_ACTIONS],
    pub v_dec_win: [f32; MAX_PLAYERS],
    pub pmf_dec: [[f32; SCORE_PMF_BINS]; MAX_PLAYERS],
    pub v_after_win: [f32; MAX_PLAYERS],
    pub pmf_after: [[f32; SCORE_PMF_BINS]; MAX_PLAYERS],
    pub exp_dec: [f32; MAX_PLAYERS],
    pub exp_after: [f32; MAX_PLAYERS],
    pub has_exp_scores: bool,
}

impl Default for NnOutput {
    fn default() -> Self {
        Self::zeroed()
    }
}

impl NnOutput {
    pub const fn zeroed() -> Self {
        Self {
            policy_logits: [0.0; NUM_ACTIONS],
            v_dec_win: [0.0; MAX_PLAYERS],
            pmf_dec: [[0.0; SCORE_PMF_BINS]; MAX_PLAYERS],
            v_after_win: [0.0; MAX_PLAYERS],
            pmf_after: [[0.0; SCORE_PMF_BINS]; MAX_PLAYERS],
            exp_dec: [0.0; MAX_PLAYERS],
            exp_after: [0.0; MAX_PLAYERS],
            has_exp_scores: false,
        }
    }
}

#[derive(Clone, Debug)]
pub struct NnScratch {
    cfg: Hrm1Config,
    film_hid: [f32; FILM_HID],
    film_hex: Vec<f32>,   // 2 * d_hex
    film_trunk: Vec<f32>, // 2 * d_trunk

    hex: Vec<f32>,      // 26 * d_hex
    hex_y: Vec<f32>,    // 26 * d_hex
    hex_cat: Vec<f32>,  // 26 * (3 * d_hex)
    hex_u: Vec<f32>,    // 26 * d_hex
    hex_out: Vec<f32>,  // 26 * d_hex
    hex_pool: Vec<f32>, // 2 * d_hex
    gp_vec: Vec<f32>,   // d_hex

    // Entity tokens: [22, d_card] (0..14 cards, 14..19 holes, 19..22 opps)
    ent: Vec<f32>,
    ent_norm: Vec<f32>,
    ent_qkv: Vec<f32>,  // 22 * 3 * d_card
    ent_attn: Vec<f32>, // 22 * d_card
    ent_proj: Vec<f32>, // 22 * d_card
    ent_ffn: Vec<f32>,  // 22 * 2 * d_card

    // Cross-attention buffers (Card/Entity Q -> Hex KV)
    cross_q_in: Vec<f32>,  // 14 * d_card
    cross_q: Vec<f32>,     // 14 * d_card
    cross_kv_in: Vec<f32>, // 26 * d_hex
    cross_kv: Vec<f32>,    // 26 * 2 * d_card
    cross_attn: Vec<f32>,  // 14 * d_card
    cross_proj: Vec<f32>,  // 14 * d_card
    cross_ffn: Vec<f32>,   // 14 * 2 * d_card

    // Reverse cross-attention buffers (Hex Q -> Entity KV, HRM1 v2)
    rev_q_in: Vec<f32>,  // 26 * d_hex
    rev_q: Vec<f32>,     // 26 * d_hex
    rev_kv_in: Vec<f32>, // 22 * d_card
    rev_kv: Vec<f32>,    // 22 * 2 * d_hex
    rev_attn: Vec<f32>,  // 26 * d_hex
    rev_proj: Vec<f32>,  // 26 * d_hex
    rev_ffn: Vec<f32>,   // 26 * 2 * d_hex

    // Tokenizer input staging
    tok_tmp_in: Vec<f32>,  // max(d_card + 48, 14 * (d_card + 16))
    tok_tmp_mid: Vec<f32>, // 14 * d_card

    // Trunk
    trunk_in: Vec<f32>,   // trunk_in_dim
    trunk_g: Vec<f32>,    // d_trunk
    trunk_norm: Vec<f32>, // d_trunk
    trunk_h1: Vec<f32>,   // d_trunk
    trunk_h2: Vec<f32>,   // d_trunk

    // Policy & Value staging
    place_hex: Vec<f32>,  // 26 * d_hex
    place_glob: Vec<f32>, // d_hex
    place_out: Vec<f32>,  // 26 * 6
    settle_q: Vec<f32>,   // 4 * d_v
    settle_k: Vec<f32>,   // 26 * d_v
    seat_tok: Vec<f32>,   // 4 * d_card
    val_seat: Vec<f32>,   // 4 * d_v
    val_glob: Vec<f32>,   // d_v

    // W8A8 dynamic activation quantization scratch (zero hot-path allocs)
    q_x: Vec<u8>,
    q_scales: [f32; 32],
    q_mins: [f32; 32],
}

pub(crate) struct BeamBatch {
    pub obs: Vec<ObsV1>,
    pub out: Vec<NnOutput>,
    scratch: Vec<NnScratch>,
    input: Vec<f32>,
    g: Vec<f32>,
    norm: Vec<f32>,
    h: Vec<f32>,
    q: Vec<u8>,
}

impl BeamBatch {
    pub fn new(cfg: Hrm1Config) -> Self {
        let dt = cfg.d_trunk;
        let input = cfg.trunk_in_dim();
        Self {
            obs: vec![ObsV1::zeroed(); 4],
            out: vec![NnOutput::zeroed(); 4],
            scratch: (0..4).map(|_| NnScratch::new(cfg)).collect(),
            input: vec![0.; 4 * input],
            g: vec![0.; 4 * dt],
            norm: vec![0.; 4 * dt],
            h: vec![0.; 4 * dt],
            q: vec![0; 4 * ((input.max(dt) + 3) & !3)],
        }
    }
}

impl NnScratch {
    pub fn new(cfg: Hrm1Config) -> Self {
        let dh = cfg.d_hex;
        let dc = cfg.d_card;
        let dt = cfg.d_trunk;
        let dv = cfg.d_v;
        let tok_in_cap = (OBS_CARD_SLOTS * (dc + OBS_CARD_DIM))
            .max(OBS_OPP_COUNT * (dc + OBS_OPP_DIM))
            .max(OBS_HOLE_COUNT * OBS_HOLE_DIM);
        let q_x_cap = (OBS_HEX_COUNT * ((3 * dh + 3) & !3))
            .max(ENTITY_TOKENS * ((2 * dc + 3) & !3))
            .max((cfg.trunk_in_dim() + 3) & !3)
            .max((dt + 3) & !3);
        Self {
            cfg,
            film_hid: [0.0; FILM_HID],
            film_hex: vec![0.0; 2 * dh],
            film_trunk: vec![0.0; 2 * dt],
            hex: vec![0.0; OBS_HEX_COUNT * dh],
            hex_y: vec![0.0; OBS_HEX_COUNT * dh],
            hex_cat: vec![0.0; OBS_HEX_COUNT * 3 * dh],
            hex_u: vec![0.0; OBS_HEX_COUNT * dh],
            hex_out: vec![0.0; OBS_HEX_COUNT * dh],
            hex_pool: vec![0.0; 2 * dh],
            gp_vec: vec![0.0; dh],
            ent: vec![0.0; ENTITY_TOKENS * dc],
            ent_norm: vec![0.0; ENTITY_TOKENS * dc],
            ent_qkv: vec![0.0; ENTITY_TOKENS * 3 * dc],
            ent_attn: vec![0.0; ENTITY_TOKENS * dc],
            ent_proj: vec![0.0; ENTITY_TOKENS * dc],
            ent_ffn: vec![0.0; ENTITY_TOKENS * 2 * dc],
            cross_q_in: vec![0.0; OBS_CARD_SLOTS * dc],
            cross_q: vec![0.0; OBS_CARD_SLOTS * dc],
            cross_kv_in: vec![0.0; OBS_HEX_COUNT * dh],
            cross_kv: vec![0.0; OBS_HEX_COUNT * 2 * dc],
            cross_attn: vec![0.0; OBS_CARD_SLOTS * dc],
            cross_proj: vec![0.0; OBS_CARD_SLOTS * dc],
            cross_ffn: vec![0.0; OBS_CARD_SLOTS * 2 * dc],
            rev_q_in: vec![0.0; OBS_HEX_COUNT * dh],
            rev_q: vec![0.0; OBS_HEX_COUNT * dh],
            rev_kv_in: vec![0.0; ENTITY_TOKENS * dc],
            rev_kv: vec![0.0; ENTITY_TOKENS * 2 * dh],
            rev_attn: vec![0.0; OBS_HEX_COUNT * dh],
            rev_proj: vec![0.0; OBS_HEX_COUNT * dh],
            rev_ffn: vec![0.0; OBS_HEX_COUNT * 2 * dh],
            tok_tmp_in: vec![0.0; tok_in_cap],
            tok_tmp_mid: vec![0.0; OBS_CARD_SLOTS * dc],
            trunk_in: vec![0.0; cfg.trunk_in_dim()],
            trunk_g: vec![0.0; dt],
            trunk_norm: vec![0.0; dt],
            trunk_h1: vec![0.0; dt],
            trunk_h2: vec![0.0; dt],
            place_hex: vec![0.0; OBS_HEX_COUNT * dh],
            place_glob: vec![0.0; dh],
            place_out: vec![0.0; OBS_HEX_COUNT * 6],
            settle_q: vec![0.0; 4 * dv],
            settle_k: vec![0.0; OBS_HEX_COUNT * dv],
            seat_tok: vec![0.0; MAX_PLAYERS * dc],
            val_seat: vec![0.0; MAX_PLAYERS * dv],
            val_glob: vec![0.0; dv],
            q_x: vec![0u8; q_x_cap],
            q_scales: [0.0; 32],
            q_mins: [0.0; 32],
        }
    }
}

// ============================================================================
// HarmoniesNet (HRM1)
// ============================================================================

/// Controls which heads `HarmoniesNet::forward_into_mode` evaluates.
/// Search nodes only need either the decision heads (policy + `v_dec`) or
/// the afterstate value head (`v_after`), and multiplayer modes do not need
/// the 40-bin solo score PMF head during tree search.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EvalMode {
    Full,
    Decision { need_pmf: bool },
    Afterstate { need_pmf: bool },
}

#[derive(Clone, Debug)]
pub struct HarmoniesNet {
    version: u32,
    cfg: Hrm1Config,
    use_avx2_fma: bool,
    use_int8: bool,
    film_fc1: Linear,
    film_hex: Linear,
    film_trunk: Linear,

    hex_stem: Linear,
    hex_blocks: Vec<HexResBlock>,
    hex_final_ln: LayerNorm,

    card_embed: Vec<f32>, // [73 * d_card]

    card_fc1: Linear,
    card_ln1: LayerNorm,
    card_fc2: Linear,
    card_ln2: LayerNorm,
    card_pos: Vec<f32>, // [14 * d_card]

    hole_fc1: Linear,
    hole_ln1: LayerNorm,
    hole_fc2: Linear,
    hole_ln2: LayerNorm,
    hole_pos: Vec<f32>, // [5 * d_card]

    opp_fc1: Linear,
    opp_ln1: LayerNorm,
    opp_fc2: Linear,
    opp_ln2: LayerNorm,

    cross_attn: CrossAttnBlock,
    self_attn: Vec<SelfAttnLayer>,
    rev_cross_attn: Option<ReverseCrossAttnBlock>,

    trunk_in: Linear,
    trunk_in_ln: LayerNorm,
    trunk_blocks: Vec<TrunkResBlock>,
    trunk_final_ln: LayerNorm,

    pol_choose_spirit: Linear,
    pol_pick_group: Linear,
    pol_draft_river: Linear,
    pol_draft_sanctuary: Linear,
    pol_place_hex: Linear,
    pol_place_glob: Linear,
    pol_place_out: Linear,
    pol_settle_q: Linear,
    pol_settle_k: Linear,
    pol_settle_bias: f32,
    pol_store_sanc: Linear,
    pol_end_turn: Linear,
    pol_solo_discard: Linear,

    val_hero_proj: Linear,
    v_dec: ValueHead,
    v_after: ValueHead,
}

impl HarmoniesNet {
    pub fn config(&self) -> Hrm1Config {
        self.cfg
    }

    /// Returns the `HRM1` format version (`1` for legacy v1 checkpoints, `2` for bidirectional v2).
    #[inline]
    pub fn version(&self) -> u32 {
        self.version
    }

    /// Returns the matching observation encoding version (`OBS_VERSION_V1` or `OBS_VERSION_V2`).
    #[inline]
    pub fn obs_version(&self) -> u8 {
        if self.version == HRM1_VERSION_V1 {
            OBS_VERSION_V1
        } else {
            OBS_VERSION_V2
        }
    }

    pub fn make_scratch(&self) -> NnScratch {
        NnScratch::new(self.cfg)
    }

    /// Returns whether W8A8 quantized backbone/trunk inference is enabled.
    pub fn uses_int8(&self) -> bool {
        self.use_int8
    }

    /// Enable or disable runtime-dispatched AVX2 W8A8 quantization for backbone and trunk
    /// linear layers (input stems and all policy/value/PMF heads remain `f32`).
    /// On non-AVX2 platforms (including `wasm32`), inference cleanly falls back to `f32`.
    pub fn set_use_int8(&mut self, enable: bool) {
        if enable {
            self.ensure_int8_weights();
        }
        self.use_int8 = enable;
    }

    /// Builder-style variant of [`Self::set_use_int8`].
    pub fn with_int8(mut self, enable: bool) -> Self {
        self.set_use_int8(enable);
        self
    }

    fn ensure_int8_weights(&mut self) {
        for blk in &mut self.hex_blocks {
            blk.pw1.ensure_quantized();
            blk.pw2.ensure_quantized();
        }
        self.cross_attn.q_proj.ensure_quantized();
        self.cross_attn.kv_proj.ensure_quantized();
        self.cross_attn.out_proj.ensure_quantized();
        self.cross_attn.ffn1.ensure_quantized();
        self.cross_attn.ffn2.ensure_quantized();
        for layer in &mut self.self_attn {
            layer.qkv_proj.ensure_quantized();
            layer.out_proj.ensure_quantized();
            layer.ffn1.ensure_quantized();
            layer.ffn2.ensure_quantized();
        }
        if let Some(ref mut rev) = self.rev_cross_attn {
            rev.q_proj.ensure_quantized();
            rev.kv_proj.ensure_quantized();
            rev.out_proj.ensure_quantized();
            rev.ffn1.ensure_quantized();
            rev.ffn2.ensure_quantized();
        }
    }

    pub fn init_random(cfg: Hrm1Config, seed: u64) -> Self {
        cfg.validate().expect("invalid Hrm1Config");
        let mut rng = Rng::new(seed);
        let dh = cfg.d_hex;
        let dc = cfg.d_card;
        let dt = cfg.d_trunk;
        let dv = cfg.d_v;

        fn rand_vec(rng: &mut Rng, len: usize, scale: f32) -> Vec<f32> {
            let mut v = Vec::with_capacity(len);
            for _ in 0..len {
                v.push(next_uniform_sym(rng) * scale);
            }
            v
        }

        let mut hex_blocks = Vec::with_capacity(cfg.hex_blocks);
        for _ in 0..cfg.hex_blocks {
            hex_blocks.push(HexResBlock {
                ln: LayerNorm::init_ones(dh),
                dw_w: rand_vec(&mut rng, 7 * dh, 0.2),
                gp_proj: Linear::init_xavier(&mut rng, 2 * dh, dh),
                pw1: Linear::init_xavier(&mut rng, 3 * dh, dh),
                pw2: Linear::init_xavier(&mut rng, dh, dh),
            });
        }

        let mut card_embed = rand_vec(&mut rng, OBS_CARD_VOCAB * dc, 0.1);
        for v in &mut card_embed[..dc] {
            *v = 0.0;
        }

        let cross_attn = CrossAttnBlock {
            q_ln: LayerNorm::init_ones(dc),
            kv_ln: LayerNorm::init_ones(dh),
            q_proj: Linear::init_xavier(&mut rng, dc, dc),
            kv_proj: Linear::init_xavier(&mut rng, dh, 2 * dc),
            out_proj: Linear::init_xavier(&mut rng, dc, dc),
            ffn_ln: LayerNorm::init_ones(dc),
            ffn1: Linear::init_xavier(&mut rng, dc, 2 * dc),
            ffn2: Linear::init_xavier(&mut rng, 2 * dc, dc),
        };

        let mut self_attn = Vec::with_capacity(cfg.attn_layers);
        for _ in 0..cfg.attn_layers {
            self_attn.push(SelfAttnLayer {
                ln1: LayerNorm::init_ones(dc),
                qkv_proj: Linear::init_xavier(&mut rng, dc, 3 * dc),
                out_proj: Linear::init_xavier(&mut rng, dc, dc),
                ln2: LayerNorm::init_ones(dc),
                ffn1: Linear::init_xavier(&mut rng, dc, 2 * dc),
                ffn2: Linear::init_xavier(&mut rng, 2 * dc, dc),
            });
        }

        let rev_cross_attn = Some(ReverseCrossAttnBlock {
            q_ln: LayerNorm::init_ones(dh),
            kv_ln: LayerNorm::init_ones(dc),
            q_proj: Linear::init_xavier(&mut rng, dh, dh),
            kv_proj: Linear::init_xavier(&mut rng, dc, 2 * dh),
            out_proj: Linear::init_xavier(&mut rng, dh, dh),
            ffn_ln: LayerNorm::init_ones(dh),
            ffn1: Linear::init_xavier(&mut rng, dh, 2 * dh),
            ffn2: Linear::init_xavier(&mut rng, 2 * dh, dh),
        });

        let mut trunk_blocks = Vec::with_capacity(TRUNK_RES_BLOCKS);
        for _ in 0..TRUNK_RES_BLOCKS {
            trunk_blocks.push(TrunkResBlock {
                ln: LayerNorm::init_ones(dt),
                fc1: Linear::init_xavier(&mut rng, dt, dt),
                fc2: Linear::init_xavier(&mut rng, dt, dt),
            });
        }

        let make_val_head = |rng: &mut Rng| ValueHead {
            seat_proj: Linear::init_xavier(rng, dc, dv),
            glob_proj: Linear::init_xavier(rng, dt, dv),
            win_out: Linear::init_xavier(rng, dv, 1),
            pmf_out: Linear::init_xavier(rng, dv, SCORE_PMF_BINS),
        };

        let v_dec = make_val_head(&mut rng);
        let v_after = make_val_head(&mut rng);

        Self {
            version: HRM1_VERSION_V2,
            cfg,
            use_avx2_fma: detect_avx2_fma(),
            use_int8: false,
            film_fc1: Linear::init_xavier(&mut rng, OBS_MODE_DIM, FILM_HID),
            film_hex: Linear::init_xavier(&mut rng, FILM_HID, 2 * dh),
            film_trunk: Linear::init_xavier(&mut rng, FILM_HID, 2 * dt),
            hex_stem: Linear::init_xavier(&mut rng, OBS_HEX_DIM, dh),
            hex_blocks,
            hex_final_ln: LayerNorm::init_ones(dh),
            card_embed,
            card_fc1: Linear::init_xavier(&mut rng, dc + OBS_CARD_DIM, dc),
            card_ln1: LayerNorm::init_ones(dc),
            card_fc2: Linear::init_xavier(&mut rng, dc, dc),
            card_ln2: LayerNorm::init_ones(dc),
            card_pos: rand_vec(&mut rng, OBS_CARD_SLOTS * dc, 0.05),
            hole_fc1: Linear::init_xavier(&mut rng, OBS_HOLE_DIM, dc),
            hole_ln1: LayerNorm::init_ones(dc),
            hole_fc2: Linear::init_xavier(&mut rng, dc, dc),
            hole_ln2: LayerNorm::init_ones(dc),
            hole_pos: rand_vec(&mut rng, OBS_HOLE_COUNT * dc, 0.05),
            opp_fc1: Linear::init_xavier(&mut rng, dc + OBS_OPP_DIM, dc),
            opp_ln1: LayerNorm::init_ones(dc),
            opp_fc2: Linear::init_xavier(&mut rng, dc, dc),
            opp_ln2: LayerNorm::init_ones(dc),
            cross_attn,
            self_attn,
            rev_cross_attn,
            trunk_in: Linear::init_xavier(&mut rng, cfg.trunk_in_dim(), dt),
            trunk_in_ln: LayerNorm::init_ones(dt),
            trunk_blocks,
            trunk_final_ln: LayerNorm::init_ones(dt),
            pol_choose_spirit: Linear::init_xavier(&mut rng, dc + dt, 1),
            pol_pick_group: Linear::init_xavier(&mut rng, dc + dt, 1),
            pol_draft_river: Linear::init_xavier(&mut rng, dc + dt, 1),
            pol_draft_sanctuary: Linear::init_xavier(&mut rng, dc + dt, 1),
            pol_place_hex: Linear::init_xavier(&mut rng, dh, dh),
            pol_place_glob: Linear::init_xavier(&mut rng, dt, dh),
            pol_place_out: Linear::init_xavier(&mut rng, dh, 6),
            pol_settle_q: Linear::init_xavier(&mut rng, dc, dv),
            pol_settle_k: Linear::init_xavier(&mut rng, dh, dv),
            pol_settle_bias: 0.0,
            pol_store_sanc: Linear::init_xavier(&mut rng, dc + dt, 1),
            pol_end_turn: Linear::init_xavier(&mut rng, dt, 1),
            pol_solo_discard: Linear::init_xavier(&mut rng, dc + dt, 1),
            val_hero_proj: Linear::init_xavier(&mut rng, dt, dc),
            v_dec,
            v_after,
        }
    }

    pub fn to_hrm1_bytes(&self) -> Vec<u8> {
        let expected = self
            .cfg
            .expected_param_count_for_version(self.version)
            .expect("valid config");
        let mut payload = Vec::with_capacity(expected * 2);

        self.film_fc1.write_to(&mut payload);
        self.film_hex.write_to(&mut payload);
        self.film_trunk.write_to(&mut payload);

        self.hex_stem.write_to(&mut payload);
        for blk in &self.hex_blocks {
            blk.ln.write_to(&mut payload);
            write_f16_slice(&blk.dw_w, &mut payload);
            blk.gp_proj.write_to(&mut payload);
            blk.pw1.write_to(&mut payload);
            blk.pw2.write_to(&mut payload);
        }
        self.hex_final_ln.write_to(&mut payload);

        write_f16_slice(&self.card_embed, &mut payload);

        self.card_fc1.write_to(&mut payload);
        self.card_ln1.write_to(&mut payload);
        self.card_fc2.write_to(&mut payload);
        self.card_ln2.write_to(&mut payload);
        write_f16_slice(&self.card_pos, &mut payload);

        self.hole_fc1.write_to(&mut payload);
        self.hole_ln1.write_to(&mut payload);
        self.hole_fc2.write_to(&mut payload);
        self.hole_ln2.write_to(&mut payload);
        write_f16_slice(&self.hole_pos, &mut payload);

        self.opp_fc1.write_to(&mut payload);
        self.opp_ln1.write_to(&mut payload);
        self.opp_fc2.write_to(&mut payload);
        self.opp_ln2.write_to(&mut payload);

        self.cross_attn.q_ln.write_to(&mut payload);
        self.cross_attn.kv_ln.write_to(&mut payload);
        self.cross_attn.q_proj.write_to(&mut payload);
        self.cross_attn.kv_proj.write_to(&mut payload);
        self.cross_attn.out_proj.write_to(&mut payload);
        self.cross_attn.ffn_ln.write_to(&mut payload);
        self.cross_attn.ffn1.write_to(&mut payload);
        self.cross_attn.ffn2.write_to(&mut payload);

        for layer in &self.self_attn {
            layer.ln1.write_to(&mut payload);
            layer.qkv_proj.write_to(&mut payload);
            layer.out_proj.write_to(&mut payload);
            layer.ln2.write_to(&mut payload);
            layer.ffn1.write_to(&mut payload);
            layer.ffn2.write_to(&mut payload);
        }

        if let Some(ref rev) = self.rev_cross_attn {
            rev.q_ln.write_to(&mut payload);
            rev.kv_ln.write_to(&mut payload);
            rev.q_proj.write_to(&mut payload);
            rev.kv_proj.write_to(&mut payload);
            rev.out_proj.write_to(&mut payload);
            rev.ffn_ln.write_to(&mut payload);
            rev.ffn1.write_to(&mut payload);
            rev.ffn2.write_to(&mut payload);
        }

        self.trunk_in.write_to(&mut payload);
        self.trunk_in_ln.write_to(&mut payload);
        for blk in &self.trunk_blocks {
            blk.ln.write_to(&mut payload);
            blk.fc1.write_to(&mut payload);
            blk.fc2.write_to(&mut payload);
        }
        self.trunk_final_ln.write_to(&mut payload);

        self.pol_choose_spirit.write_to(&mut payload);
        self.pol_pick_group.write_to(&mut payload);
        self.pol_draft_river.write_to(&mut payload);
        self.pol_draft_sanctuary.write_to(&mut payload);
        self.pol_place_hex.write_to(&mut payload);
        self.pol_place_glob.write_to(&mut payload);
        self.pol_place_out.write_to(&mut payload);
        self.pol_settle_q.write_to(&mut payload);
        self.pol_settle_k.write_to(&mut payload);
        payload.extend_from_slice(&f32_to_f16_bits(self.pol_settle_bias).to_le_bytes());
        self.pol_store_sanc.write_to(&mut payload);
        self.pol_end_turn.write_to(&mut payload);
        self.pol_solo_discard.write_to(&mut payload);

        self.val_hero_proj.write_to(&mut payload);
        for vh in [&self.v_dec, &self.v_after] {
            vh.seat_proj.write_to(&mut payload);
            vh.glob_proj.write_to(&mut payload);
            vh.win_out.write_to(&mut payload);
            vh.pmf_out.write_to(&mut payload);
        }

        debug_assert_eq!(payload.len(), expected * 2);
        let crc = crc32_ieee(&payload);

        let mut blob = Vec::with_capacity(HRM1_HEADER_BYTES + payload.len());
        blob.extend_from_slice(&HRM1_MAGIC);
        let obs_hex_dim = if self.version == HRM1_VERSION_V1 {
            OBS_HEX_DIM_V1
        } else {
            OBS_HEX_DIM
        };
        let obs_card_dim = if self.version == HRM1_VERSION_V1 {
            OBS_CARD_DIM_V1
        } else {
            OBS_CARD_DIM
        };
        let header_u32s: [u32; 15] = [
            self.version,
            HRM1_QUANT_F16,
            self.cfg.d_hex as u32,
            self.cfg.hex_blocks as u32,
            self.cfg.d_card as u32,
            self.cfg.attn_layers as u32,
            self.cfg.attn_heads as u32,
            self.cfg.d_trunk as u32,
            self.cfg.d_v as u32,
            obs_hex_dim as u32,
            obs_card_dim as u32,
            OBS_OPP_DIM as u32,
            OBS_GLOBAL_DIM as u32,
            expected as u32,
            crc,
        ];
        for w in header_u32s {
            blob.extend_from_slice(&w.to_le_bytes());
        }
        debug_assert_eq!(blob.len(), HRM1_HEADER_BYTES);
        blob.extend_from_slice(&payload);
        blob
    }

    pub fn from_hrm1_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < HRM1_HEADER_BYTES {
            return Err(format!(
                "HRM1 buffer too short: {} bytes (need at least {})",
                bytes.len(),
                HRM1_HEADER_BYTES
            ));
        }
        if bytes[0..4] != HRM1_MAGIC {
            return Err(format!("invalid HRM1 magic: {:?}", &bytes[0..4]));
        }
        let read_u32 = |idx: usize| -> u32 {
            let off = 4 + idx * 4;
            u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
        };
        let version = read_u32(0);
        let quant = read_u32(1);
        if version != HRM1_VERSION_V1 && version != HRM1_VERSION_V2 {
            return Err(format!("unsupported HRM1 version {version}"));
        }
        if quant != HRM1_QUANT_F16 {
            return Err(format!("unsupported HRM1 quant_dtype {quant}"));
        }
        let cfg = Hrm1Config {
            d_hex: read_u32(2) as usize,
            hex_blocks: read_u32(3) as usize,
            d_card: read_u32(4) as usize,
            attn_layers: read_u32(5) as usize,
            attn_heads: read_u32(6) as usize,
            d_trunk: read_u32(7) as usize,
            d_v: read_u32(8) as usize,
        };
        let obs_hex_dim = read_u32(9) as usize;
        let obs_card_dim = read_u32(10) as usize;
        let obs_opp_dim = read_u32(11) as usize;
        let obs_global_dim = read_u32(12) as usize;
        let expected_hex_dim = if version == HRM1_VERSION_V1 {
            OBS_HEX_DIM_V1
        } else {
            OBS_HEX_DIM
        };
        let expected_card_dim = if version == HRM1_VERSION_V1 {
            OBS_CARD_DIM_V1
        } else {
            OBS_CARD_DIM
        };
        if obs_hex_dim != expected_hex_dim
            || obs_card_dim != expected_card_dim
            || obs_opp_dim != OBS_OPP_DIM
            || obs_global_dim != OBS_GLOBAL_DIM
        {
            return Err(format!(
                "HRM1 v{version} obs dims mismatch: header=({obs_hex_dim},{obs_card_dim},{obs_opp_dim},{obs_global_dim}) expected=({expected_hex_dim},{expected_card_dim},{OBS_OPP_DIM},{OBS_GLOBAL_DIM})"
            ));
        }
        let num_params = read_u32(13) as usize;
        let expected_crc = read_u32(14);
        let expected_params = cfg.expected_param_count_for_version(version)?;
        if num_params != expected_params {
            return Err(format!(
                "HRM1 param count mismatch: header={num_params}, expected={expected_params}"
            ));
        }

        let payload = &bytes[HRM1_HEADER_BYTES..];
        if payload.len() != expected_params * 2 {
            return Err(format!(
                "HRM1 payload byte length {} != expected {}",
                payload.len(),
                expected_params * 2
            ));
        }
        let got_crc = crc32_ieee(payload);
        if got_crc != expected_crc {
            return Err(format!(
                "HRM1 CRC-32 mismatch: got {got_crc:#010x}, expected {expected_crc:#010x}"
            ));
        }

        let dh = cfg.d_hex;
        let dc = cfg.d_card;
        let dt = cfg.d_trunk;
        let dv = cfg.d_v;
        let mut r = F16Reader::new(payload);

        let film_fc1 = Linear::read_from(&mut r, OBS_MODE_DIM, FILM_HID)?;
        let film_hex = Linear::read_from(&mut r, FILM_HID, 2 * dh)?;
        let film_trunk = Linear::read_from(&mut r, FILM_HID, 2 * dt)?;

        let hex_stem = Linear::read_from(&mut r, obs_hex_dim, dh)?;
        let mut hex_blocks = Vec::with_capacity(cfg.hex_blocks);
        for _ in 0..cfg.hex_blocks {
            hex_blocks.push(HexResBlock {
                ln: LayerNorm::read_from(&mut r, dh)?,
                dw_w: r.read_vec(7 * dh)?,
                gp_proj: Linear::read_from(&mut r, 2 * dh, dh)?,
                pw1: Linear::read_from(&mut r, 3 * dh, dh)?,
                pw2: Linear::read_from(&mut r, dh, dh)?,
            });
        }
        let hex_final_ln = LayerNorm::read_from(&mut r, dh)?;

        let card_embed = r.read_vec(OBS_CARD_VOCAB * dc)?;

        let card_fc1 = Linear::read_from(&mut r, dc + obs_card_dim, dc)?;
        let card_ln1 = LayerNorm::read_from(&mut r, dc)?;
        let card_fc2 = Linear::read_from(&mut r, dc, dc)?;
        let card_ln2 = LayerNorm::read_from(&mut r, dc)?;
        let card_pos = r.read_vec(OBS_CARD_SLOTS * dc)?;

        let hole_fc1 = Linear::read_from(&mut r, OBS_HOLE_DIM, dc)?;
        let hole_ln1 = LayerNorm::read_from(&mut r, dc)?;
        let hole_fc2 = Linear::read_from(&mut r, dc, dc)?;
        let hole_ln2 = LayerNorm::read_from(&mut r, dc)?;
        let hole_pos = r.read_vec(OBS_HOLE_COUNT * dc)?;

        let opp_fc1 = Linear::read_from(&mut r, dc + OBS_OPP_DIM, dc)?;
        let opp_ln1 = LayerNorm::read_from(&mut r, dc)?;
        let opp_fc2 = Linear::read_from(&mut r, dc, dc)?;
        let opp_ln2 = LayerNorm::read_from(&mut r, dc)?;

        let cross_attn = CrossAttnBlock {
            q_ln: LayerNorm::read_from(&mut r, dc)?,
            kv_ln: LayerNorm::read_from(&mut r, dh)?,
            q_proj: Linear::read_from(&mut r, dc, dc)?,
            kv_proj: Linear::read_from(&mut r, dh, 2 * dc)?,
            out_proj: Linear::read_from(&mut r, dc, dc)?,
            ffn_ln: LayerNorm::read_from(&mut r, dc)?,
            ffn1: Linear::read_from(&mut r, dc, 2 * dc)?,
            ffn2: Linear::read_from(&mut r, 2 * dc, dc)?,
        };

        let mut self_attn = Vec::with_capacity(cfg.attn_layers);
        for _ in 0..cfg.attn_layers {
            self_attn.push(SelfAttnLayer {
                ln1: LayerNorm::read_from(&mut r, dc)?,
                qkv_proj: Linear::read_from(&mut r, dc, 3 * dc)?,
                out_proj: Linear::read_from(&mut r, dc, dc)?,
                ln2: LayerNorm::read_from(&mut r, dc)?,
                ffn1: Linear::read_from(&mut r, dc, 2 * dc)?,
                ffn2: Linear::read_from(&mut r, 2 * dc, dc)?,
            });
        }

        let rev_cross_attn = if version >= HRM1_VERSION_V2 {
            Some(ReverseCrossAttnBlock {
                q_ln: LayerNorm::read_from(&mut r, dh)?,
                kv_ln: LayerNorm::read_from(&mut r, dc)?,
                q_proj: Linear::read_from(&mut r, dh, dh)?,
                kv_proj: Linear::read_from(&mut r, dc, 2 * dh)?,
                out_proj: Linear::read_from(&mut r, dh, dh)?,
                ffn_ln: LayerNorm::read_from(&mut r, dh)?,
                ffn1: Linear::read_from(&mut r, dh, 2 * dh)?,
                ffn2: Linear::read_from(&mut r, 2 * dh, dh)?,
            })
        } else {
            None
        };

        let trunk_in = Linear::read_from(&mut r, cfg.trunk_in_dim(), dt)?;
        let trunk_in_ln = LayerNorm::read_from(&mut r, dt)?;
        let mut trunk_blocks = Vec::with_capacity(TRUNK_RES_BLOCKS);
        for _ in 0..TRUNK_RES_BLOCKS {
            trunk_blocks.push(TrunkResBlock {
                ln: LayerNorm::read_from(&mut r, dt)?,
                fc1: Linear::read_from(&mut r, dt, dt)?,
                fc2: Linear::read_from(&mut r, dt, dt)?,
            });
        }
        let trunk_final_ln = LayerNorm::read_from(&mut r, dt)?;

        let pol_choose_spirit = Linear::read_from(&mut r, dc + dt, 1)?;
        let pol_pick_group = Linear::read_from(&mut r, dc + dt, 1)?;
        let pol_draft_river = Linear::read_from(&mut r, dc + dt, 1)?;
        let pol_draft_sanctuary = Linear::read_from(&mut r, dc + dt, 1)?;
        let pol_place_hex = Linear::read_from(&mut r, dh, dh)?;
        let pol_place_glob = Linear::read_from(&mut r, dt, dh)?;
        let pol_place_out = Linear::read_from(&mut r, dh, 6)?;
        let pol_settle_q = Linear::read_from(&mut r, dc, dv)?;
        let pol_settle_k = Linear::read_from(&mut r, dh, dv)?;
        let pol_settle_bias = r.read_vec(1)?[0];
        let pol_store_sanc = Linear::read_from(&mut r, dc + dt, 1)?;
        let pol_end_turn = Linear::read_from(&mut r, dt, 1)?;
        let pol_solo_discard = Linear::read_from(&mut r, dc + dt, 1)?;

        let val_hero_proj = Linear::read_from(&mut r, dt, dc)?;
        let read_val_head = |r: &mut F16Reader<'_>| -> Result<ValueHead, String> {
            Ok(ValueHead {
                seat_proj: Linear::read_from(r, dc, dv)?,
                glob_proj: Linear::read_from(r, dt, dv)?,
                win_out: Linear::read_from(r, dv, 1)?,
                pmf_out: Linear::read_from(r, dv, SCORE_PMF_BINS)?,
            })
        };
        let v_dec = read_val_head(&mut r)?;
        let v_after = read_val_head(&mut r)?;

        if r.remaining() != 0 {
            return Err(format!("HRM1 trailing bytes after parse: {}", r.remaining()));
        }

        Ok(Self {
            version,
            cfg,
            use_avx2_fma: detect_avx2_fma(),
            use_int8: false,
            film_fc1,
            film_hex,
            film_trunk,
            hex_stem,
            hex_blocks,
            hex_final_ln,
            card_embed,
            card_fc1,
            card_ln1,
            card_fc2,
            card_ln2,
            card_pos,
            hole_fc1,
            hole_ln1,
            hole_fc2,
            hole_ln2,
            hole_pos,
            opp_fc1,
            opp_ln1,
            opp_fc2,
            opp_ln2,
            cross_attn,
            self_attn,
            rev_cross_attn,
            trunk_in,
            trunk_in_ln,
            trunk_blocks,
            trunk_final_ln,
            pol_choose_spirit,
            pol_pick_group,
            pol_draft_river,
            pol_draft_sanctuary,
            pol_place_hex,
            pol_place_glob,
            pol_place_out,
            pol_settle_q,
            pol_settle_k,
            pol_settle_bias,
            pol_store_sanc,
            pol_end_turn,
            pol_solo_discard,
            val_hero_proj,
            v_dec,
            v_after,
        })
    }

    /// Zero-allocation forward pass on a single `ObsV1`.
    pub fn forward(&self, obs: &ObsV1, mask_illegal: bool, s: &mut NnScratch) -> NnOutput {
        let mut out = NnOutput::zeroed();
        self.forward_into(obs, mask_illegal, s, &mut out);
        out
    }

    /// Zero-allocation forward pass writing all heads directly into caller-owned `out`.
    pub fn forward_into(
        &self,
        obs: &ObsV1,
        mask_illegal: bool,
        s: &mut NnScratch,
        out: &mut NnOutput,
    ) {
        self.forward_into_mode(obs, mask_illegal, EvalMode::Full, s, out);
    }

    /// Zero-allocation forward pass evaluating only the heads required by `mode`.
    ///
    /// Fields of `out` skipped by `mode` (for example `policy_logits` and `v_dec_win`
    /// under `EvalMode::Afterstate`, or `pmf_*` when `need_pmf == false`) are left
    /// untouched and may contain stale values from prior calls.
    pub fn forward_into_mode(
        &self,
        obs: &ObsV1,
        mask_illegal: bool,
        mode: EvalMode,
        s: &mut NnScratch,
        out: &mut NnOutput,
    ) {
        self.features(obs, mode, s);
        let avx2 = self.use_avx2_fma;
        let int8 = self.use_int8 && avx2;
        let dt = self.cfg.d_trunk;
        self.trunk_in
            .forward_one_maybe_q8(&s.trunk_in, &mut s.trunk_g, avx2, int8, &mut s.q_x);
        self.trunk_in_ln.forward_inplace(&mut s.trunk_g, avx2);
        for c in 0..dt {
            s.trunk_g[c] = (1.0 + s.film_trunk[c]) * s.trunk_g[c] + s.film_trunk[dt + c];
        }
        silu_inplace(&mut s.trunk_g, avx2);

        for blk in &self.trunk_blocks {
            blk.ln.forward_one(&s.trunk_g, &mut s.trunk_norm, avx2);
            blk.fc1
                .forward_one_maybe_q8(&s.trunk_norm, &mut s.trunk_h1, avx2, int8, &mut s.q_x);
            silu_inplace(&mut s.trunk_h1, avx2);
            blk.fc2
                .forward_one_maybe_q8(&s.trunk_h1, &mut s.trunk_h2, avx2, int8, &mut s.q_x);
            add_inplace(&mut s.trunk_g, &s.trunk_h2, avx2);
        }
        self.trunk_final_ln.forward_inplace(&mut s.trunk_g, avx2);
        self.heads(obs, mask_illegal, mode, s, out);
    }

    fn features(&self, obs: &ObsV1, mode: EvalMode, s: &mut NnScratch) {
        assert_eq!(s.cfg, self.cfg, "NnScratch config mismatch");
        let avx2 = self.use_avx2_fma;
        let int8 = self.use_int8 && avx2;
        let dh = self.cfg.d_hex;
        let dc = self.cfg.d_card;
        let n_heads = self.cfg.attn_heads;
        let d_head = self.cfg.d_head();
        let inv_sqrt_d_head = 1.0f32 / (d_head as f32).sqrt();
        let side_idx = (obs.side_idx as usize).min(3);
        let hex_count = HEX_COUNT[side_idx];
        let neighbors = &NEIGHBORS[side_idx];

        // 1. FiLM mode conditioning
        self.film_fc1
            .forward_one(&obs.global_feats[..OBS_MODE_DIM], &mut s.film_hid, avx2);
        silu_inplace(&mut s.film_hid, avx2);
        self.film_hex
            .forward_one(&s.film_hid, &mut s.film_hex, avx2);
        self.film_trunk
            .forward_one(&s.film_hid, &mut s.film_trunk, avx2);

        // 2. Hex-Spatial stem + FiLM modulation (zero on inactive hexes)
        if self.hex_stem.in_dim == OBS_HEX_DIM {
            self.hex_stem
                .forward_rows(obs.hero_hex.as_flattened(), &mut s.hex, hex_count, avx2);
        } else {
            let mut hex_v1 = [0.0f32; OBS_HEX_COUNT * OBS_HEX_DIM_V1];
            for h in 0..hex_count {
                hex_v1[h * OBS_HEX_DIM_V1..(h + 1) * OBS_HEX_DIM_V1]
                    .copy_from_slice(&obs.hero_hex[h][..OBS_HEX_DIM_V1]);
            }
            self.hex_stem
                .forward_rows(&hex_v1, &mut s.hex, hex_count, avx2);
        }
        for h in 0..hex_count {
            let dst = &mut s.hex[h * dh..(h + 1) * dh];
            for c in 0..dh {
                dst[c] = (1.0 + s.film_hex[c]) * dst[c] + s.film_hex[dh + c];
            }
        }
        s.hex[hex_count * dh..OBS_HEX_COUNT * dh].fill(0.0);

        // 2b. KataGo-style HexResBlocks
        let inv_hc = 1.0f32 / (hex_count as f32);
        for blk in &self.hex_blocks {
            // LayerNorm on active hexes, zero on inactive hexes
            for h in 0..hex_count {
                blk.ln.forward_one(
                    &s.hex[h * dh..(h + 1) * dh],
                    &mut s.hex_y[h * dh..(h + 1) * dh],
                    avx2,
                );
            }
            s.hex_y[hex_count * dh..OBS_HEX_COUNT * dh].fill(0.0);

            // Global pool over active hexes (mean + max)
            let (gp_mean, gp_max) = s.hex_pool.split_at_mut(dh);
            gp_mean.copy_from_slice(&s.hex_y[..dh]);
            gp_max.copy_from_slice(&s.hex_y[..dh]);
            for h in 1..hex_count {
                let row = &s.hex_y[h * dh..(h + 1) * dh];
                for c in 0..dh {
                    gp_mean[c] += row[c];
                    if row[c] > gp_max[c] {
                        gp_max[c] = row[c];
                    }
                }
            }
            for c in 0..dh {
                gp_mean[c] *= inv_hc;
            }
            blk.gp_proj
                .forward_one_maybe_q8(&s.hex_pool, &mut s.gp_vec, avx2, int8, &mut s.q_x);

            // Build concat(y, nb_sum, dw) for each active hex
            let cat_stride = 3 * dh;
            for h in 0..hex_count {
                let base = h * cat_stride;
                let y_h = &s.hex_y[h * dh..(h + 1) * dh];
                let (cat_y, rest) = s.hex_cat[base..base + cat_stride].split_at_mut(dh);
                let (cat_nbsum, cat_dw) = rest.split_at_mut(dh);

                cat_y.copy_from_slice(y_h);
                let dw0 = &blk.dw_w[..dh];
                for c in 0..dh {
                    cat_nbsum[c] = 0.0;
                    cat_dw[c] = dw0[c] * y_h[c];
                }
                let nbs = &neighbors[h];
                for d in 0..6usize {
                    let nb = nbs[d];
                    if nb != NO_HEX {
                        let y_nb = &s.hex_y[nb as usize * dh..(nb as usize + 1) * dh];
                        let dw_d = &blk.dw_w[(d + 1) * dh..(d + 2) * dh];
                        hex_dw_accum(cat_nbsum, cat_dw, y_nb, dw_d, avx2);
                    }
                }
            }

            // Pointwise mix: pw1 -> +gp -> SiLU -> pw2 -> residual
            blk.pw1.forward_rows_maybe_q8(
                &s.hex_cat,
                &mut s.hex_u,
                hex_count,
                avx2,
                int8,
                &mut s.q_x,
                &mut s.q_scales,
                &mut s.q_mins,
            );
            for h in 0..hex_count {
                let row = &mut s.hex_u[h * dh..(h + 1) * dh];
                add_bias_silu_inplace(row, &s.gp_vec, avx2);
            }
            blk.pw2.forward_rows_maybe_q8(
                &s.hex_u,
                &mut s.hex_out,
                hex_count,
                avx2,
                int8,
                &mut s.q_x,
                &mut s.q_scales,
                &mut s.q_mins,
            );
            add_inplace(
                &mut s.hex[..hex_count * dh],
                &s.hex_out[..hex_count * dh],
                avx2,
            );
        }

        // Final hex LN + hex global summary (mean + max over active hexes)
        for h in 0..hex_count {
            self.hex_final_ln
                .forward_inplace(&mut s.hex[h * dh..(h + 1) * dh], avx2);
        }
        {
            let (hm, hx) = s.hex_pool.split_at_mut(dh);
            hm.copy_from_slice(&s.hex[..dh]);
            hx.copy_from_slice(&s.hex[..dh]);
            for h in 1..hex_count {
                let row = &s.hex[h * dh..(h + 1) * dh];
                for c in 0..dh {
                    hm[c] += row[c];
                    if row[c] > hx[c] {
                        hx[c] = row[c];
                    }
                }
            }
            for c in 0..dh {
                hm[c] *= inv_hc;
            }
        }

        // 3. Entity tokenizers -> s.ent[0..22 * dc]
        // 3a. Card tokens (0..14)
        let card_in_dim = self.card_fc1.in_dim;
        let card_obs_dim = card_in_dim - dc;
        for slot in 0..OBS_CARD_SLOTS {
            let cid = obs.card_ids[slot] as usize;
            let dst = &mut s.tok_tmp_in[slot * card_in_dim..(slot + 1) * card_in_dim];
            dst[..dc].copy_from_slice(&self.card_embed[cid * dc..(cid + 1) * dc]);
            dst[dc..].copy_from_slice(&obs.card_feats[slot][..card_obs_dim]);
        }
        self.card_fc1
            .forward_rows(&s.tok_tmp_in, &mut s.tok_tmp_mid, OBS_CARD_SLOTS, avx2);
        for slot in 0..OBS_CARD_SLOTS {
            let row = &mut s.tok_tmp_mid[slot * dc..(slot + 1) * dc];
            self.card_ln1.forward_inplace(row, avx2);
        }
        silu_inplace(&mut s.tok_tmp_mid[..OBS_CARD_SLOTS * dc], avx2);
        self.card_fc2.forward_rows(
            &s.tok_tmp_mid,
            &mut s.ent[..OBS_CARD_SLOTS * dc],
            OBS_CARD_SLOTS,
            avx2,
        );
        for slot in 0..OBS_CARD_SLOTS {
            let row = &mut s.ent[slot * dc..(slot + 1) * dc];
            self.card_ln2.forward_inplace(row, avx2);
        }
        add_inplace(&mut s.ent[..OBS_CARD_SLOTS * dc], &self.card_pos, avx2);

        // 3b. Hole tokens (14..19)
        for g in 0..OBS_HOLE_COUNT {
            s.tok_tmp_in[g * OBS_HOLE_DIM..(g + 1) * OBS_HOLE_DIM].copy_from_slice(&obs.holes[g]);
        }
        self.hole_fc1
            .forward_rows(&s.tok_tmp_in, &mut s.tok_tmp_mid, OBS_HOLE_COUNT, avx2);
        for g in 0..OBS_HOLE_COUNT {
            let row = &mut s.tok_tmp_mid[g * dc..(g + 1) * dc];
            self.hole_ln1.forward_inplace(row, avx2);
        }
        silu_inplace(&mut s.tok_tmp_mid[..OBS_HOLE_COUNT * dc], avx2);
        let hole_off = OBS_CARD_SLOTS * dc;
        self.hole_fc2.forward_rows(
            &s.tok_tmp_mid,
            &mut s.ent[hole_off..hole_off + OBS_HOLE_COUNT * dc],
            OBS_HOLE_COUNT,
            avx2,
        );
        for g in 0..OBS_HOLE_COUNT {
            let row = &mut s.ent[hole_off + g * dc..hole_off + (g + 1) * dc];
            self.hole_ln2.forward_inplace(row, avx2);
        }
        add_inplace(
            &mut s.ent[hole_off..hole_off + OBS_HOLE_COUNT * dc],
            &self.hole_pos,
            avx2,
        );

        // 3c. Opponent tokens (19..22)
        let opp_in_dim = dc + OBS_OPP_DIM;
        for k in 0..OBS_OPP_COUNT {
            let dst = &mut s.tok_tmp_in[k * opp_in_dim..(k + 1) * opp_in_dim];
            dst[..dc].fill(0.0);
            let mut cnt = 0u32;
            for j in 0..OBS_OPP_ACTIVE_CARDS {
                let cid = obs.opp_card_ids[k][j] as usize;
                if cid != 0 {
                    let emb = &self.card_embed[cid * dc..(cid + 1) * dc];
                    add_inplace(&mut dst[..dc], emb, avx2);
                    cnt += 1;
                }
            }
            if cnt > 0 {
                let inv = 1.0f32 / (cnt as f32);
                for c in 0..dc {
                    dst[c] *= inv;
                }
            }
            dst[dc..].copy_from_slice(&obs.opp_feats[k]);
        }
        self.opp_fc1
            .forward_rows(&s.tok_tmp_in, &mut s.tok_tmp_mid, OBS_OPP_COUNT, avx2);
        for k in 0..OBS_OPP_COUNT {
            let row = &mut s.tok_tmp_mid[k * dc..(k + 1) * dc];
            self.opp_ln1.forward_inplace(row, avx2);
        }
        silu_inplace(&mut s.tok_tmp_mid[..OBS_OPP_COUNT * dc], avx2);
        let opp_off = (OBS_CARD_SLOTS + OBS_HOLE_COUNT) * dc;
        self.opp_fc2.forward_rows(
            &s.tok_tmp_mid,
            &mut s.ent[opp_off..opp_off + OBS_OPP_COUNT * dc],
            OBS_OPP_COUNT,
            avx2,
        );
        for k in 0..OBS_OPP_COUNT {
            let row = &mut s.ent[opp_off + k * dc..opp_off + (k + 1) * dc];
            self.opp_ln2.forward_inplace(row, avx2);
        }

        // 4. Hex-to-Card Cross-Attention (Q: active cards in Decision/Afterstate, all 14 in Full)
        let compact_inactive = !matches!(mode, EvalMode::Full);
        let mut active_cards = [0usize; OBS_CARD_SLOTS];
        let mut n_active_cards = 0usize;
        if compact_inactive {
            for slot in 0..OBS_CARD_SLOTS {
                if obs.card_ids[slot] != 0 {
                    active_cards[n_active_cards] = slot;
                    n_active_cards += 1;
                }
            }
        } else {
            for slot in 0..OBS_CARD_SLOTS {
                active_cards[slot] = slot;
            }
            n_active_cards = OBS_CARD_SLOTS;
        }

        if n_active_cards > 0 {
            for idx in 0..n_active_cards {
                let slot = active_cards[idx];
                self.cross_attn.q_ln.forward_one(
                    &s.ent[slot * dc..(slot + 1) * dc],
                    &mut s.cross_q_in[idx * dc..(idx + 1) * dc],
                    avx2,
                );
            }
            for h in 0..hex_count {
                self.cross_attn.kv_ln.forward_one(
                    &s.hex[h * dh..(h + 1) * dh],
                    &mut s.cross_kv_in[h * dh..(h + 1) * dh],
                    avx2,
                );
            }
            self.cross_attn.q_proj.forward_rows_maybe_q8(
                &s.cross_q_in,
                &mut s.cross_q,
                n_active_cards,
                avx2,
                int8,
                &mut s.q_x,
                &mut s.q_scales,
                &mut s.q_mins,
            );
            self.cross_attn.kv_proj.forward_rows_maybe_q8(
                &s.cross_kv_in,
                &mut s.cross_kv,
                hex_count,
                avx2,
                int8,
                &mut s.q_x,
                &mut s.q_scales,
                &mut s.q_mins,
            );

            for q_idx in 0..n_active_cards {
                for head in 0..n_heads {
                    let h_off = head * d_head;
                    let q_vec = &s.cross_q[q_idx * dc + h_off..q_idx * dc + h_off + d_head];
                    let mut scores = [0.0f32; MAX_HEXES];
                    for k_idx in 0..hex_count {
                        let k_base = k_idx * 2 * dc + h_off;
                        let k_vec = &s.cross_kv[k_base..k_base + d_head];
                        scores[k_idx] = dot_slice(q_vec, k_vec, avx2) * inv_sqrt_d_head;
                    }
                    softmax_inplace(&mut scores[..hex_count], avx2);
                    let out_head =
                        &mut s.cross_attn[q_idx * dc + h_off..q_idx * dc + h_off + d_head];
                    out_head.fill(0.0);
                    for k_idx in 0..hex_count {
                        let w = scores[k_idx];
                        let v_base = k_idx * 2 * dc + dc + h_off;
                        let v_vec = &s.cross_kv[v_base..v_base + d_head];
                        axpy_slice(out_head, v_vec, w, avx2);
                    }
                }
            }
            self.cross_attn.out_proj.forward_rows_maybe_q8(
                &s.cross_attn,
                &mut s.cross_proj,
                n_active_cards,
                avx2,
                int8,
                &mut s.q_x,
                &mut s.q_scales,
                &mut s.q_mins,
            );
            for idx in 0..n_active_cards {
                let slot = active_cards[idx];
                add_inplace(
                    &mut s.ent[slot * dc..(slot + 1) * dc],
                    &s.cross_proj[idx * dc..(idx + 1) * dc],
                    avx2,
                );
                self.cross_attn.ffn_ln.forward_one(
                    &s.ent[slot * dc..(slot + 1) * dc],
                    &mut s.cross_q_in[idx * dc..(idx + 1) * dc],
                    avx2,
                );
            }
            self.cross_attn.ffn1.forward_rows_maybe_q8(
                &s.cross_q_in,
                &mut s.cross_ffn,
                n_active_cards,
                avx2,
                int8,
                &mut s.q_x,
                &mut s.q_scales,
                &mut s.q_mins,
            );
            silu_inplace(&mut s.cross_ffn[..n_active_cards * 2 * dc], avx2);
            self.cross_attn.ffn2.forward_rows_maybe_q8(
                &s.cross_ffn,
                &mut s.cross_proj,
                n_active_cards,
                avx2,
                int8,
                &mut s.q_x,
                &mut s.q_scales,
                &mut s.q_mins,
            );
            for idx in 0..n_active_cards {
                let slot = active_cards[idx];
                add_inplace(
                    &mut s.ent[slot * dc..(slot + 1) * dc],
                    &s.cross_proj[idx * dc..(idx + 1) * dc],
                    avx2,
                );
            }
        }

        // 5. Entity Self-Attention over 22 tokens (masking absent cards & opponents)
        let mut present = [true; ENTITY_TOKENS];
        for slot in 0..OBS_CARD_SLOTS {
            present[slot] = obs.card_ids[slot] != 0;
        }
        for k in 0..OBS_OPP_COUNT {
            present[OBS_CARD_SLOTS + OBS_HOLE_COUNT + k] = (k + 1) < (obs.active_seats as usize);
        }

        let mut active_ent = [0usize; ENTITY_TOKENS];
        let mut n_active_ent = 0usize;
        if compact_inactive {
            for t in 0..ENTITY_TOKENS {
                if present[t] {
                    active_ent[n_active_ent] = t;
                    n_active_ent += 1;
                }
            }
        } else {
            for t in 0..ENTITY_TOKENS {
                active_ent[t] = t;
            }
            n_active_ent = ENTITY_TOKENS;
        }
        let mut present_pos = [0usize; ENTITY_TOKENS];
        let mut n_present = 0usize;
        for pos in 0..n_active_ent {
            if present[active_ent[pos]] {
                present_pos[n_present] = pos;
                n_present += 1;
            }
        }

        for layer in &self.self_attn {
            for pos in 0..n_active_ent {
                let t = active_ent[pos];
                layer.ln1.forward_one(
                    &s.ent[t * dc..(t + 1) * dc],
                    &mut s.ent_norm[pos * dc..(pos + 1) * dc],
                    avx2,
                );
            }
            layer.qkv_proj.forward_rows_maybe_q8(
                &s.ent_norm,
                &mut s.ent_qkv,
                n_active_ent,
                avx2,
                int8,
                &mut s.q_x,
                &mut s.q_scales,
                &mut s.q_mins,
            );

            for q_pos in 0..n_active_ent {
                for head in 0..n_heads {
                    let h_off = head * d_head;
                    let q_base = q_pos * 3 * dc + h_off;
                    let q_vec = &s.ent_qkv[q_base..q_base + d_head];
                    let mut scores = [0.0f32; ENTITY_TOKENS];
                    for ki in 0..n_present {
                        let k_pos = present_pos[ki];
                        let k_base = k_pos * 3 * dc + dc + h_off;
                        let k_vec = &s.ent_qkv[k_base..k_base + d_head];
                        scores[ki] = dot_slice(q_vec, k_vec, avx2) * inv_sqrt_d_head;
                    }
                    softmax_inplace(&mut scores[..n_present], avx2);
                    let out_head =
                        &mut s.ent_attn[q_pos * dc + h_off..q_pos * dc + h_off + d_head];
                    out_head.fill(0.0);
                    for ki in 0..n_present {
                        let w = scores[ki];
                        let k_pos = present_pos[ki];
                        let v_base = k_pos * 3 * dc + 2 * dc + h_off;
                        let v_vec = &s.ent_qkv[v_base..v_base + d_head];
                        axpy_slice(out_head, v_vec, w, avx2);
                    }
                }
            }

            layer.out_proj.forward_rows_maybe_q8(
                &s.ent_attn,
                &mut s.ent_proj,
                n_active_ent,
                avx2,
                int8,
                &mut s.q_x,
                &mut s.q_scales,
                &mut s.q_mins,
            );
            for pos in 0..n_active_ent {
                let t = active_ent[pos];
                add_inplace(
                    &mut s.ent[t * dc..(t + 1) * dc],
                    &s.ent_proj[pos * dc..(pos + 1) * dc],
                    avx2,
                );
                layer.ln2.forward_one(
                    &s.ent[t * dc..(t + 1) * dc],
                    &mut s.ent_norm[pos * dc..(pos + 1) * dc],
                    avx2,
                );
            }
            layer.ffn1.forward_rows_maybe_q8(
                &s.ent_norm,
                &mut s.ent_ffn,
                n_active_ent,
                avx2,
                int8,
                &mut s.q_x,
                &mut s.q_scales,
                &mut s.q_mins,
            );
            silu_inplace(&mut s.ent_ffn[..n_active_ent * 2 * dc], avx2);
            layer.ffn2.forward_rows_maybe_q8(
                &s.ent_ffn,
                &mut s.ent_proj,
                n_active_ent,
                avx2,
                int8,
                &mut s.q_x,
                &mut s.q_scales,
                &mut s.q_mins,
            );
            for pos in 0..n_active_ent {
                let t = active_ent[pos];
                add_inplace(
                    &mut s.ent[t * dc..(t + 1) * dc],
                    &s.ent_proj[pos * dc..(pos + 1) * dc],
                    avx2,
                );
            }
        }

        // 5b. Bidirectional Entity-to-Hex Reverse Cross-Attention (HRM1 v2)
        if let Some(ref rev) = self.rev_cross_attn {
            let d_head_hex = self.cfg.d_head_hex();
            let inv_sqrt_d_head_hex = 1.0f32 / (d_head_hex as f32).sqrt();

            for h in 0..hex_count {
                rev.q_ln.forward_one(
                    &s.hex[h * dh..(h + 1) * dh],
                    &mut s.rev_q_in[h * dh..(h + 1) * dh],
                    avx2,
                );
            }
            for ki in 0..n_present {
                let t = active_ent[present_pos[ki]];
                rev.kv_ln.forward_one(
                    &s.ent[t * dc..(t + 1) * dc],
                    &mut s.rev_kv_in[ki * dc..(ki + 1) * dc],
                    avx2,
                );
            }
            rev.q_proj.forward_rows_maybe_q8(
                &s.rev_q_in,
                &mut s.rev_q,
                hex_count,
                avx2,
                int8,
                &mut s.q_x,
                &mut s.q_scales,
                &mut s.q_mins,
            );
            rev.kv_proj.forward_rows_maybe_q8(
                &s.rev_kv_in,
                &mut s.rev_kv,
                n_present,
                avx2,
                int8,
                &mut s.q_x,
                &mut s.q_scales,
                &mut s.q_mins,
            );

            for q_idx in 0..hex_count {
                for head in 0..n_heads {
                    let h_off = head * d_head_hex;
                    let q_vec = &s.rev_q[q_idx * dh + h_off..q_idx * dh + h_off + d_head_hex];
                    let mut scores = [0.0f32; ENTITY_TOKENS];
                    for ki in 0..n_present {
                        let k_base = ki * 2 * dh + h_off;
                        let k_vec = &s.rev_kv[k_base..k_base + d_head_hex];
                        scores[ki] = dot_slice(q_vec, k_vec, avx2) * inv_sqrt_d_head_hex;
                    }
                    softmax_inplace(&mut scores[..n_present], avx2);
                    let out_head =
                        &mut s.rev_attn[q_idx * dh + h_off..q_idx * dh + h_off + d_head_hex];
                    out_head.fill(0.0);
                    for ki in 0..n_present {
                        let w = scores[ki];
                        let v_base = ki * 2 * dh + dh + h_off;
                        let v_vec = &s.rev_kv[v_base..v_base + d_head_hex];
                        axpy_slice(out_head, v_vec, w, avx2);
                    }
                }
            }

            rev.out_proj.forward_rows_maybe_q8(
                &s.rev_attn,
                &mut s.rev_proj,
                hex_count,
                avx2,
                int8,
                &mut s.q_x,
                &mut s.q_scales,
                &mut s.q_mins,
            );
            add_inplace(
                &mut s.hex[..hex_count * dh],
                &s.rev_proj[..hex_count * dh],
                avx2,
            );
            for h in 0..hex_count {
                rev.ffn_ln.forward_one(
                    &s.hex[h * dh..(h + 1) * dh],
                    &mut s.rev_q_in[h * dh..(h + 1) * dh],
                    avx2,
                );
            }
            rev.ffn1.forward_rows_maybe_q8(
                &s.rev_q_in,
                &mut s.rev_ffn,
                hex_count,
                avx2,
                int8,
                &mut s.q_x,
                &mut s.q_scales,
                &mut s.q_mins,
            );
            silu_inplace(&mut s.rev_ffn[..hex_count * 2 * dh], avx2);
            rev.ffn2.forward_rows_maybe_q8(
                &s.rev_ffn,
                &mut s.rev_proj,
                hex_count,
                avx2,
                int8,
                &mut s.q_x,
                &mut s.q_scales,
                &mut s.q_mins,
            );
            add_inplace(
                &mut s.hex[..hex_count * dh],
                &s.rev_proj[..hex_count * dh],
                avx2,
            );
            s.hex[hex_count * dh..OBS_HEX_COUNT * dh].fill(0.0);

            // Recompute hex_pool (mean + max over active hexes) with card-aware hex embeddings
            let (hm, hx) = s.hex_pool.split_at_mut(dh);
            hm.copy_from_slice(&s.hex[..dh]);
            hx.copy_from_slice(&s.hex[..dh]);
            for h in 1..hex_count {
                let row = &s.hex[h * dh..(h + 1) * dh];
                for c in 0..dh {
                    hm[c] += row[c];
                    if row[c] > hx[c] {
                        hx[c] = row[c];
                    }
                }
            }
            for c in 0..dh {
                hm[c] *= inv_hc;
            }
        }

        // 6. Global Trunk
        let mut off = 0usize;
        s.trunk_in[off..off + 2 * dh].copy_from_slice(&s.hex_pool);
        off += 2 * dh;

        // mean_present(active_cards_0..4)
        mean_present_range(&s.ent, dc, 0, 4, &present, &mut s.trunk_in[off..off + dc]);
        off += dc;
        // mean_present(river_4..12)
        mean_present_range(&s.ent, dc, 4, 12, &present, &mut s.trunk_in[off..off + dc]);
        off += dc;
        // mean_present(holes_0..5) using holes[g][6] > 0.5
        {
            let dst = &mut s.trunk_in[off..off + dc];
            dst.fill(0.0);
            let mut cnt = 0u32;
            for g in 0..OBS_HOLE_COUNT {
                if obs.holes[g][6] > 0.5 {
                    let src = &s.ent[(OBS_CARD_SLOTS + g) * dc..(OBS_CARD_SLOTS + g + 1) * dc];
                    add_inplace(dst, src, avx2);
                    cnt += 1;
                }
            }
            if cnt > 0 {
                let inv = 1.0f32 / (cnt as f32);
                for v in dst.iter_mut() {
                    *v *= inv;
                }
            }
        }
        off += dc;
        // mean_present(opps_0..3)
        mean_present_range(
            &s.ent,
            dc,
            OBS_CARD_SLOTS + OBS_HOLE_COUNT,
            ENTITY_TOKENS,
            &present,
            &mut s.trunk_in[off..off + dc],
        );
        off += dc;
        s.trunk_in[off..off + OBS_GLOBAL_DIM].copy_from_slice(&obs.global_feats);

    }

    pub(crate) fn beam_decisions(&self, batch: &mut BeamBatch, n: usize, need_pmf: bool) {
        let mode = EvalMode::Decision { need_pmf };
        let avx2 = self.use_avx2_fma;
        let int8 = self.use_int8 && avx2;
        let dt = self.cfg.d_trunk;
        let input = self.cfg.trunk_in_dim();
        for i in 0..n {
            let s = &mut batch.scratch[i];
            self.features(&batch.obs[i], mode, s);
            batch.input[i * input..(i + 1) * input].copy_from_slice(&s.trunk_in);
        }
        let BeamBatch { input, g, norm, h, q, .. } = batch;
        let mut run = |layer: &Linear, x: &[f32], y: &mut [f32]| {
            layer.forward_rows_maybe_q8(x, y, n, avx2, int8, q, &mut [0.; 4], &mut [0.; 4]);
        };
        let g = &mut g[..n * dt];
        let h = &mut h[..n * dt];
        let norm = &mut norm[..n * dt];
        run(&self.trunk_in, input, g);
        for (row, s) in g.chunks_exact_mut(dt).zip(&batch.scratch) {
            self.trunk_in_ln.forward_inplace(row, avx2);
            for c in 0..dt {
                row[c] = (1.0 + s.film_trunk[c]) * row[c] + s.film_trunk[dt + c];
            }
        }
        silu_inplace(g, avx2);
        for blk in &self.trunk_blocks {
            for (row, dst) in g.chunks_exact(dt).zip(norm.chunks_exact_mut(dt)) {
                blk.ln.forward_one(row, dst, avx2);
            }
            run(&blk.fc1, norm, h);
            silu_inplace(h, avx2);
            run(&blk.fc2, h, norm);
            add_inplace(g, norm, avx2);
        }
        for (i, row) in g.chunks_exact(dt).enumerate() {
            let s = &mut batch.scratch[i];
            s.trunk_g.copy_from_slice(row);
            self.trunk_final_ln.forward_inplace(&mut s.trunk_g, avx2);
            self.heads(&batch.obs[i], false, mode, s, &mut batch.out[i]);
        }
    }

    fn heads(&self, obs: &ObsV1, mask_illegal: bool, mode: EvalMode, s: &mut NnScratch, out: &mut NnOutput) {
        let avx2 = self.use_avx2_fma;
        let dh = self.cfg.d_hex;
        let dc = self.cfg.d_card;
        let dv = self.cfg.d_v;
        let hex_count = HEX_COUNT[(obs.side_idx as usize).min(3)];
        let compact_inactive = !matches!(mode, EvalMode::Full);
        let opp_off = (OBS_CARD_SLOTS + OBS_HOLE_COUNT) * dc;
        let g_emb = &s.trunk_g;

        let need_policy = !matches!(mode, EvalMode::Afterstate { .. });
        if need_policy {
            // 7. Spatial-Factored 283-Action Policy Head
            // ChooseSpirit (0..2): card_tok[12..14]
            for i in 0..2usize {
                let tok = &s.ent[(12 + i) * dc..(13 + i) * dc];
                out.policy_logits[i] = self
                    .pol_choose_spirit
                    .forward_scalar_concat(tok, g_emb, avx2);
            }
            // PickGroup (2..7): hole_tok[0..5]
            for g in 0..5usize {
                let tok = &s.ent[(OBS_CARD_SLOTS + g) * dc..(OBS_CARD_SLOTS + g + 1) * dc];
                out.policy_logits[2 + g] = self
                    .pol_pick_group
                    .forward_scalar_concat(tok, g_emb, avx2);
            }
            // DraftRiver (7..12): card_tok[4..9]
            for r in 0..5usize {
                let tok = &s.ent[(4 + r) * dc..(5 + r) * dc];
                out.policy_logits[7 + r] = self
                    .pol_draft_river
                    .forward_scalar_concat(tok, g_emb, avx2);
            }
            // DraftSanctuary (12..15): card_tok[9..12]
            for i in 0..3usize {
                let tok = &s.ent[(9 + i) * dc..(10 + i) * dc];
                out.policy_logits[12 + i] = self
                    .pol_draft_sanctuary
                    .forward_scalar_concat(tok, g_emb, avx2);
            }
            // PlaceToken (15..171, 6 x 26)
            let need_place = !compact_inactive
                || obs.action_mask[15..171].iter().any(|&m| m != 0);
            if need_place {
                let place_rows = if compact_inactive { hex_count } else { OBS_HEX_COUNT };
                self.pol_place_hex
                    .forward_rows(&s.hex, &mut s.place_hex, place_rows, avx2);
                self.pol_place_glob
                    .forward_one(g_emb, &mut s.place_glob, avx2);
                for h in 0..place_rows {
                    let row = &mut s.place_hex[h * dh..(h + 1) * dh];
                    add_bias_silu_inplace(row, &s.place_glob, avx2);
                }
                self.pol_place_out
                    .forward_rows(&s.place_hex, &mut s.place_out, place_rows, avx2);
                for h in 0..place_rows {
                    for col in 0..6usize {
                        out.policy_logits[15 + col * MAX_HEXES + h] = s.place_out[h * 6 + col];
                    }
                }
            }
            // SettleCube (171..275, 4 x 26)
            let need_settle = !compact_inactive
                || obs.action_mask[171..275].iter().any(|&m| m != 0);
            if need_settle {
                let settle_rows = if compact_inactive { hex_count } else { OBS_HEX_COUNT };
                self.pol_settle_q
                    .forward_rows(&s.ent[..4 * dc], &mut s.settle_q, 4, avx2);
                self.pol_settle_k
                    .forward_rows(&s.hex, &mut s.settle_k, settle_rows, avx2);
                let inv_sqrt_dv = 1.0f32 / (dv as f32).sqrt();
                for slot in 0..4usize {
                    if compact_inactive && obs.card_ids[slot] == 0 {
                        continue;
                    }
                    let q = &s.settle_q[slot * dv..(slot + 1) * dv];
                    for h in 0..settle_rows {
                        let k = &s.settle_k[h * dv..(h + 1) * dv];
                        let dot = dot_slice(q, k, avx2);
                        out.policy_logits[171 + slot * MAX_HEXES + h] =
                            dot * inv_sqrt_dv + self.pol_settle_bias;
                    }
                }
            }
            // StoreSanctuaryCube (275..279): card_tok[0..4]
            for slot in 0..4usize {
                let tok = &s.ent[slot * dc..(slot + 1) * dc];
                out.policy_logits[275 + slot] = self
                    .pol_store_sanc
                    .forward_scalar_concat(tok, g_emb, avx2);
            }
            // EndTurn (279)
            out.policy_logits[279] = self.pol_end_turn.forward_scalar(g_emb, avx2);
            // SoloDiscardRiver (280..283): card_tok[4..7]
            for r in 0..3usize {
                let tok = &s.ent[(4 + r) * dc..(5 + r) * dc];
                out.policy_logits[280 + r] = self
                    .pol_solo_discard
                    .forward_scalar_concat(tok, g_emb, avx2);
            }

            if mask_illegal {
                for a in 0..NUM_ACTIONS {
                    if obs.action_mask[a] == 0 {
                        out.policy_logits[a] = MASKED_LOGIT;
                    }
                }
            }
        }

        // 8. Dual Decision / Afterstate Value & Score-PMF Heads (4 seats)
        self.val_hero_proj
            .forward_one(g_emb, &mut s.seat_tok[..dc], avx2);
        s.seat_tok[dc..MAX_PLAYERS * dc]
            .copy_from_slice(&s.ent[opp_off..opp_off + OBS_OPP_COUNT * dc]);

        match mode {
            EvalMode::Full => {
                eval_value_head(
                    &self.v_dec,
                    &s.seat_tok,
                    g_emb,
                    dv,
                    true,
                    avx2,
                    &mut s.val_seat,
                    &mut s.val_glob,
                    &mut out.v_dec_win,
                    &mut out.pmf_dec,
                    &mut out.exp_dec,
                );
                eval_value_head(
                    &self.v_after,
                    &s.seat_tok,
                    g_emb,
                    dv,
                    true,
                    avx2,
                    &mut s.val_seat,
                    &mut s.val_glob,
                    &mut out.v_after_win,
                    &mut out.pmf_after,
                    &mut out.exp_after,
                );
                out.has_exp_scores = true;
            }
            EvalMode::Decision { need_pmf } => {
                eval_value_head(
                    &self.v_dec,
                    &s.seat_tok,
                    g_emb,
                    dv,
                    need_pmf,
                    avx2,
                    &mut s.val_seat,
                    &mut s.val_glob,
                    &mut out.v_dec_win,
                    &mut out.pmf_dec,
                    &mut out.exp_dec,
                );
                out.has_exp_scores = need_pmf;
            }
            EvalMode::Afterstate { need_pmf } => {
                eval_value_head(
                    &self.v_after,
                    &s.seat_tok,
                    g_emb,
                    dv,
                    need_pmf,
                    avx2,
                    &mut s.val_seat,
                    &mut s.val_glob,
                    &mut out.v_after_win,
                    &mut out.pmf_after,
                    &mut out.exp_after,
                );
                out.has_exp_scores = need_pmf;
            }
        }
    }
}

#[inline]
fn mean_present_range(
    ent: &[f32],
    dc: usize,
    start: usize,
    end: usize,
    present: &[bool; ENTITY_TOKENS],
    dst: &mut [f32],
) {
    dst.fill(0.0);
    let mut cnt = 0u32;
    for t in start..end {
        if present[t] {
            let src = &ent[t * dc..(t + 1) * dc];
            for c in 0..dc {
                dst[c] += src[c];
            }
            cnt += 1;
        }
    }
    if cnt > 0 {
        let inv = 1.0f32 / (cnt as f32);
        for v in dst.iter_mut() {
            *v *= inv;
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn eval_value_head(
    head: &ValueHead,
    seat_tok: &[f32],
    g_emb: &[f32],
    dv: usize,
    need_pmf: bool,
    avx2: bool,
    val_seat: &mut [f32],
    val_glob: &mut [f32],
    out_win: &mut [f32; MAX_PLAYERS],
    out_pmf: &mut [[f32; SCORE_PMF_BINS]; MAX_PLAYERS],
    out_exp: &mut [f32; MAX_PLAYERS],
) {
    head.seat_proj
        .forward_rows(seat_tok, val_seat, MAX_PLAYERS, avx2);
    head.glob_proj.forward_one(g_emb, val_glob, avx2);
    for p in 0..MAX_PLAYERS {
        let row = &mut val_seat[p * dv..(p + 1) * dv];
        add_bias_silu_inplace(row, val_glob, avx2);
        out_win[p] = head.win_out.forward_scalar(row, avx2);
        if need_pmf {
            head.pmf_out.forward_one(row, &mut out_pmf[p], avx2);
            let pmf = &out_pmf[p];
            let mut max_l = f32::NEG_INFINITY;
            for &l in pmf {
                if l > max_l {
                    max_l = l;
                }
            }
            let mut sum = 0.0f32;
            let mut exp_s = 0.0f32;
            for b in 0..SCORE_PMF_BINS {
                let w = (pmf[b] - max_l).exp();
                sum += w;
                exp_s += w * (SCORE_PMF_MIN + SCORE_PMF_STEP * b as f32);
            }
            out_exp[p] = if sum > 0.0 && sum.is_finite() {
                exp_s / sum
            } else {
                0.0
            };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::BoardSide;
    use crate::obs::encode_obs_v1;
    use crate::state::{GameConfig, GameState};

    #[test]
    fn avx2_and_eval_mode_parity() {
        let mut rng = Rng::new(0xBEEF_1234);
        let st = GameState::new_game(GameConfig::new(2, BoardSide::SideA, true), &mut rng);
        let obs = encode_obs_v1(&st, true, false);
        let net = HarmoniesNet::init_random(Hrm1Config::base(), 0xCAFE_BABE);
        let mut net_scalar = net.clone();
        net_scalar.use_avx2_fma = false;

        let mut s_fast = net.make_scratch();
        let mut s_scalar = net_scalar.make_scratch();
        let out_fast = net.forward(&obs, false, &mut s_fast);
        let out_scalar = net_scalar.forward(&obs, false, &mut s_scalar);

        let mut max_diff = 0.0f32;
        for i in 0..NUM_ACTIONS {
            max_diff = max_diff.max((out_fast.policy_logits[i] - out_scalar.policy_logits[i]).abs());
        }
        for p in 0..MAX_PLAYERS {
            max_diff = max_diff.max((out_fast.v_dec_win[p] - out_scalar.v_dec_win[p]).abs());
            max_diff = max_diff.max((out_fast.v_after_win[p] - out_scalar.v_after_win[p]).abs());
            for b in 0..SCORE_PMF_BINS {
                max_diff = max_diff.max((out_fast.pmf_dec[p][b] - out_scalar.pmf_dec[p][b]).abs());
                max_diff = max_diff.max((out_fast.pmf_after[p][b] - out_scalar.pmf_after[p][b]).abs());
            }
        }
        assert!(
            max_diff < 1e-4,
            "AVX2 vs scalar max_diff too large: {max_diff}"
        );

        let np = obs.active_seats as usize;
        let assert_close = |a: f32, b: f32, label: &str| {
            let d = (a - b).abs();
            assert!(d < 1e-5, "{label} diff too large: {d} (left={a}, right={b})");
        };

        let mut out_dec = NnOutput::zeroed();
        net.forward_into_mode(
            &obs,
            false,
            EvalMode::Decision { need_pmf: true },
            &mut s_fast,
            &mut out_dec,
        );
        for a in 0..NUM_ACTIONS {
            if obs.action_mask[a] != 0 {
                assert_close(out_dec.policy_logits[a], out_fast.policy_logits[a], "dec policy");
            }
        }
        for p in 0..np {
            assert_close(out_dec.v_dec_win[p], out_fast.v_dec_win[p], "dec v_win");
            for b in 0..SCORE_PMF_BINS {
                assert_close(out_dec.pmf_dec[p][b], out_fast.pmf_dec[p][b], "dec pmf");
            }
        }

        let mut out_dec_nopmf = NnOutput::zeroed();
        net.forward_into_mode(
            &obs,
            false,
            EvalMode::Decision { need_pmf: false },
            &mut s_fast,
            &mut out_dec_nopmf,
        );
        for a in 0..NUM_ACTIONS {
            if obs.action_mask[a] != 0 {
                assert_close(
                    out_dec_nopmf.policy_logits[a],
                    out_fast.policy_logits[a],
                    "dec_nopmf policy",
                );
            }
        }
        for p in 0..np {
            assert_close(out_dec_nopmf.v_dec_win[p], out_fast.v_dec_win[p], "dec_nopmf v_win");
        }

        let mut out_aft = NnOutput::zeroed();
        net.forward_into_mode(
            &obs,
            false,
            EvalMode::Afterstate { need_pmf: true },
            &mut s_fast,
            &mut out_aft,
        );
        for p in 0..np {
            assert_close(out_aft.v_after_win[p], out_fast.v_after_win[p], "aft v_win");
            for b in 0..SCORE_PMF_BINS {
                assert_close(out_aft.pmf_after[p][b], out_fast.pmf_after[p][b], "aft pmf");
            }
        }

        let mut out_aft_nopmf = NnOutput::zeroed();
        net.forward_into_mode(
            &obs,
            false,
            EvalMode::Afterstate { need_pmf: false },
            &mut s_fast,
            &mut out_aft_nopmf,
        );
        for p in 0..np {
            assert_close(out_aft_nopmf.v_after_win[p], out_fast.v_after_win[p], "aft_nopmf v_win");
        }

        // Step through several game turns (PickGroup, PlaceTokens, DraftRiver, SettleCube)
        // to verify compacted active-entity attention and conditional policy heads match Full.
        let mut st_play = st.clone();
        for _step in 0..24 {
            if st_play.phase == crate::state::Phase::GameOver {
                break;
            }
            if st_play.phase == crate::state::Phase::AwaitingRefill {
                st_play.apply_refill(&mut rng);
                continue;
            }
            let mask = st_play.legal_actions();
            let legal: Vec<u16> = mask.iter().collect();
            if legal.is_empty() {
                break;
            }
            let obs_step = encode_obs_v1(&st_play, true, false);
            let full_step = net.forward(&obs_step, false, &mut s_fast);
            let mut dec_step = NnOutput::zeroed();
            net.forward_into_mode(
                &obs_step,
                false,
                EvalMode::Decision { need_pmf: false },
                &mut s_fast,
                &mut dec_step,
            );
            for a in 0..NUM_ACTIONS {
                if obs_step.action_mask[a] != 0 {
                    assert_close(
                        dec_step.policy_logits[a],
                        full_step.policy_logits[a],
                        "step dec policy",
                    );
                }
            }
            for p in 0..(obs_step.active_seats as usize) {
                assert_close(dec_step.v_dec_win[p], full_step.v_dec_win[p], "step dec v_win");
            }
            let act = legal[(rng.next_u64() as usize) % legal.len()];
            st_play.apply_action(act);
        }
    }

    #[test]
    #[should_panic(expected = "NnScratch config mismatch")]
    fn mismatched_scratch_panics_in_release() {
        let mut rng = Rng::new(0x1111_2222);
        let st = GameState::new_game(GameConfig::new(2, BoardSide::SideA, false), &mut rng);
        let obs = encode_obs_v1(&st, true, false);
        let net_med = HarmoniesNet::init_random(Hrm1Config::medium(), 0x3333_4444);
        let mut scratch_base = NnScratch::new(Hrm1Config::base());
        let mut out = NnOutput::zeroed();
        net_med.forward_into_mode(&obs, false, EvalMode::Full, &mut scratch_base, &mut out);
    }

    #[test]
    fn w8a8_zero_saturation_and_accuracy() {
        let mut rng = Rng::new(0xDEAD_BEEF);
        let avx2 = detect_avx2_fma();

        // 1. Worst-case i16 saturation stress test: all weights = +1.0 (q_w = +127) and
        //    activations mostly +1000.0 (q_x = 127) with one 0.0 (q_x = 0) so every adjacent
        //    pair computes 127*127 + 127*127 = 32,258 < 32,767 = i16::MAX (zero saturation).
        let mut lin_sat = Linear {
            in_dim: 64,
            out_dim: 32,
            weight: pack_linear_weights(&vec![1.0f32; 32 * 64], 64, 32),
            bias: vec![0.5f32; 32],
            q: None,
        };
        lin_sat.ensure_quantized();
        let mut x_sat = vec![1000.0f32; 4 * 64];
        for r in 0..4 {
            x_sat[r * 64] = 0.0;
        }
        let mut y_sat_f32 = vec![0.0f32; 4 * 32];
        let mut y_sat_q8 = vec![0.0f32; 4 * 32];
        let mut q_x = vec![0u8; 7 * 476];
        let mut q_scales = [0.0f32; 32];
        let mut q_mins = [0.0f32; 32];
        lin_sat.forward_rows(&x_sat, &mut y_sat_f32, 4, avx2);
        lin_sat.forward_rows_maybe_q8(
            &x_sat,
            &mut y_sat_q8,
            4,
            avx2,
            true,
            &mut q_x,
            &mut q_scales,
            &mut q_mins,
        );
        for i in 0..(4 * 32) {
            let rel = (y_sat_f32[i] - y_sat_q8[i]).abs() / y_sat_f32[i].abs().max(1.0);
            assert!(
                rel < 1e-4,
                "W8A8 saturation stress mismatch at {i}: f32={} q8={}",
                y_sat_f32[i],
                y_sat_q8[i]
            );
        }

        // 2. Direct Linear test with non-multiple-of-4 in_dim (475 -> 256) + constant row (span == 0)
        let mut lin = Linear::init_xavier(&mut rng, 475, 256);
        lin.ensure_quantized();
        let rows = 7usize;
        let mut inputs = vec![0.0f32; rows * 475];
        for v in inputs.iter_mut() {
            *v = next_uniform_sym(&mut rng) * 5.0;
        }
        for k in 0..475 {
            inputs[3 * 475 + k] = -3.25;
        }
        let mut out_f32 = vec![0.0f32; rows * 256];
        let mut out_q8 = vec![0.0f32; rows * 256];
        lin.forward_rows(&inputs, &mut out_f32, rows, avx2);
        lin.forward_rows_maybe_q8(
            &inputs,
            &mut out_q8,
            rows,
            avx2,
            true,
            &mut q_x,
            &mut q_scales,
            &mut q_mins,
        );
        let mut max_rel_err = 0.0f32;
        for r in 0..rows {
            let mut row_max_abs = 0.0f32;
            let mut row_max_diff = 0.0f32;
            for o in 0..256 {
                let a = out_f32[r * 256 + o];
                let b = out_q8[r * 256 + o];
                assert!(b.is_finite(), "non-finite W8A8 output at ({r}, {o})");
                row_max_abs = row_max_abs.max(a.abs());
                row_max_diff = row_max_diff.max((a - b).abs());
            }
            if row_max_abs > 1e-3 {
                max_rel_err = max_rel_err.max(row_max_diff / row_max_abs);
            }
        }
        assert!(
            max_rel_err < 0.03,
            "W8A8 linear max relative error too high: {max_rel_err}"
        );

        // Also test single-row forward_one_maybe_q8 matches forward_rows_maybe_q8 on row 0
        let mut out_one = vec![0.0f32; 256];
        lin.forward_one_maybe_q8(&inputs[..475], &mut out_one, avx2, true, &mut q_x);
        for o in 0..256 {
            assert!(
                (out_one[o] - out_q8[o]).abs() < 1e-4,
                "W8A8 forward_one vs forward_rows mismatch at {o}: {} vs {}",
                out_one[o],
                out_q8[o]
            );
        }

        // 3. Full HarmoniesNet v2 W8A8 vs f32 check on a game state (base, medium, xlarge)
        let st = GameState::new_game(GameConfig::new(2, BoardSide::SideA, true), &mut rng);
        let obs = crate::obs::encode_obs(&st, true, false);
        for cfg in [Hrm1Config::base(), Hrm1Config::medium(), Hrm1Config::xlarge()] {
            let net_f32 = HarmoniesNet::init_random(cfg, 0x55AA_1234);
            let net_q8 = net_f32.clone().with_int8(true);
            let mut s_f32 = net_f32.make_scratch();
            let mut s_q8 = net_q8.make_scratch();
            let mut o_f32 = NnOutput::zeroed();
            let mut o_q8 = NnOutput::zeroed();
            net_f32.forward_into_mode(&obs, false, EvalMode::Decision { need_pmf: false }, &mut s_f32, &mut o_f32);
            net_q8.forward_into_mode(&obs, false, EvalMode::Decision { need_pmf: false }, &mut s_q8, &mut o_q8);
            for a in 0..NUM_ACTIONS {
                if obs.action_mask[a] != 0 {
                    let d = (o_f32.policy_logits[a] - o_q8.policy_logits[a]).abs();
                    assert!(d < 0.25, "W8A8 policy logit diff too high at {a}: {d}");
                }
            }
            for p in 0..2 {
                let d = (o_f32.v_dec_win[p] - o_q8.v_dec_win[p]).abs();
                assert!(d < 0.15, "W8A8 value diff too high at seat {p}: {d}");
            }
        }
    }

    #[test]
    fn hrm1_v1_compat_roundtrip_and_v2_vs_v1_arena() {
        use crate::bot::NnPolicyBot;
        use crate::eval::{run_crn_arena, ArenaConfig};
        use crate::obs::{encode_obs_into_version, OBS_VERSION_V1, OBS_VERSION_V2};

        // Construct a synthetic HRM1 v1 binary blob (base preset) and verify load/roundtrip/forward/W8A8.
        let cfg = Hrm1Config::base();
        let expected_v1 = cfg.expected_param_count_for_version(HRM1_VERSION_V1).unwrap();
        let mut rng = Rng::new(0x1337_C0DE);
        let mut payload = Vec::with_capacity(expected_v1 * 2);
        for _ in 0..expected_v1 {
            let v = next_uniform_sym(&mut rng) * 0.05;
            payload.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
        }
        let crc = crc32_ieee(&payload);
        let mut blob_v1 = Vec::with_capacity(HRM1_HEADER_BYTES + payload.len());
        blob_v1.extend_from_slice(&HRM1_MAGIC);
        let header: [u32; 15] = [
            HRM1_VERSION_V1,
            HRM1_QUANT_F16,
            cfg.d_hex as u32,
            cfg.hex_blocks as u32,
            cfg.d_card as u32,
            cfg.attn_layers as u32,
            cfg.attn_heads as u32,
            cfg.d_trunk as u32,
            cfg.d_v as u32,
            OBS_HEX_DIM_V1 as u32,
            OBS_CARD_DIM_V1 as u32,
            OBS_OPP_DIM as u32,
            OBS_GLOBAL_DIM as u32,
            expected_v1 as u32,
            crc,
        ];
        for w in header {
            blob_v1.extend_from_slice(&w.to_le_bytes());
        }
        blob_v1.extend_from_slice(&payload);

        let net_v1 = HarmoniesNet::from_hrm1_bytes(&blob_v1).expect("load synthetic v1");
        assert_eq!(net_v1.version(), HRM1_VERSION_V1);
        assert_eq!(net_v1.obs_version(), OBS_VERSION_V1);
        let rt_v1 = net_v1.to_hrm1_bytes();
        assert_eq!(rt_v1, blob_v1, "v1 round-trip bytes must be identical");

        let net_v2 = HarmoniesNet::init_random(cfg, 0xCAFE_1234);
        assert_eq!(net_v2.version(), HRM1_VERSION_V2);
        assert_eq!(net_v2.obs_version(), OBS_VERSION_V2);

        // Verify v1 forward works in Full, Decision, Afterstate, and W8A8
        let st = GameState::new_game(GameConfig::new(2, BoardSide::SideB, false), &mut rng);
        let mut obs_v1 = ObsV1::zeroed();
        encode_obs_into_version(&st, true, false, net_v1.obs_version(), &mut obs_v1);
        let mut s_v1 = net_v1.make_scratch();
        let full_v1 = net_v1.forward(&obs_v1, false, &mut s_v1);
        let mut dec_v1 = NnOutput::zeroed();
        net_v1.forward_into_mode(&obs_v1, false, EvalMode::Decision { need_pmf: false }, &mut s_v1, &mut dec_v1);
        for a in 0..NUM_ACTIONS {
            if obs_v1.action_mask[a] != 0 {
                assert!((full_v1.policy_logits[a] - dec_v1.policy_logits[a]).abs() < 1e-4);
            }
        }
        let net_v1_q8 = net_v1.clone().with_int8(true);
        let mut q8_v1 = NnOutput::zeroed();
        net_v1_q8.forward_into_mode(&obs_v1, false, EvalMode::Decision { need_pmf: false }, &mut s_v1, &mut q8_v1);
        for p in 0..2 {
            assert!(q8_v1.v_dec_win[p].is_finite());
        }

        // Head-to-head v2 vs v1 CRN arena smoke test (1 seed = 2 games)
        let arena_cfg = ArenaConfig {
            game_config: GameConfig::with_expansions(2, BoardSide::SideB, false, true, false, false),
            num_seeds: 1,
            base_seed: 0x7777,
        };
        let mut bot_v2 = NnPolicyBot::new(&net_v2, 0.0);
        let mut bot_v1 = NnPolicyBot::new(&net_v1, 0.0);
        let res = run_crn_arena(arena_cfg, &mut bot_v2, &mut bot_v1);
        assert_eq!(res.games_played, 2);
    }

    #[test]
    fn w8a8_accuracy_on_real_checkpoint_if_present() {
        let path = std::path::Path::new(
            "../../.scratch/cloud_stage1/out_harmonies-s1-sl-warmstart-ppo/ppo_sl_base/best.hrm1",
        );
        let Ok(bytes) = std::fs::read(path) else {
            return;
        };
        let net_f32 = HarmoniesNet::from_hrm1_bytes(&bytes).expect("valid best.hrm1");
        let net_q8 = net_f32.clone().with_int8(true);
        let mut s_f32 = net_f32.make_scratch();
        let mut s_q8 = net_q8.make_scratch();
        let mut o_f32 = NnOutput::zeroed();
        let mut o_q8 = NnOutput::zeroed();

        let mut rng = Rng::new(0x1234_5678);
        let mut n_states = 0usize;
        let mut top1_agree = 0usize;
        let mut kl_sum = 0.0f64;
        let mut logit_mae_sum = 0.0f64;
        let mut logit_cnt = 0usize;
        let mut v_mae_sum = 0.0f64;
        let mut v_max = 0.0f32;

        for g in 0..12 {
            let mut st = GameState::new_game(GameConfig::new(2, BoardSide::SideA, false), &mut rng);
            for step in 0..80 {
                if st.phase == crate::state::Phase::GameOver {
                    break;
                }
                if st.phase == crate::state::Phase::AwaitingRefill {
                    st.apply_refill(&mut rng);
                    continue;
                }
                let mask = st.legal_actions();
                let legal: Vec<u16> = mask.iter().collect();
                if legal.is_empty() {
                    break;
                }
                if step >= 8 && legal.len() > 1 && n_states < 256 {
                    let obs = encode_obs_v1(&st, true, false);
                    net_f32.forward_into_mode(
                        &obs,
                        true,
                        EvalMode::Decision { need_pmf: false },
                        &mut s_f32,
                        &mut o_f32,
                    );
                    net_q8.forward_into_mode(
                        &obs,
                        true,
                        EvalMode::Decision { need_pmf: false },
                        &mut s_q8,
                        &mut o_q8,
                    );
                    let mut best_f = legal[0];
                    let mut best_q = legal[0];
                    let mut max_f = f32::NEG_INFINITY;
                    let mut max_q = f32::NEG_INFINITY;
                    for &a in &legal {
                        let lf = o_f32.policy_logits[a as usize];
                        let lq = o_q8.policy_logits[a as usize];
                        logit_mae_sum += (lf - lq).abs() as f64;
                        logit_cnt += 1;
                        if lf > max_f {
                            max_f = lf;
                            best_f = a;
                        }
                        if lq > max_q {
                            max_q = lq;
                            best_q = a;
                        }
                    }
                    if best_f == best_q {
                        top1_agree += 1;
                    }
                    // KL(p_f32 || p_q8)
                    let mut zf = 0.0f64;
                    let mut zq = 0.0f64;
                    for &a in &legal {
                        zf += ((o_f32.policy_logits[a as usize] - max_f) as f64).exp();
                        zq += ((o_q8.policy_logits[a as usize] - max_q) as f64).exp();
                    }
                    let mut kl = 0.0f64;
                    for &a in &legal {
                        let pf = ((o_f32.policy_logits[a as usize] - max_f) as f64).exp() / zf;
                        let pq = (((o_q8.policy_logits[a as usize] - max_q) as f64).exp() / zq).max(1e-12);
                        if pf > 1e-12 {
                            kl += pf * (pf / pq).ln();
                        }
                    }
                    kl_sum += kl;
                    let vd = (o_f32.v_dec_win[0] - o_q8.v_dec_win[0]).abs();
                    v_mae_sum += vd as f64;
                    v_max = v_max.max(vd);
                    n_states += 1;
                }
                let act = legal[(rng.next_u64() as usize) % legal.len()];
                st.apply_action(act);
            }
            if n_states >= 256 || g == 11 {
                break;
            }
        }
        let top1 = (top1_agree as f64) / (n_states as f64);
        let mean_kl = kl_sum / (n_states as f64);
        let logit_mae = logit_mae_sum / (logit_cnt as f64);
        let v_mae = v_mae_sum / (n_states as f64);
        println!(
            "W8A8 real best.hrm1 ({n_states} states): top1={:.2}%, KL={:.6}, logit_MAE={:.4}, v_MAE={:.5}, v_max={:.5}",
            top1 * 100.0,
            mean_kl,
            logit_mae,
            v_mae,
            v_max
        );
        assert!(top1 >= 0.90, "W8A8 top1 too low: {top1}");
        assert!(mean_kl < 0.05, "W8A8 KL too high: {mean_kl}");
        assert!(v_mae < 0.05, "W8A8 v_mae too high: {v_mae}");
    }
}
