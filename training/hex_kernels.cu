
// The CUDA path uses PTX casts so NVRTC needs no toolkit headers.
#ifdef __HIP_PLATFORM_AMD__
#include <hip/hip_fp16.h>
#else
#define __shfl_down(v, delta, width) __shfl_down_sync(0xffffffff, v, delta, width)
#define __shfl(v, lane, width) __shfl_sync(0xffffffff, v, lane, width)
#endif

#ifdef BF16
using scalar = unsigned short;
__device__ inline float read16(scalar x) { return __uint_as_float((unsigned)x << 16); }
__device__ inline scalar round16(float x) {
    unsigned u = __float_as_uint(x);
    if ((u & 0x7fffffff) > 0x7f800000) return 0x7fc0;
    return (u + 0x7fff + ((u >> 16) & 1)) >> 16;
}
#elif defined(__HIP_PLATFORM_AMD__)
using scalar = __half;
__device__ inline float read16(scalar x) { return __half2float(x); }
__device__ inline scalar round16(float x) { return __float2half(x); }
#else
using scalar = unsigned short;
__device__ inline float read16(scalar x) {
    float v;
    asm("cvt.f32.f16 %0, %1;" : "=f"(v) : "h"(x));
    return v;
}
__device__ inline scalar round16(float x) {
    scalar v;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(v) : "f"(x));
    return v;
}
#endif

// A BF16 neighbor sum near 8 has a half-ULP of 0.03125.
#ifdef BF16
using pooled = float;
__device__ inline pooled store_pool(float x) { return x; }
#else
using pooled = scalar;
__device__ inline pooled store_pool(float x) { return round16(x); }
#endif

extern "C" __global__ void hex_pre_pw1_fwd(
    const scalar* __restrict__ x,
    const scalar* __restrict__ ln_w,
    const scalar* __restrict__ ln_b,
    const scalar* __restrict__ dw_w,
    const unsigned char* __restrict__ side_idx,
    const unsigned char* __restrict__ nb_table,
    const unsigned char* __restrict__ hex_counts,
    pooled* __restrict__ cat_out,
    pooled* __restrict__ gp_in_out,
    float* __restrict__ ln_mean_out,
    float* __restrict__ ln_rstd_out,
    unsigned char* __restrict__ gp_max_idx_out,
    int B,
    int D,
    float eps
) {
    extern __shared__ float smem_y[]; // [26 * D] float (base: 10KB, med: 13KB, large: 19.5KB)
    const int b = blockIdx.x;
    if (b >= B) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int num_warps = blockDim.x >> 5;

    const int s = min((int)side_idx[b], 3);
    const int active_cnt = (int)hex_counts[s];
    const float inv_cnt = 1.0f / (float)active_cnt;

    const scalar* xb = x + (size_t)b * 26 * D;
    float* mean_b = ln_mean_out + (size_t)b * 26;
    float* rstd_b = ln_rstd_out + (size_t)b * 26;

    for (int h = warp_id; h < 26; h += num_warps) {
        if (h >= active_cnt) {
            if (lane == 0) { mean_b[h] = 0.0f; rstd_b[h] = 0.0f; }
            for (int d = lane; d < D; d += 32) smem_y[h * D + d] = 0.0f;
            continue;
        }
        const scalar* xh = xb + h * D;
        float sum = 0.0f, sum_sq = 0.0f;
        for (int d = lane; d < D; d += 32) {
            float v = read16(xh[d]);
            sum += v; sum_sq += v * v;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sum += __shfl_down(sum, off, 32);
            sum_sq += __shfl_down(sum_sq, off, 32);
        }
        float mean = __shfl(sum, 0, 32) / (float)D;
        float var = __shfl(sum_sq, 0, 32) / (float)D - mean * mean;
        float rstd = rsqrtf(fmaxf(var, 0.0f) + eps);
        if (lane == 0) { mean_b[h] = mean; rstd_b[h] = rstd; }
        for (int d = lane; d < D; d += 32) {
            float v = read16(xh[d]);
            float yn = (v - mean) * rstd * read16(ln_w[d]) + read16(ln_b[d]);
            smem_y[h * D + d] = yn;
        }
    }
    __syncthreads();

    const unsigned char* nb_s = nb_table + s * 156;
    pooled* cat_b = cat_out + (size_t)b * 26 * 3 * D;
    pooled* gp_b = gp_in_out + (size_t)b * 2 * D;
    unsigned char* max_idx_b = gp_max_idx_out + (size_t)b * D;

    const int d = tid;
    float w0 = read16(dw_w[0 * D + d]);
    float w1 = read16(dw_w[1 * D + d]);
    float w2 = read16(dw_w[2 * D + d]);
    float w3 = read16(dw_w[3 * D + d]);
    float w4 = read16(dw_w[4 * D + d]);
    float w5 = read16(dw_w[5 * D + d]);
    float w6 = read16(dw_w[6 * D + d]);

    float gp_sum = 0.0f;
    float gp_max = -1e30f;
    int gp_argmax = 0;

    for (int h = 0; h < 26; ++h) {
        float yh = smem_y[h * D + d];
        if (h < active_cnt) {
            gp_sum += yh;
            if (yh > gp_max) { gp_max = yh; gp_argmax = h; }
        }
        const unsigned char* nbh = nb_s + h * 6;
        float y0 = (nbh[0] < 26) ? smem_y[nbh[0] * D + d] : 0.0f;
        float y1 = (nbh[1] < 26) ? smem_y[nbh[1] * D + d] : 0.0f;
        float y2 = (nbh[2] < 26) ? smem_y[nbh[2] * D + d] : 0.0f;
        float y3 = (nbh[3] < 26) ? smem_y[nbh[3] * D + d] : 0.0f;
        float y4 = (nbh[4] < 26) ? smem_y[nbh[4] * D + d] : 0.0f;
        float y5 = (nbh[5] < 26) ? smem_y[nbh[5] * D + d] : 0.0f;

        float nb_sum = y0 + y1 + y2 + y3 + y4 + y5;
        float dw = yh * w0 + y0 * w1 + y1 * w2 + y2 * w3 + y3 * w4 + y4 * w5 + y5 * w6;

        pooled* dst = cat_b + h * (3 * D);
        dst[d] = store_pool(yh);
        dst[D + d] = store_pool(nb_sum);
        dst[2 * D + d] = store_pool(dw);
    }
    gp_b[d] = store_pool(gp_sum * inv_cnt);
    gp_b[D + d] = store_pool(gp_max);
    max_idx_b[d] = (unsigned char)gp_argmax;
}

extern "C" __global__ void hex_pre_pw1_bwd(
    const scalar* __restrict__ dcat,
    const scalar* __restrict__ dgp_in,
    const scalar* __restrict__ x,
    const scalar* __restrict__ ln_w,
    const scalar* __restrict__ ln_b,
    const scalar* __restrict__ dw_w,
    const float* __restrict__ ln_mean,
    const float* __restrict__ ln_rstd,
    const unsigned char* __restrict__ gp_max_idx,
    const unsigned char* __restrict__ side_idx,
    const unsigned char* __restrict__ nb_table,
    const unsigned char* __restrict__ rev_nb_table,
    const unsigned char* __restrict__ hex_counts,
    scalar* __restrict__ dx_out,
    float* __restrict__ part_grads, // [gridDim.x, 9, D]
    int B,
    int D
) {
    // Channel-private until the warp reduction over channels.
    extern __shared__ scalar smem_h[];
    scalar* smem_y   = smem_h;             // reused for dyw
    scalar* smem_dns = smem_h + 26 * D;
    scalar* smem_ddw = smem_h + 52 * D;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int num_warps = blockDim.x >> 5;

    float acc_dln_w = 0.0f, acc_dln_b = 0.0f;
    float acc_ddw0 = 0.0f, acc_ddw1 = 0.0f, acc_ddw2 = 0.0f, acc_ddw3 = 0.0f;
    float acc_ddw4 = 0.0f, acc_ddw5 = 0.0f, acc_ddw6 = 0.0f;

    const float w0 = read16(dw_w[0 * D + tid]);
    const float w1 = read16(dw_w[1 * D + tid]);
    const float w2 = read16(dw_w[2 * D + tid]);
    const float w3 = read16(dw_w[3 * D + tid]);
    const float w4 = read16(dw_w[4 * D + tid]);
    const float w5 = read16(dw_w[5 * D + tid]);
    const float w6 = read16(dw_w[6 * D + tid]);
    const float lw = read16(ln_w[tid]);
    const float lb = read16(ln_b[tid]);

    for (int b = blockIdx.x; b < B; b += gridDim.x) {
        const int s = min((int)side_idx[b], 3);
        const int active_cnt = (int)hex_counts[s];
        const float inv_cnt = 1.0f / (float)active_cnt;

        const scalar* xb = x + (size_t)b * 26 * D;
        const scalar* dcat_b = dcat + (size_t)b * 26 * 3 * D;
        const scalar* dgp_b = dgp_in + (size_t)b * 2 * D;
        const float* mean_b = ln_mean + (size_t)b * 26;
        const float* rstd_b = ln_rstd + (size_t)b * 26;
        const unsigned char* max_idx_b = gp_max_idx + (size_t)b * D;
        scalar* dxb = dx_out + (size_t)b * 26 * D;

        for (int h = 0; h < 26; ++h) {
            const scalar* dc = dcat_b + h * (3 * D);
            smem_dns[h * D + tid] = dc[D + tid];
            smem_ddw[h * D + tid] = dc[2 * D + tid];
            if (h < active_cnt) {
                float xhat = (read16(xb[h * D + tid]) - mean_b[h]) * rstd_b[h];
                smem_y[h * D + tid] = round16(xhat * lw + lb);
            } else {
                smem_y[h * D + tid] = round16(0.0f);
            }
        }

        const unsigned char* nb_s = nb_table + s * 156;
        for (int h = 0; h < 26; ++h) {
            float d_dw_h = read16(smem_ddw[h * D + tid]);
            float yh = read16(smem_y[h * D + tid]);
            const unsigned char* nbh = nb_s + h * 6;
            acc_ddw0 += d_dw_h * yh;
            if (nbh[0] < 26) acc_ddw1 += d_dw_h * read16(smem_y[nbh[0] * D + tid]);
            if (nbh[1] < 26) acc_ddw2 += d_dw_h * read16(smem_y[nbh[1] * D + tid]);
            if (nbh[2] < 26) acc_ddw3 += d_dw_h * read16(smem_y[nbh[2] * D + tid]);
            if (nbh[3] < 26) acc_ddw4 += d_dw_h * read16(smem_y[nbh[3] * D + tid]);
            if (nbh[4] < 26) acc_ddw5 += d_dw_h * read16(smem_y[nbh[4] * D + tid]);
            if (nbh[5] < 26) acc_ddw6 += d_dw_h * read16(smem_y[nbh[5] * D + tid]);
        }

        const unsigned char* rnb_s = rev_nb_table + s * 156;
        float dgp_mean = read16(dgp_b[tid]) * inv_cnt;
        float dgp_max = read16(dgp_b[D + tid]);
        int argmax_h = (int)max_idx_b[tid];

        for (int h = 0; h < 26; ++h) {
            if (h >= active_cnt) {
                smem_y[h * D + tid] = round16(0.0f);
                continue;
            }
            const scalar* dc = dcat_b + h * (3 * D);
            float dy = read16(dc[tid])
                     + read16(smem_ddw[h * D + tid]) * w0
                     + dgp_mean
                     + ((h == argmax_h) ? dgp_max : 0.0f);

            const unsigned char* rnbh = rnb_s + h * 6;
            if (rnbh[0] < 26) dy += read16(smem_dns[rnbh[0] * D + tid]) + read16(smem_ddw[rnbh[0] * D + tid]) * w1;
            if (rnbh[1] < 26) dy += read16(smem_dns[rnbh[1] * D + tid]) + read16(smem_ddw[rnbh[1] * D + tid]) * w2;
            if (rnbh[2] < 26) dy += read16(smem_dns[rnbh[2] * D + tid]) + read16(smem_ddw[rnbh[2] * D + tid]) * w3;
            if (rnbh[3] < 26) dy += read16(smem_dns[rnbh[3] * D + tid]) + read16(smem_ddw[rnbh[3] * D + tid]) * w4;
            if (rnbh[4] < 26) dy += read16(smem_dns[rnbh[4] * D + tid]) + read16(smem_ddw[rnbh[4] * D + tid]) * w5;
            if (rnbh[5] < 26) dy += read16(smem_dns[rnbh[5] * D + tid]) + read16(smem_ddw[rnbh[5] * D + tid]) * w6;

            float xhat = (read16(xb[h * D + tid]) - mean_b[h]) * rstd_b[h];
            acc_dln_b += dy;
            acc_dln_w += dy * xhat;
            smem_y[h * D + tid] = round16(dy * lw);
        }

        __syncthreads();

        // 4. LayerNorm backward per hex (1 warp per hex)
        for (int h = warp_id; h < 26; h += num_warps) {
            scalar* dxh = dxb + h * D;
            if (h >= active_cnt) {
                for (int d = lane; d < D; d += 32) dxh[d] = round16(0.0f);
                continue;
            }
            const scalar* xh = xb + h * D;
            float mean = mean_b[h];
            float rstd = rstd_b[h];
            float sum_dyw = 0.0f, sum_dyw_xhat = 0.0f;
            for (int d = lane; d < D; d += 32) {
                float dyw = read16(smem_y[h * D + d]);
                float xhat = (read16(xh[d]) - mean) * rstd;
                sum_dyw += dyw;
                sum_dyw_xhat += dyw * xhat;
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                sum_dyw += __shfl_down(sum_dyw, off, 32);
                sum_dyw_xhat += __shfl_down(sum_dyw_xhat, off, 32);
            }
            float m1 = __shfl(sum_dyw, 0, 32) / (float)D;
            float m2 = __shfl(sum_dyw_xhat, 0, 32) / (float)D;
            for (int d = lane; d < D; d += 32) {
                float dyw = read16(smem_y[h * D + d]);
                float xhat = (read16(xh[d]) - mean) * rstd;
                dxh[d] = round16(rstd * (dyw - m1 - xhat * m2));
            }
        }
        if (b + gridDim.x < B) __syncthreads();
    }

    float* pg = part_grads + (size_t)blockIdx.x * 9 * D;
    pg[0 * D + tid] = acc_dln_w;
    pg[1 * D + tid] = acc_dln_b;
    pg[2 * D + tid] = acc_ddw0;
    pg[3 * D + tid] = acc_ddw1;
    pg[4 * D + tid] = acc_ddw2;
    pg[5 * D + tid] = acc_ddw3;
    pg[6 * D + tid] = acc_ddw4;
    pg[7 * D + tid] = acc_ddw5;
    pg[8 * D + tid] = acc_ddw6;
}

extern "C" __global__ void add_bcast_silu_fwd(
    const scalar* __restrict__ a,
    const float* __restrict__ b_vec,
    scalar* __restrict__ out,
    int B, int N, int D
) {
    const int b = blockIdx.x;
    const int d = threadIdx.x;
    if (b >= B || d >= D) return;
    float bv = b_vec[(size_t)b * D + d];
    const scalar* ab = a + (size_t)b * N * D + d;
    scalar* ob = out + (size_t)b * N * D + d;
    for (int n = 0; n < N; ++n) {
        float z = read16(ab[n * D]) + bv;
        float s = 1.0f / (1.0f + expf(-z));
        ob[n * D] = round16(z * s);
    }
}

extern "C" __global__ void add_bcast_silu_bwd(
    const scalar* __restrict__ dout,
    const scalar* __restrict__ a,
    const float* __restrict__ b_vec,
    scalar* __restrict__ da,
    float* __restrict__ db_vec,
    int B, int N, int D
) {
    const int b = blockIdx.x;
    const int d = threadIdx.x;
    if (b >= B || d >= D) return;
    float bv = b_vec[(size_t)b * D + d];
    const scalar* dob = dout + (size_t)b * N * D + d;
    const scalar* ab = a + (size_t)b * N * D + d;
    scalar* dab = da + (size_t)b * N * D + d;
    float sum_db = 0.0f;
    for (int n = 0; n < N; ++n) {
        float z = read16(ab[n * D]) + bv;
        float s = 1.0f / (1.0f + expf(-z));
        float dsilu = s * (1.0f + z * (1.0f - s));
        float dz = read16(dob[n * D]) * dsilu;
        dab[n * D] = round16(dz);
        sum_db += dz;
    }
    db_vec[(size_t)b * D + d] = sum_db;
}
