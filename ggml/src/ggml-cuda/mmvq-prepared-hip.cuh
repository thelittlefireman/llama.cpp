#pragma once

#if defined(GGML_USE_HIP)

#include "vecdotq.cuh"

namespace mmvq_prepared {

static __device__ __forceinline__ float dot_q8_0(
        const int (&v)[VDR_Q8_0_Q8_1_MMVQ], const float d, const block_q8_1 * y, const int iqs8) {
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < VDR_Q8_0_Q8_1_MMVQ; ++i) {
        sumi = ggml_cuda_dp4a(v[i], get_int_b4(y->qs, iqs8 + i), sumi);
    }
    return d * __low2float(y->ds) * sumi;
}

static __device__ __forceinline__ float dot_q3_K(
        const int (&vl)[VDR_Q3_K_Q8_1_MMVQ], const int (&vh)[VDR_Q3_K_Q8_1_MMVQ], const int (&scales)[3],
        const float d, const block_q8_1 * y, const int bq8_offset, const int iqs8) {
    float sumf = 0.0f;
#pragma unroll
    for (int i = 0; i < QR3_K; ++i) {
        const int sc_low  = (scales[i/2] >> (16*(i%2))) & 0x0F;
        const int sc_high = (scales[2] >> (16*(i%2) + 2*(i/2))) & 0x03;
        const int sc = (sc_low | (sc_high << 4)) - 32;
        int sumi = 0;
        const float d8 = __low2float(y[bq8_offset + i].ds);
#pragma unroll
        for (int j = 0; j < VDR_Q3_K_Q8_1_MMVQ; ++j) {
            const int u = get_int_b4(y[bq8_offset + i].qs, iqs8 + j);
            const int vil = (vl[j] >> (2*i)) & 0x03030303;
            const int vih = ((vh[j] >> i) << 2) & 0x04040404;
            sumi = ggml_cuda_dp4a(vil | vih, u, sumi);
            sumi = ggml_cuda_dp4a(0xFCFCFCFC, u, sumi);
        }
        sumf += d8 * (sumi * sc);
    }
    return d*sumf;
}

static __device__ __forceinline__ float dot_q5_K(
        const int (&vl)[2], const int (&vh)[2], const uint8_t * sc, const uint8_t * m, const float2 dm,
        const block_q8_1 * y, const int bq8_offset, const int iqs8) {
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < QR5_K; ++i) {
        const float d8 = __low2float(y[bq8_offset + i].ds);
        const int * q8 = (const int *) y[bq8_offset + i].qs + iqs8;
        const int u0 = q8[0];
        const int u1 = q8[4];
        const int vl0i = (vl[0] >> (4*i)) & 0x0F0F0F0F;
        const int vl1i = (vl[1] >> (4*i)) & 0x0F0F0F0F;
        const int vh0i = ((vh[0] >> i) << 4) & 0x10101010;
        const int vh1i = ((vh[1] >> i) << 4) & 0x10101010;
        const int dot1 = ggml_cuda_dp4a(vl0i | vh0i, u0, ggml_cuda_dp4a(vl1i | vh1i, u1, 0));
        const int dot2 = ggml_cuda_dp4a(0x01010101, u0, ggml_cuda_dp4a(0x01010101, u1, 0));
        sumf_d += d8 * (dot1 * sc[i]);
        sumf_m += d8 * (dot2 * m[i]);
    }
    return dm.x*sumf_d - dm.y*sumf_m;
}

// shared by the 4-bit lookup formats, v0/v1 hold the table-decoded weight words
template <int n>
static __device__ __forceinline__ float dot_table(
        const int (&v0)[n], const int (&v1)[n], const int ls, const float d,
        const block_q8_1 * y, const int iqs8) {
    const int * q8 = (const int *) y->qs + iqs8;
    int sumi = 0;
#pragma unroll
    for (int l = 0; l < n; ++l) {
        sumi = ggml_cuda_dp4a(v0[l], q8[l + 0], sumi);
        sumi = ggml_cuda_dp4a(v1[l], q8[l + 4], sumi);
    }
    return d * __low2float(y->ds) * (sumi * ls);
}

static __device__ __forceinline__ float dot_iq3_s(
        const int (&grid_l)[4], const int (&grid_h)[4], const int ls, const float d, const block_q8_1 * y) {
    int sumi = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int u0 = get_int_b4(y->qs, l0 + 0);
        const int u1 = get_int_b4(y->qs, l0 + 1);
        sumi = ggml_cuda_dp4a(grid_l[l0/2], u0, sumi);
        sumi = ggml_cuda_dp4a(grid_h[l0/2], u1, sumi);
    }
    return d * __low2float(y->ds) * (sumi * ls);
}

static __device__ __forceinline__ float dot_q4_0(
        const int (&v)[VDR_Q4_0_Q8_1_MMVQ], const float d, const block_q8_1 * y, const int iqs) {
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < VDR_Q4_0_Q8_1_MMVQ; ++i) {
        const int u0 = get_int_b4(y->qs, iqs + i);
        const int u1 = get_int_b4(y->qs, iqs + i + QI4_0);
        sumi = ggml_cuda_dp4a((v[i] >> 0) & 0x0F0F0F0F, u0, sumi);
        sumi = ggml_cuda_dp4a((v[i] >> 4) & 0x0F0F0F0F, u1, sumi);
    }
    const float2 ds8f = __half22float2(y->ds);
    return d * (sumi * ds8f.x - (8*VDR_Q4_0_Q8_1_MMVQ/QI4_0) * ds8f.y);
}

static __device__ __forceinline__ float dot_q4_1(
        const int (&v)[VDR_Q4_1_Q8_1_MMVQ], const float2 dm, const block_q8_1 * y, const int iqs) {
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < VDR_Q4_1_Q8_1_MMVQ; ++i) {
        const int u0 = get_int_b4(y->qs, iqs + i);
        const int u1 = get_int_b4(y->qs, iqs + i + QI4_1);
        sumi = ggml_cuda_dp4a((v[i] >> 0) & 0x0F0F0F0F, u0, sumi);
        sumi = ggml_cuda_dp4a((v[i] >> 4) & 0x0F0F0F0F, u1, sumi);
    }
    const float2 ds8f = __half22float2(y->ds);
    return sumi * (dm.x * ds8f.x) + (dm.y * ds8f.y) / (QI8_1 / (VDR_Q4_1_Q8_1_MMVQ * QR4_1));
}

static __device__ __forceinline__ float dot_q5_0(
        const int (&vl)[VDR_Q5_0_Q8_1_MMVQ], const int (&vh)[VDR_Q5_0_Q8_1_MMVQ],
        const float d, const block_q8_1 * y, const int iqs) {
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < VDR_Q5_0_Q8_1_MMVQ; ++i) {
        const int u0 = get_int_b4(y->qs, iqs + i);
        const int u1 = get_int_b4(y->qs, iqs + i + QI5_0);
        int vi0 = (vl[i] >> 0) & 0x0F0F0F0F;
        vi0 |= (vh[i] <<  4) & 0x00000010;
        vi0 |= (vh[i] << 11) & 0x00001000;
        vi0 |= (vh[i] << 18) & 0x00100000;
        vi0 |= (vh[i] << 25) & 0x10000000;
        sumi = ggml_cuda_dp4a(vi0, u0, sumi);
        int vi1 = (vl[i] >> 4) & 0x0F0F0F0F;
        vi1 |= (vh[i] >> 12) & 0x00000010;
        vi1 |= (vh[i] >>  5) & 0x00001000;
        vi1 |= (vh[i] <<  2) & 0x00100000;
        vi1 |= (vh[i] <<  9) & 0x10000000;
        sumi = ggml_cuda_dp4a(vi1, u1, sumi);
    }
    const float2 ds8f = __half22float2(y->ds);
    return d * (sumi * ds8f.x - (16*VDR_Q5_0_Q8_1_MMVQ/QI5_0) * ds8f.y);
}

static __device__ __forceinline__ float dot_q5_1(
        const int (&vl)[VDR_Q5_1_Q8_1_MMVQ], const int (&vh)[VDR_Q5_1_Q8_1_MMVQ],
        const float2 dm, const block_q8_1 * y, const int iqs) {
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < VDR_Q5_1_Q8_1_MMVQ; ++i) {
        const int u0 = get_int_b4(y->qs, iqs + i);
        const int u1 = get_int_b4(y->qs, iqs + i + QI5_1);
        int vi0 = (vl[i] >> 0) & 0x0F0F0F0F;
        vi0 |= (vh[i] <<  4) & 0x00000010;
        vi0 |= (vh[i] << 11) & 0x00001000;
        vi0 |= (vh[i] << 18) & 0x00100000;
        vi0 |= (vh[i] << 25) & 0x10000000;
        sumi = ggml_cuda_dp4a(vi0, u0, sumi);
        int vi1 = (vl[i] >> 4) & 0x0F0F0F0F;
        vi1 |= (vh[i] >> 12) & 0x00000010;
        vi1 |= (vh[i] >>  5) & 0x00001000;
        vi1 |= (vh[i] <<  2) & 0x00100000;
        vi1 |= (vh[i] <<  9) & 0x10000000;
        sumi = ggml_cuda_dp4a(vi1, u1, sumi);
    }
    const float2 ds8f = __half22float2(y->ds);
    return sumi * (dm.x * ds8f.x) + (dm.y * ds8f.y) / (QI8_1 / (VDR_Q5_1_Q8_1_MMVQ * QR5_1));
}

static __device__ __forceinline__ float dot_q2_K(
        const int (&v)[VDR_Q2_K_Q8_1_MMVQ], const int (&scales)[2], const float2 dm,
        const block_q8_1 * y, const int bq8_offset, const int iqs8) {
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < QR2_K; ++i) {
        const int sc = scales[i/2] >> (16*(i%2));
        int sumi_d = 0;
        int sumi_m = 0;
        const float d8 = __low2float(y[bq8_offset + i].ds);
#pragma unroll
        for (int j = 0; j < VDR_Q2_K_Q8_1_MMVQ; ++j) {
            const int u = get_int_b4(y[bq8_offset + i].qs, iqs8 + j);
            const int vi = (v[j] >> (2*i)) & 0x03030303;
            sumi_d = ggml_cuda_dp4a(vi, u, sumi_d);
            sumi_m = ggml_cuda_dp4a(0x01010101, u, sumi_m);
        }
        sumf_d += d8 * (sumi_d * (sc & 0xF));
        sumf_m += d8 * (sumi_m * ((sc >> 4) & 0xF));
    }
    return dm.x*sumf_d - dm.y*sumf_m;
}

static __device__ __forceinline__ float dot_nvfp4(
        const int2 (&v0)[VDR_NVFP4_Q8_1_MMVQ/2], const int2 (&v1)[VDR_NVFP4_Q8_1_MMVQ/2],
        const int (&sc)[VDR_NVFP4_Q8_1_MMVQ/2], const block_q8_1 * y, const int iqs) {
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < VDR_NVFP4_Q8_1_MMVQ/2; ++i) {
        const int is = (iqs + 2*i) >> 1;
        const block_q8_1 * yb = y + (is >> 1);
        const int i8 = (is & 1) << 2;
        int sumi = ggml_cuda_dp4a(v0[i].x, get_int_b4(yb->qs, i8 + 0), 0);
        sumi = ggml_cuda_dp4a(v0[i].y, get_int_b4(yb->qs, i8 + 2), sumi);
        sumi = ggml_cuda_dp4a(v1[i].x, get_int_b4(yb->qs, i8 + 1), sumi);
        sumi = ggml_cuda_dp4a(v1[i].y, get_int_b4(yb->qs, i8 + 3), sumi);
        const float d = ggml_cuda_ue4m3_to_fp32(sc[i]) * __low2float(yb->ds);
        sum += d * float(sumi);
    }
    return sum;
}

template <ggml_type type>
static __device__ __forceinline__ void step(
        const void * x, const block_q8_1 * y, const int weight_idx, const int kbx,
        const uint32_t stride_y, const int valid_cols, const int iqs, float (&sum)[4][1]) {
    if constexpr (type == GGML_TYPE_Q8_0) {
        const int iqs8 = iqs % QI8_1;
        const block_q8_0 * bx = (const block_q8_0 *) x + weight_idx;
        int v[VDR_Q8_0_Q8_1_MMVQ];
#pragma unroll
        for (int j = 0; j < VDR_Q8_0_Q8_1_MMVQ; ++j) {
            v[j] = get_int_b2(bx->qs, iqs8 + j);
        }
        const float d = __half2float(bx->d);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (j < valid_cols) {
                sum[j][0] += dot_q8_0(v, d,
                    y + j*stride_y + kbx*(QK8_0/QK8_1), iqs8);
            }
        }
    } else if constexpr (type == GGML_TYPE_Q3_K) {
        const int bq8_offset = QR3_K*(iqs/(QI3_K/2));
        const int iqs8 = iqs % QI8_1;
        const int sc_shift = 8*(iqs8/(QI8_1/2)) + 4*(iqs/(QI3_K/2));
        const block_q3_K * bx = (const block_q3_K *) x + weight_idx;
        int vl[VDR_Q3_K_Q8_1_MMVQ];
        int vh[VDR_Q3_K_Q8_1_MMVQ];
#pragma unroll
        for (int j = 0; j < VDR_Q3_K_Q8_1_MMVQ; ++j) {
            vl[j] = get_int_b2(bx->qs, iqs + j);
            vh[j] = get_int_b2(bx->hmask, iqs8 + j) >> bq8_offset;
        }
        int scales[3];
#pragma unroll
        for (int l = 0; l < 3; ++l) {
            scales[l] = get_int_b2(bx->scales, l) >> sc_shift;
        }
        const float d = bx->d;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (j < valid_cols) {
                sum[j][0] += dot_q3_K(vl, vh, scales, d,
                    y + j*stride_y + kbx*(QK_K/QK8_1), bq8_offset, iqs8);
            }
        }
    } else if constexpr (type == GGML_TYPE_Q5_K) {
        const int bq8_offset = QR5_K*((iqs/2)/(QI8_1/2));
        const int iqs8 = (iqs/2)%4;
        const int scale_idx = (bq8_offset/2) & 1;
        const uint32_t hi = (uint32_t) -(int32_t) (bq8_offset/2 >= 2);
        const block_q5_K * bx = (const block_q5_K *) x + weight_idx;
        const int * ql = (const int *) (bx->qs + 16*bq8_offset + 4*iqs8);
        const int * qh = (const int *) (bx->qh + 4*iqs8);
        int vl[2];
        int vh[2];
        vl[0] = ql[0];
        vl[1] = ql[4];
        vh[0] = qh[0] >> bq8_offset;
        vh[1] = qh[4] >> bq8_offset;
        const uint16_t * scales = (const uint16_t *) bx->scales;
        const uint32_t s0 = scales[scale_idx + 0];
        const uint32_t s2 = scales[scale_idx + 2];
        const uint32_t s4 = scales[scale_idx + 4];
        uint16_t aux[2];
        aux[0] = (uint16_t) (((s0 & 0x3f3f) & ~hi) | (((s4 & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
        aux[1] = (uint16_t) (((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
        const uint8_t * sc = (const uint8_t *) aux;
        const uint8_t * m = sc + 2;
        const float2 dm = __half22float2(bx->dm);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (j < valid_cols) {
                sum[j][0] += dot_q5_K(vl, vh, sc, m, dm,
                    y + j*stride_y + kbx*(QK_K/QK8_1), bq8_offset, iqs8);
            }
        }
    } else if constexpr (type == GGML_TYPE_IQ4_NL) {
        const int iqs8 = iqs % QI8_1;
        const block_iq4_nl * bx = (const block_iq4_nl *) x + weight_idx;
        int v0[VDR_IQ4_NL_Q8_1_MMVQ];
        int v1[VDR_IQ4_NL_Q8_1_MMVQ];
#pragma unroll
        for (int l = 0; l < VDR_IQ4_NL_Q8_1_MMVQ; ++l) {
            const int2 v = get_int_from_table_16(get_int_b2(bx->qs, iqs8 + l), kvalues_iq4nl);
            v0[l] = v.x;
            v1[l] = v.y;
        }
        const float d = __half2float(bx->d);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (j < valid_cols) {
                sum[j][0] += dot_table(v0, v1, 1, d,
                    y + j*stride_y + kbx*(QK4_NL/QK8_1), iqs8);
            }
        }
    } else if constexpr (type == GGML_TYPE_IQ4_XS) {
        const block_iq4_xs * bx = (const block_iq4_xs *) x + weight_idx;
        int v0[4];
        int v1[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int2 v = get_int_from_table_16(get_int_b4(bx->qs, iqs + j), kvalues_iq4nl);
            v0[j] = v.x;
            v1[j] = v.y;
        }
        const int ls = ((bx->scales_l[iqs/8] >> (iqs & 0x04)) & 0x0F) | (((bx->scales_h >> (iqs/2)) & 0x03) << 4);
        const float d = __half2float(bx->d);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (j < valid_cols) {
                sum[j][0] += dot_table(v0, v1, ls - 32, d,
                    y + j*stride_y + kbx*(QK_K/QK8_1) + iqs/4, 0);
            }
        }
    } else if constexpr (type == GGML_TYPE_IQ3_S) {
        const block_iq3_s * bx = (const block_iq3_s *) x + weight_idx;
        const int2 qs_packed = make_int2(get_int_b2(bx->qs, iqs + 0), get_int_b2(bx->qs, iqs + 1));
        const uint8_t * qs = (const uint8_t *) &qs_packed;
        const int qh = bx->qh[iqs/2];
        const int signs_packed_32 = get_int_b2(bx->signs, iqs/2);
        const uint8_t * signs_packed_8 = (const uint8_t *) &signs_packed_32;
        int grid_l[4];
        int grid_h[4];
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const int2 grid_pos = make_int2(
                iq3s_grid[qs[l0 + 0] | ((qh << (8 - l0)) & 0x100)],
                iq3s_grid[qs[l0 + 1] | ((qh << (7 - l0)) & 0x100)]);
            const int signs0 = __vcmpne4(((signs_packed_8[l0/2] & 0x03) << 7) | ((signs_packed_8[l0/2] & 0x0C) << 21), 0x00000000);
            const int signs1 = __vcmpne4(((signs_packed_8[l0/2] & 0x30) << 3) | ((signs_packed_8[l0/2] & 0xC0) << 17), 0x00000000);
            grid_l[l0/2] = __vsub4(grid_pos.x ^ signs0, signs0);
            grid_h[l0/2] = __vsub4(grid_pos.y ^ signs1, signs1);
        }
        const int ls = 1 + 2*((bx->scales[iqs/4] >> ((iqs << 1) & 0x04)) & 0x0F);
        const float d = __half2float(bx->d);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (j < valid_cols) {
                sum[j][0] += dot_iq3_s(grid_l, grid_h, ls, d,
                    y + j*stride_y + kbx*(QK_K/QK8_1) + iqs/2);
            }
        }
    } else if constexpr (type == GGML_TYPE_Q4_0) {
        const block_q4_0 * bx = (const block_q4_0 *) x + weight_idx;
        int v[VDR_Q4_0_Q8_1_MMVQ];
#pragma unroll
        for (int i = 0; i < VDR_Q4_0_Q8_1_MMVQ; ++i) {
            v[i] = get_int_b2(bx->qs, iqs + i);
        }
        const float d = __half2float(bx->d);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (j < valid_cols) {
                sum[j][0] += dot_q4_0(v, d,
                    y + j*stride_y + kbx*(QK4_0/QK8_1), iqs);
            }
        }
    } else if constexpr (type == GGML_TYPE_Q4_1) {
        const block_q4_1 * bx = (const block_q4_1 *) x + weight_idx;
        int v[VDR_Q4_1_Q8_1_MMVQ];
#pragma unroll
        for (int i = 0; i < VDR_Q4_1_Q8_1_MMVQ; ++i) {
            v[i] = get_int_b4(bx->qs, iqs + i);
        }
        const float2 dm = __half22float2(bx->dm);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (j < valid_cols) {
                sum[j][0] += dot_q4_1(v, dm,
                    y + j*stride_y + kbx*(QK4_1/QK8_1), iqs);
            }
        }
    } else if constexpr (type == GGML_TYPE_Q5_0) {
        const block_q5_0 * bx = (const block_q5_0 *) x + weight_idx;
        int vl[VDR_Q5_0_Q8_1_MMVQ];
        int vh[VDR_Q5_0_Q8_1_MMVQ];
#pragma unroll
        for (int i = 0; i < VDR_Q5_0_Q8_1_MMVQ; ++i) {
            vl[i] = get_int_b2(bx->qs, iqs + i);
            vh[i] = get_int_b2(bx->qh, 0) >> (4 * (iqs + i));
        }
        const float d = __half2float(bx->d);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (j < valid_cols) {
                sum[j][0] += dot_q5_0(vl, vh, d,
                    y + j*stride_y + kbx*(QK5_0/QK8_1), iqs);
            }
        }
    } else if constexpr (type == GGML_TYPE_Q5_1) {
        const block_q5_1 * bx = (const block_q5_1 *) x + weight_idx;
        int vl[VDR_Q5_1_Q8_1_MMVQ];
        int vh[VDR_Q5_1_Q8_1_MMVQ];
#pragma unroll
        for (int i = 0; i < VDR_Q5_1_Q8_1_MMVQ; ++i) {
            vl[i] = get_int_b4(bx->qs, iqs + i);
            vh[i] = get_int_b4(bx->qh, 0) >> (4 * (iqs + i));
        }
        const float2 dm = __half22float2(bx->dm);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (j < valid_cols) {
                sum[j][0] += dot_q5_1(vl, vh, dm,
                    y + j*stride_y + kbx*(QK5_1/QK8_1), iqs);
            }
        }
    } else if constexpr (type == GGML_TYPE_Q2_K) {
        const int bq8_offset = QR2_K*(iqs/QI8_1);
        const int iqs8 = iqs % QI8_1;
        const int sc_shift = 8*(iqs8/(QI8_1/2));
        const block_q2_K * bx = (const block_q2_K *) x + weight_idx;
        int v[VDR_Q2_K_Q8_1_MMVQ];
#pragma unroll
        for (int j = 0; j < VDR_Q2_K_Q8_1_MMVQ; ++j) {
            v[j] = get_int_b4(bx->qs, iqs + j);
        }
        int scales[2];
        scales[0] = get_int_b4(bx->scales, 2*(iqs/QI8_1) + 0) >> sc_shift;
        scales[1] = get_int_b4(bx->scales, 2*(iqs/QI8_1) + 1) >> sc_shift;
        const float2 dm = __half22float2(bx->dm);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (j < valid_cols) {
                sum[j][0] += dot_q2_K(v, scales, dm,
                    y + j*stride_y + kbx*(QK_K/QK8_1), bq8_offset, iqs8);
            }
        }
    } else if constexpr (type == GGML_TYPE_MXFP4) {
        const block_mxfp4 * bx = (const block_mxfp4 *) x + weight_idx;
        int v0[VDR_MXFP4_Q8_1_MMVQ];
        int v1[VDR_MXFP4_Q8_1_MMVQ];
#pragma unroll
        for (int l = 0; l < VDR_MXFP4_Q8_1_MMVQ; ++l) {
            const int2 v = get_int_from_table_16(get_int_b1(bx->qs, iqs + l), kvalues_mxfp4);
            v0[l] = v.x;
            v1[l] = v.y;
        }
        const float d = ggml_cuda_e8m0_to_fp32(bx->e) * 0.5f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (j < valid_cols) {
                sum[j][0] += dot_table(v0, v1, 1, d,
                    y + j*stride_y + kbx*(QK_MXFP4/QK8_1), iqs);
            }
        }
    } else if constexpr (type == GGML_TYPE_NVFP4) {
        // NVFP4 blocks cover QK_NVFP4 values with a UE4M3 scale per 16-value sub-block
        const block_nvfp4 * bx = (const block_nvfp4 *) x + weight_idx;
        int2 v0[VDR_NVFP4_Q8_1_MMVQ/2];
        int2 v1[VDR_NVFP4_Q8_1_MMVQ/2];
        int sc[VDR_NVFP4_Q8_1_MMVQ/2];
#pragma unroll
        for (int i = 0; i < VDR_NVFP4_Q8_1_MMVQ/2; ++i) {
            const int iqs0 = iqs + 2*i;
            v0[i] = get_int_from_table_16(get_int_b4(bx->qs, iqs0 + 0), kvalues_mxfp4);
            v1[i] = get_int_from_table_16(get_int_b4(bx->qs, iqs0 + 1), kvalues_mxfp4);
            sc[i] = bx->d[iqs0 >> 1];
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (j < valid_cols) {
                sum[j][0] += dot_nvfp4(v0, v1, sc,
                    y + j*stride_y + kbx*(QK_NVFP4/QK8_1), iqs);
            }
        }
    } else {
        static_assert(type != type, "unsupported prepared MMVQ type");
    }
}

} // namespace mmvq_prepared

#endif // defined(GGML_USE_HIP)
