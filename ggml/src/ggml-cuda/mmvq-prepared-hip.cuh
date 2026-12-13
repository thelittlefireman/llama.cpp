#pragma once

#if defined(GGML_USE_HIP)

#include "vecdotq.cuh"

namespace mmvq_prepared {

struct q8_1_packed_dot_rhs {
    const block_q8_1 * block;
    int iqs;

    __device__ __forceinline__ int operator[](int i) const { return get_int_b4(block->qs, iqs + i); }
    __device__ __forceinline__ float scale() const { return __low2float(block->ds); }
};

static __device__ __forceinline__ float dot_q8_0(
        const int (&v)[VDR_Q8_0_Q8_1_MMVQ], const float d, const block_q8_1 * y, const int iqs8) {
    return vec_dot_q8_0_q8_1_impl<float, VDR_Q8_0_Q8_1_MMVQ>(v, q8_1_packed_dot_rhs{y, iqs8}, d);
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
                sum[j][0] += vec_dot_q3_K_q8_1_impl_mmvq<true>(vl, vh, nullptr, scales, d, nullptr,
                    y + j*stride_y + kbx*(QK_K/QK8_1) + bq8_offset, iqs8);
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
                sum[j][0] += vec_dot_q5_K_q8_1_impl_vmmq<true>(vl, vh, nullptr, sc, m, dm, nullptr,
                    y + j*stride_y + kbx*(QK_K/QK8_1), bq8_offset, iqs8);
            }
        }
    } else if constexpr (type == GGML_TYPE_IQ4_NL) {
        vec_dot_iq4_nl_q8_1<4>(x, y + kbx*(QK4_NL/QK8_1), weight_idx, iqs % QI8_1, stride_y, valid_cols, sum);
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
                const block_q8_1 * yj = y + j*stride_y + kbx*(QK_K/QK8_1) + iqs/4;
                const int sumi = vec_dot_iq4_xs_q8_1_sum<true>(nullptr, yj, iqs, v0, v1);
                sum[j][0] += d * __low2float(yj->ds) * (sumi * (ls - 32));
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
            const int2 grid = vec_dot_iq3_s_signed_grid(qs, qh, signs_packed_8[l0/2], l0);
            grid_l[l0/2] = grid.x;
            grid_h[l0/2] = grid.y;
        }
        const int ls = 1 + 2*((bx->scales[iqs/4] >> ((iqs << 1) & 0x04)) & 0x0F);
        const float d = __half2float(bx->d);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (j < valid_cols) {
                sum[j][0] += vec_dot_iq3_s_q8_1_impl<true>(nullptr,
                    y + j*stride_y + kbx*(QK_K/QK8_1) + iqs/2, iqs, grid_l, grid_h, ls, d);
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
                sum[j][0] += vec_dot_q4_q5_q8_1<GGML_TYPE_Q4_0, VDR_Q4_0_Q8_1_MMVQ, true>(
                    v, nullptr, d, nullptr, nullptr, y + j*stride_y + kbx*(QK4_0/QK8_1), iqs);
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
                sum[j][0] += vec_dot_q4_q5_q8_1<GGML_TYPE_Q4_1, VDR_Q4_1_Q8_1_MMVQ, true>(
                    v, nullptr, dm, nullptr, nullptr, y + j*stride_y + kbx*(QK4_1/QK8_1), iqs);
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
                sum[j][0] += vec_dot_q4_q5_q8_1<GGML_TYPE_Q5_0, VDR_Q5_0_Q8_1_MMVQ, true>(
                    vl, vh, d, nullptr, nullptr, y + j*stride_y + kbx*(QK5_0/QK8_1), iqs);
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
                sum[j][0] += vec_dot_q4_q5_q8_1<GGML_TYPE_Q5_1, VDR_Q5_1_Q8_1_MMVQ, true>(
                    vl, vh, dm, nullptr, nullptr, y + j*stride_y + kbx*(QK5_1/QK8_1), iqs);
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
                sum[j][0] += vec_dot_q2_K_q8_1_impl_mmvq<true>(v, nullptr, scales, dm, nullptr,
                    y + j*stride_y + kbx*(QK_K/QK8_1) + bq8_offset, iqs8);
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
                sum[j][0] += vec_dot_mxfp4_q8_1_impl<true>(nullptr, y + j*stride_y + kbx*(QK_MXFP4/QK8_1), iqs, v0, v1, d);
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
                sum[j][0] += vec_dot_nvfp4_q8_1_impl<true>(nullptr,
                    y + j*stride_y + kbx*(QK_NVFP4/QK8_1), iqs, v0, v1, sc);
            }
        }
    } else {
        static_assert(type != type, "unsupported prepared MMVQ type");
    }
}

} // namespace mmvq_prepared

#endif // defined(GGML_USE_HIP)
