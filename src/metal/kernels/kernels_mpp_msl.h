#pragma once

// Metal 4 (MSL 4.0) kernel source, compiled at runtime into a SEPARATE library from
// get_kernels_source(): mpp::tensor_ops requires languageVersion 4.0 (macOS 26+), and
// the main library must keep compiling on older OSes. device.mm gates this library
// behind an @available check and falls back silently when compilation is unavailable.
//
// ct2_mpp_gemm_s8_nt: int8 x int8 -> int32 GEMM via Metal Performance Primitives
// matmul2d, for the quantized Dense layout (A row-major MxK, B row-major NxK i.e.
// transpose_right, C row-major MxN). The i8/i8 -> i32 combination is in the MPP
// supported-type table and was measured int32-EXACT against a host triple loop
// (k=2048, full int8 range), so it upholds the same exactness contract as
// ct2_gemm_s8 — see METAL_BACKEND.md.
//
// Tile choice (M4 Max, 2026-06-11 sweep over {16..128}x{32..256} x {1,2,4,8}
// SIMD-groups): 16x64 tiles on TWO cooperating SIMD-groups. Wider scopes (the 4
// SIMD-groups Apple's header example uses) were 2-5x slower on every shape measured;
// per-threadgroup tiles >=128 wide collapsed on deep-k shapes. 2048^3 throughput with
// this config matches MPS fp16 GEMM (~11.5 TFLOPS effective).

namespace ctranslate2 {
  namespace metal {

    inline const char* get_mpp_kernels_source() {
      return R"MSL(
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

// Dispatch in primitives.mm must match: grid = (ceil(n/TN), ceil(m/TM), 1),
// threadgroup = (threadExecutionWidth * SG, 1, 1).
constant constexpr int CT2_MPP_GEMM_S8_TM = 16;
constant constexpr int CT2_MPP_GEMM_S8_TN = 64;
constant constexpr int CT2_MPP_GEMM_S8_SG = 2;

kernel void ct2_mpp_gemm_s8_nt(device const char* a [[buffer(0)]],
                               device const char* b [[buffer(1)]],
                               device int* c [[buffer(2)]],
                               constant uint& m [[buffer(3)]],
                               constant uint& n [[buffer(4)]],
                               constant uint& k [[buffer(5)]],
                               constant uint& lda [[buffer(6)]],
                               constant uint& ldb [[buffer(7)]],
                               constant uint& ldc [[buffer(8)]],
                               uint2 tgid [[threadgroup_position_in_grid]]) {
  constexpr int TM = CT2_MPP_GEMM_S8_TM;
  constexpr int TN = CT2_MPP_GEMM_S8_TN;

  // mode::multiply overwrites C (no read of prior contents), matching the
  // alpha=1/beta=0 contract of the routing in primitives.mm.
  constexpr auto desc = matmul2d_descriptor(TM, TN, static_cast<int>(dynamic_extent),
                                            /*transpose_left=*/false,
                                            /*transpose_right=*/true,
                                            /*relaxed_precision=*/false,
                                            matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<CT2_MPP_GEMM_S8_SG>> op;

  // Inline tensors over the raw buffer args; dim 0 is the fastest-moving axis.
  // The MPP dispatch matches element types EXACTLY — int8_t/int32_t, non-const
  // (char or const int8_t hit a "Unsupported type" static_assert).
  tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>
      ta((device int8_t*)a, dextents<int32_t, 2>(int(k), int(m)),
         array<int32_t, 2>{1, int(lda)});
  tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>
      tb((device int8_t*)b, dextents<int32_t, 2>(int(k), int(n)),
         array<int32_t, 2>{1, int(ldb)});
  tensor<device int32_t, dextents<int32_t, 2>, tensor_inline>
      tc(c, dextents<int32_t, 2>(int(n), int(m)), array<int32_t, 2>{1, int(ldc)});

  const int row0 = int(tgid.y) * TM;
  const int col0 = int(tgid.x) * TN;
  if (row0 + TM <= int(m) && col0 + TN <= int(n)) {
    // Interior tile: static extents let the op skip bounds checks. (The MPP header
    // comment calls this static_slice; the shipping stdlib spells it slice<Extents...>.)
    auto sa = ta.slice<dynamic_extent, TM>(0, row0);
    auto sb = tb.slice<dynamic_extent, TN>(0, col0);
    auto sc = tc.slice<TN, TM>(col0, row0);
    op.run(sa, sb, sc);
  } else {
    auto sa = ta.slice(0, row0);
    auto sb = tb.slice(0, col0);
    auto sc = tc.slice(col0, row0);
    op.run(sa, sb, sc);
  }
}

// ---- Many-query fused attention on Metal 4 tensor ops (FlashAttention-2 forward) ----
// MPP port of ct2_flash_attn_* (kernels_msl.h), contributed by a Fable-model tuning pass
// in the standalone harness (~/Documents/dev/ct2-ane-rig/attn_bench/fa_v7.metal,
// 2026-12-17): 28.8 ms per 32 large-v3 encoder layers vs 38.1 for the simdgroup_float8x8
// kernel and 30.1 for MPSGraph's fused SDPA, fp16 output bit-identical to MPSGraph.
// matmul2d takes half operands with a float accumulator (simdgroup_matrix cannot), so
// operands are read straight from device memory: no threadgroup memory, no barriers.
// Each SIMD-group owns CT2_MPP_FA_R = 8 query rows: S = Q K^T (half x half -> float
// cooperative tensor, Q held as a cooperative left input), online softmax in registers
// with MPP reduce_rows (no dependence on the lane<->element layout), O += P V with P as a
// cooperative left input (float x half -> float). Rescale skipped when no row max moved.
// Host grid: ((seq_q + 7) / 8, batch*heads) threadgroups x 32 threads.
// Strides follow CT2FlashAttnArgs in kernels_msl.h (elements; rows contiguous over D).
constant constexpr int CT2_MPP_FA_D = 64;
constant constexpr int CT2_MPP_FA_R = 8;
constant constexpr int CT2_MPP_FA_BC = 32;

struct CT2MppFlashAttnArgs {
  uint seq_q;
  uint seq_k;
  float scale;
  uint heads;
  ulong q_b, q_h, q_row;
  ulong kv_b, kv_h, kv_row;
  ulong o_b, o_h, o_row;
};

template <typename T>
inline void ct2_mpp_flash_attn_impl(device T* q, device T* k, device T* v, device T* o,
                                    constant CT2MppFlashAttnArgs& a, uint2 tg, uint sg) {
  using ext2 = dextents<int, 2>;
  constexpr int D = CT2_MPP_FA_D, R = CT2_MPP_FA_R, BC = CT2_MPP_FA_BC;
  const ulong bh = tg.y;
  const int q0 = int(tg.x) * R + int(sg) * R;
  const int sq = int(a.seq_q), sk = int(a.seq_k);
  if (q0 >= sq) return;  // uniform per SIMD-group
  const ulong b_idx = bh / a.heads, h_idx = bh % a.heads;
  device T* qb = q + b_idx * a.q_b + h_idx * a.q_h;
  device T* kb = k + b_idx * a.kv_b + h_idx * a.kv_h;
  device T* vb = v + b_idx * a.kv_b + h_idx * a.kv_h;
  device T* ob = o + b_idx * a.o_b + h_idx * a.o_h;
  // Extents are listed fastest-first: (D, rows); strides likewise (1, row stride).
  auto qT = tensor<device T, ext2, tensor_inline>(qb, ext2(D, sq), array<int, 2>{1, int(a.q_row)});
  auto kT = tensor<device T, ext2, tensor_inline>(kb, ext2(D, sk), array<int, 2>{1, int(a.kv_row)});
  auto vT = tensor<device T, ext2, tensor_inline>(vb, ext2(D, sk), array<int, 2>{1, int(a.kv_row)});

  constexpr auto qk_desc = matmul2d_descriptor(R, BC, D, false, true, false);
  constexpr auto pv_desc = matmul2d_descriptor(R, D, BC, false, false, false,
                                               matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<qk_desc, execution_simdgroup> qk_op;
  matmul2d<pv_desc, execution_simdgroup> pv_op;

  using p_t = decltype(pv_op.get_left_input_cooperative_tensor<float, T, float>());
  auto oC = pv_op.get_destination_cooperative_tensor<p_t, decltype(vT), float>();
  #pragma unroll
  for (uint16_t i = 0; i < oC.get_capacity(); ++i)
    if (oC.is_valid_element(i)) oC[i] = 0.0f;

  auto mR = qk_op.get_row_reduction_destination_cooperative_tensor<decltype(qT), decltype(kT), float>();
  auto lR = mR, tR = mR, aR = mR;
  #pragma unroll
  for (uint16_t j = 0; j < mR.get_capacity(); ++j)
    if (mR.is_valid_element(j)) { mR[j] = -INFINITY; lR[j] = 0.0f; }

  auto qS = qT.slice(0, q0);
  auto qC = qk_op.get_left_input_cooperative_tensor<T, T, float>();
  qC.load(qS);

  auto tile = [&](thread auto& kS, thread auto& vS, const int valid) {
    auto sC = qk_op.get_destination_cooperative_tensor<decltype(qT), decltype(kT), float>();
    qk_op.run(qC, kS, sC);
    #pragma unroll
    for (uint16_t i = 0; i < sC.get_capacity(); ++i)
      if (sC.is_valid_element(i))
        sC[i] = (sC.get_multidimensional_index(i)[0] < valid) ? sC[i] * a.scale : -INFINITY;
    reduce_rows(sC, tR, reduction_operation::max, -INFINITY);
    bool moved = false;
    #pragma unroll
    for (uint16_t j = 0; j < mR.get_capacity(); ++j) {
      if (mR.is_valid_element(j)) {
        const float mn = max(mR[j], tR[j]);
        aR[j] = exp(mR[j] - mn);
        moved = moved || (aR[j] != 1.0f);
        mR[j] = mn;
      }
    }
    #pragma unroll
    for (uint16_t i = 0; i < sC.get_capacity(); ++i)
      if (sC.is_valid_element(i))
        sC[i] = exp(sC[i] - *mR.map_iterator(sC.get_iterator(i)));
    reduce_rows(sC, tR, reduction_operation::sum, 0.0f);
    #pragma unroll
    for (uint16_t j = 0; j < mR.get_capacity(); ++j)
      if (mR.is_valid_element(j)) lR[j] = lR[j] * aR[j] + tR[j];
    if (simd_any(moved)) {
      #pragma unroll
      for (uint16_t i = 0; i < oC.get_capacity(); ++i)
        if (oC.is_valid_element(i)) oC[i] *= *aR.map_iterator(oC.get_iterator(i));
    }
    auto pC = pv_op.get_left_input_cooperative_tensor<float, T, float>(sC);
    pv_op.run(pC, vS, oC);
  };
  int k0 = 0;
  for (; k0 + BC <= sk; k0 += BC) {
    auto kS = kT.template slice<D, BC>(0, k0);
    auto vS = vT.template slice<D, BC>(0, k0);
    tile(kS, vS, BC);
  }
  if (k0 < sk) {  // ragged tail: bounds-checked slices, keys past seq_k masked
    auto kS = kT.slice(0, k0);
    auto vS = vT.slice(0, k0);
    tile(kS, vS, sk - k0);
  }

  #pragma unroll
  for (uint16_t i = 0; i < oC.get_capacity(); ++i) {
    if (oC.is_valid_element(i)) {
      auto idx = oC.get_multidimensional_index(i);
      const int r = q0 + idx[1];
      if (r < sq)
        ob[(ulong)r * a.o_row + idx[0]] = T(oC[i] / *lR.map_iterator(oC.get_iterator(i)));
    }
  }
}

kernel void ct2_mpp_flash_attn_float(device float* q [[buffer(0)]], device float* k [[buffer(1)]],
                                     device float* v [[buffer(2)]], device float* o [[buffer(3)]],
                                     constant CT2MppFlashAttnArgs& a [[buffer(4)]],
                                     uint2 tg [[threadgroup_position_in_grid]],
                                     uint sg [[simdgroup_index_in_threadgroup]]) {
  ct2_mpp_flash_attn_impl<float>(q, k, v, o, a, tg, sg);
}

kernel void ct2_mpp_flash_attn_half(device half* q [[buffer(0)]], device half* k [[buffer(1)]],
                                    device half* v [[buffer(2)]], device half* o [[buffer(3)]],
                                    constant CT2MppFlashAttnArgs& a [[buffer(4)]],
                                    uint2 tg [[threadgroup_position_in_grid]],
                                    uint sg [[simdgroup_index_in_threadgroup]]) {
  ct2_mpp_flash_attn_impl<half>(q, k, v, o, a, tg, sg);
}
)MSL";
    }

  }
}
