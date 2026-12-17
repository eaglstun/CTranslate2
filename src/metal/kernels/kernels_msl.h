#pragma once

// Metal Shading Language source for the backend kernels, embedded as a C++ raw string
// and compiled at runtime via newLibraryWithSource. Keeping the MSL inline avoids any
// runtime .metallib path resolution (CTranslate2 ships a bare shared library, not a
// framework bundle, so NSBundle resource lookup is unreliable).
//
// A precompiled .metallib was considered for faster startup and MEASURED to be not worth
// it: newLibraryWithSource costs ~123ms only on a truly cold system shader cache (clean
// install / driver update); macOS caches compiled shaders by source hash at the system
// level, so every subsequent process — even fresh ones — pays ~0.5ms. Precompiling would
// save ~123ms once per machine in exchange for build-time xcrun metal + the bundle
// path-resolution problem above. Bad trade; keep the inline source.

namespace ctranslate2 {
  namespace metal {

    inline const char* get_kernels_source() {
      return R"MSL(
#include <metal_stdlib>
using namespace metal;

// Elementwise add with an optional scalar second operand (b_is_scalar): when set, every
// element adds `scalar` instead of b[gid] (b may then be an unused dummy buffer). Compute
// in float and cast back so half has the same rounding as the fp32 path.
template <typename T>
inline void ct2_add_impl(device const T* a, device const T* b, device T* c,
                         uint b_is_scalar, float scalar, uint gid) {
  const float bv = (b_is_scalar != 0u) ? scalar : (float)b[gid];
  c[gid] = (T)((float)a[gid] + bv);
}

kernel void ct2_add_float(device const float* a [[buffer(0)]],
                          device const float* b [[buffer(1)]],
                          device float* c        [[buffer(2)]],
                          constant uint& b_is_scalar [[buffer(3)]],
                          constant float& scalar     [[buffer(4)]],
                          uint gid [[thread_position_in_grid]]) {
  ct2_add_impl<float>(a, b, c, b_is_scalar, scalar, gid);
}

kernel void ct2_add_half(device const half* a [[buffer(0)]],
                         device const half* b [[buffer(1)]],
                         device half* c        [[buffer(2)]],
                         constant uint& b_is_scalar [[buffer(3)]],
                         constant float& scalar     [[buffer(4)]],
                         uint gid [[thread_position_in_grid]]) {
  ct2_add_impl<half>(a, b, c, b_is_scalar, scalar, gid);
}

// One threadgroup per row, CT2_SOFTMAX_TG threads each. Matches the CPU softmax: per row
// size = has_lengths ? lengths[row] : depth; positions [size, depth) are set to 0; the
// reduction (max then sum of exp) runs over [0, size); is_log selects log-softmax.
constant uint CT2_SOFTMAX_TG = 256;

kernel void ct2_softmax_float(device const float* input  [[buffer(0)]],
                              device float* output       [[buffer(1)]],
                              device const int* lengths  [[buffer(2)]],
                              constant uint& depth        [[buffer(3)]],
                              constant uint& has_lengths  [[buffer(4)]],
                              constant uint& is_log       [[buffer(5)]],
                              uint row  [[threadgroup_position_in_grid]],
                              uint tid  [[thread_position_in_threadgroup]]) {
  threadgroup float scratch[CT2_SOFTMAX_TG];

  uint size = depth;
  if (has_lengths != 0u) {
    const int len = lengths[row];
    size = len > 0 ? (uint)len : 0u;
  }

  device const float* x = input + (ulong)row * (ulong)depth;
  device float* y = output + (ulong)row * (ulong)depth;

  // Zero out the masked tail.
  for (uint j = size + tid; j < depth; j += CT2_SOFTMAX_TG)
    y[j] = 0.0f;
  if (size == 0u)
    return;

  // Reduce max over [0, size).
  float local_max = -INFINITY;
  for (uint j = tid; j < size; j += CT2_SOFTMAX_TG)
    local_max = max(local_max, x[j]);
  scratch[tid] = local_max;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint s = CT2_SOFTMAX_TG / 2u; s > 0u; s >>= 1) {
    if (tid < s)
      scratch[tid] = max(scratch[tid], scratch[tid + s]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const float x_max = scratch[0];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Reduce sum of exp(x - max) over [0, size).
  float local_sum = 0.0f;
  for (uint j = tid; j < size; j += CT2_SOFTMAX_TG)
    local_sum += exp(x[j] - x_max);
  scratch[tid] = local_sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint s = CT2_SOFTMAX_TG / 2u; s > 0u; s >>= 1) {
    if (tid < s)
      scratch[tid] += scratch[tid + s];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const float exp_sum = scratch[0];

  if (is_log != 0u) {
    const float log_sum = log(exp_sum);
    for (uint j = tid; j < size; j += CT2_SOFTMAX_TG)
      y[j] = (x[j] - x_max) - log_sum;
  } else {
    const float inv_sum = 1.0f / exp_sum;
    for (uint j = tid; j < size; j += CT2_SOFTMAX_TG)
      y[j] = exp(x[j] - x_max) * inv_sum;
  }
}

// Half-precision softmax: same algorithm as ct2_softmax_float, but reads/writes half and
// accumulates the reductions in float for accuracy.
kernel void ct2_softmax_half(device const half* input  [[buffer(0)]],
                             device half* output       [[buffer(1)]],
                             device const int* lengths  [[buffer(2)]],
                             constant uint& depth        [[buffer(3)]],
                             constant uint& has_lengths  [[buffer(4)]],
                             constant uint& is_log       [[buffer(5)]],
                             uint row  [[threadgroup_position_in_grid]],
                             uint tid  [[thread_position_in_threadgroup]]) {
  threadgroup float scratch[CT2_SOFTMAX_TG];

  uint size = depth;
  if (has_lengths != 0u) {
    const int len = lengths[row];
    size = len > 0 ? (uint)len : 0u;
  }

  device const half* x = input + (ulong)row * (ulong)depth;
  device half* y = output + (ulong)row * (ulong)depth;

  for (uint j = size + tid; j < depth; j += CT2_SOFTMAX_TG)
    y[j] = (half)0.0f;
  if (size == 0u)
    return;

  float local_max = -INFINITY;
  for (uint j = tid; j < size; j += CT2_SOFTMAX_TG)
    local_max = max(local_max, (float)x[j]);
  scratch[tid] = local_max;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint s = CT2_SOFTMAX_TG / 2u; s > 0u; s >>= 1) {
    if (tid < s)
      scratch[tid] = max(scratch[tid], scratch[tid + s]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const float x_max = scratch[0];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float local_sum = 0.0f;
  for (uint j = tid; j < size; j += CT2_SOFTMAX_TG)
    local_sum += exp((float)x[j] - x_max);
  scratch[tid] = local_sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint s = CT2_SOFTMAX_TG / 2u; s > 0u; s >>= 1) {
    if (tid < s)
      scratch[tid] += scratch[tid + s];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const float exp_sum = scratch[0];

  if (is_log != 0u) {
    const float log_sum = log(exp_sum);
    for (uint j = tid; j < size; j += CT2_SOFTMAX_TG)
      y[j] = (half)(((float)x[j] - x_max) - log_sum);
  } else {
    const float inv_sum = 1.0f / exp_sum;
    for (uint j = tid; j < size; j += CT2_SOFTMAX_TG)
      y[j] = (half)(exp((float)x[j] - x_max) * inv_sum);
  }
}

// ---- Fused decode-step attention (single-query SDPA) ----  collapses the three-op
// MatMul(q·K^T, scale) → SoftMax(lengths) → MatMul(·V) sequence of dot_product_attention
// into one launch, never materializing the [rows, num_keys] score tensor. One threadgroup
// per score row (batch*heads*q_len rows; q_len is 1 in greedy decode, the beam width in
// beam decode, or a short prompt length). lengths follows the SoftMax mask contract
// exactly: per-row int32 size, len == 0 zeroes the row, positions >= len contribute
// nothing. CT2_SDPA_SG SIMD-groups stride the key axis, each keeping an online-softmax
// partial (running max m, denominator l, weighted V accumulator); the partials merge
// through threadgroup memory at the end. All accumulation is float in both precisions.
// Lane j owns output dims j, j+32, ... — the 32 is the Apple SIMD-group width, fixed on
// every Apple GPU (this backend is Apple Silicon only).
constant uint CT2_SDPA_SG = 4;       // SIMD-groups (of 32 lanes) per row
constant uint CT2_SDPA_MAX_D = 256;  // max head depth; the host routes here only when
                                     // depth <= this (8 accumulator registers per lane)

// Score modifiers from dot_product_attention (upstream #2211's Gemma 2 features), all
// zero for a plain softmax. softcap > 0 applies cap * tanh(score / cap) to the scaled
// score. window > 0 restricts the row to keys [first, len), with first computed exactly
// as primitives<CPU>::mask_attention_window does: position = offset + q + 1 (q = the row's
// index within its (batch, head) block), clamped to lengths[row] when lengths are given,
// and first = max(0, position - window).
struct CT2SdpaMaskArgs {
  float softcap;
  uint window;
  uint offset;
};

inline float ct2_sdpa_softcap(float score, float softcap) {
  // Clamp the tanh argument: Metal's fast-math tanh overflows to NaN on large inputs
  // (the 2026-06 Gemma 2 GELU bug). tanh(+-15) is already +-1 in float.
  return softcap > 0.0f ? softcap * tanh(clamp(score / softcap, -15.0f, 15.0f)) : score;
}

inline uint ct2_sdpa_row_first(constant CT2SdpaMaskArgs& mk, device const int* lengths,
                               uint has_lengths, uint row, uint rows_per_bh, uint len) {
  if (mk.window == 0u)
    return 0u;
  long position = (long)mk.offset + (long)(row % rows_per_bh) + 1;
  if (has_lengths != 0u)
    position = min(position, (long)max(0, lengths[row]));
  const long first = max(0L, position - (long)mk.window);
  return (uint)min(first, (long)len);
}

// Online-softmax scan of keys [begin, end) of one score row: this thread's SIMD-group
// takes keys begin + simd_group, + CT2_SDPA_SG, ... and folds each into its running
// partial (max m, denominator l_sum, weighted-V accumulator acc[dims_per_lane]).
// exp(-INFINITY - m_new) == 0 makes the first iteration's rescale a no-op. Must be called
// in SIMD-group-uniform control flow (simd_sum).
template <typename T>
inline void ct2_sdpa_scan(device const T* q_row,
                          device const T* k_base,
                          device const T* v_base,
                          uint begin, uint end, uint depth, float scale, float softcap,
                          uint simd_lane, uint simd_group, uint dims_per_lane,
                          thread float& m, thread float& l_sum, thread float* acc) {
  for (uint t = begin + simd_group; t < end; t += CT2_SDPA_SG) {
    device const T* k_row = k_base + (ulong)t * depth;
    float partial = 0.0f;
    for (uint j = simd_lane; j < depth; j += 32u)
      partial += (float)q_row[j] * (float)k_row[j];
    const float score = ct2_sdpa_softcap(simd_sum(partial) * scale, softcap);

    const float m_new = max(m, score);
    const float rescale = exp(m - m_new);
    const float p = exp(score - m_new);
    l_sum = l_sum * rescale + p;
    device const T* v_row = v_base + (ulong)t * depth;
    for (uint i = 0u; i < dims_per_lane; ++i) {
      const uint j = simd_lane + 32u * i;
      const float v_val = j < depth ? (float)v_row[j] : 0.0f;
      acc[i] = acc[i] * rescale + p * v_val;
    }
    m = m_new;
  }
}

// Publish this SIMD-group's partial to threadgroup memory and wait for the others.
inline void ct2_sdpa_publish(float m, float l_sum, thread const float* acc,
                             uint simd_lane, uint simd_group, uint dims_per_lane,
                             threadgroup float* tg_m,
                             threadgroup float* tg_l,
                             threadgroup float* tg_acc) {
  if (simd_lane == 0u) {
    tg_m[simd_group] = m;
    tg_l[simd_group] = l_sum;
  }
  for (uint i = 0u; i < dims_per_lane; ++i)
    tg_acc[simd_group * CT2_SDPA_MAX_D + simd_lane + 32u * i] = acc[i];
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Log-sum-exp merge of the published SIMD-group partials: the merged running max and
// denominator, plus the per-group weights exp(m_g - m_all) to apply to tg_acc. At least
// one group must have seen a key (finite max); a group with no keys contributes
// exp(-INFINITY - m_all) == 0.
inline void ct2_sdpa_merge(threadgroup const float* tg_m,
                           threadgroup const float* tg_l,
                           thread float& m_all, thread float& l_all, thread float* w) {
  m_all = -INFINITY;
  for (uint g = 0u; g < CT2_SDPA_SG; ++g)
    m_all = max(m_all, tg_m[g]);
  l_all = 0.0f;
  for (uint g = 0u; g < CT2_SDPA_SG; ++g) {
    w[g] = exp(tg_m[g] - m_all);
    l_all += tg_l[g] * w[g];
  }
}

// Per-row key count under the SoftMax mask contract (len <= 0 means fully masked).
inline uint ct2_sdpa_row_len(device const int* lengths, uint has_lengths, uint num_keys,
                             uint row) {
  if (has_lengths == 0u)
    return num_keys;
  const int l = lengths[row];
  return l > 0 ? (uint)l : 0u;
}

template <typename T>
inline void ct2_sdpa_impl(device const T* q_buf,
                          device const T* k_buf,
                          device const T* v_buf,
                          device T* out,
                          device const int* lengths,
                          uint num_keys, uint kv_stride, uint depth, uint rows_per_bh,
                          float scale, uint has_lengths,
                          constant CT2SdpaMaskArgs& mk,
                          uint row, uint simd_lane, uint simd_group,
                          threadgroup float* tg_m,
                          threadgroup float* tg_l,
                          threadgroup float* tg_acc) {
  const uint bh = row / rows_per_bh;
  device const T* q_row = q_buf + (ulong)row * depth;
  device const T* k_base = k_buf + (ulong)bh * kv_stride;
  device const T* v_base = v_buf + (ulong)bh * kv_stride;
  device T* out_row = out + (ulong)row * depth;

  const uint len = ct2_sdpa_row_len(lengths, has_lengths, num_keys, row);
  const uint first = ct2_sdpa_row_first(mk, lengths, has_lengths, row, rows_per_bh, len);

  // SoftMax contract: fully masked row → exact zeros. A window that leaves no key
  // (first >= len) is treated the same way.
  if (first >= len) {
    for (uint j = simd_group * 32u + simd_lane; j < depth; j += CT2_SDPA_SG * 32u)
      out_row[j] = T(0);
    return;
  }

  const uint dims_per_lane = (depth + 31u) / 32u;
  float m = -INFINITY;
  float l_sum = 0.0f;
  float acc[CT2_SDPA_MAX_D / 32u];
  for (uint i = 0u; i < dims_per_lane; ++i)
    acc[i] = 0.0f;

  ct2_sdpa_scan<T>(q_row, k_base, v_base, first, len, depth, scale, mk.softcap,
                   simd_lane, simd_group, dims_per_lane, m, l_sum, acc);

  // Merge the per-SIMD-group partials. first < len guarantees group 0 saw key `first`,
  // so the global max is finite.
  ct2_sdpa_publish(m, l_sum, acc, simd_lane, simd_group, dims_per_lane, tg_m, tg_l, tg_acc);

  if (simd_group == 0u) {
    float m_all, l_all, w[CT2_SDPA_SG];
    ct2_sdpa_merge(tg_m, tg_l, m_all, l_all, w);
    const float inv_l = 1.0f / l_all;
    for (uint i = 0u; i < dims_per_lane; ++i) {
      const uint j = simd_lane + 32u * i;
      if (j < depth) {
        float o = 0.0f;
        for (uint g = 0u; g < CT2_SDPA_SG; ++g)
          o += tg_acc[g * CT2_SDPA_MAX_D + j] * w[g];
        out_row[j] = T(o * inv_l);
      }
    }
  }
}

kernel void ct2_sdpa_float(device const float* q      [[buffer(0)]],
                           device const float* k      [[buffer(1)]],
                           device const float* v      [[buffer(2)]],
                           device float* out          [[buffer(3)]],
                           device const int* lengths  [[buffer(4)]],
                           constant uint& num_keys     [[buffer(5)]],
                           constant uint& depth        [[buffer(6)]],
                           constant uint& rows_per_bh  [[buffer(7)]],
                           constant float& scale       [[buffer(8)]],
                           constant uint& has_lengths  [[buffer(9)]],
                           constant uint& kv_stride    [[buffer(10)]],
                           constant CT2SdpaMaskArgs& mk [[buffer(13)]],
                           uint row [[threadgroup_position_in_grid]],
                           uint simd_lane [[thread_index_in_simdgroup]],
                           uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup float tg_m[CT2_SDPA_SG];
  threadgroup float tg_l[CT2_SDPA_SG];
  threadgroup float tg_acc[CT2_SDPA_SG * CT2_SDPA_MAX_D];
  ct2_sdpa_impl<float>(q, k, v, out, lengths, num_keys, kv_stride, depth, rows_per_bh, scale,
                       has_lengths, mk, row, simd_lane, simd_group, tg_m, tg_l, tg_acc);
}

kernel void ct2_sdpa_half(device const half* q       [[buffer(0)]],
                          device const half* k       [[buffer(1)]],
                          device const half* v       [[buffer(2)]],
                          device half* out           [[buffer(3)]],
                          device const int* lengths  [[buffer(4)]],
                          constant uint& num_keys     [[buffer(5)]],
                          constant uint& depth        [[buffer(6)]],
                          constant uint& rows_per_bh  [[buffer(7)]],
                          constant float& scale       [[buffer(8)]],
                          constant uint& has_lengths  [[buffer(9)]],
                          constant uint& kv_stride    [[buffer(10)]],
                          constant CT2SdpaMaskArgs& mk [[buffer(13)]],
                          uint row [[threadgroup_position_in_grid]],
                          uint simd_lane [[thread_index_in_simdgroup]],
                          uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup float tg_m[CT2_SDPA_SG];
  threadgroup float tg_l[CT2_SDPA_SG];
  threadgroup float tg_acc[CT2_SDPA_SG * CT2_SDPA_MAX_D];
  ct2_sdpa_impl<half>(q, k, v, out, lengths, num_keys, kv_stride, depth, rows_per_bh, scale,
                      has_lengths, mk, row, simd_lane, simd_group, tg_m, tg_l, tg_acc);
}

// ---- Split-K fused SDPA (flash-decoding) ----  the single-pass kernel above launches one
// threadgroup per score row, so a few rows over a long key axis (Whisper cross-attention:
// 100 rows x 1,500 keys) leave most of the GPU idle. Here the key axis is cut into
// num_splits chunks of `chunk` keys and the grid is (num_splits, num_rows) threadgroups:
// threadgroup (s, row) runs the same online-softmax scan over keys
// [s*chunk, min((s+1)*chunk, len)) and writes its UNNORMALIZED float partial — running
// max m, denominator l, weighted-V accumulator — to
// partials[(row*num_splits + s) * (depth + 2)] = {m, l, acc[depth]}. A second dispatch in
// the same encoder (ct2_sdpa_combine_*) merges the partials per row with the same
// log-sum-exp rule the SIMD-groups use. A split that starts at or past the row's length
// (including every split of a len == 0 row) writes the empty partial {-INFINITY, 0, 0...}.
template <typename T>
inline void ct2_sdpa_split_impl(device const T* q_buf,
                                device const T* k_buf,
                                device const T* v_buf,
                                device float* partials,
                                device const int* lengths,
                                uint num_keys, uint kv_stride, uint depth, uint rows_per_bh,
                                float scale, uint has_lengths, uint num_splits, uint chunk,
                                constant CT2SdpaMaskArgs& mk,
                                uint row, uint split, uint simd_lane, uint simd_group,
                                threadgroup float* tg_m,
                                threadgroup float* tg_l,
                                threadgroup float* tg_acc) {
  const uint bh = row / rows_per_bh;
  device const T* q_row = q_buf + (ulong)row * depth;
  device const T* k_base = k_buf + (ulong)bh * kv_stride;
  device const T* v_base = v_buf + (ulong)bh * kv_stride;
  device float* part = partials + ((ulong)row * num_splits + split) * (depth + 2u);

  const uint len = ct2_sdpa_row_len(lengths, has_lengths, num_keys, row);
  const uint first = ct2_sdpa_row_first(mk, lengths, has_lengths, row, rows_per_bh, len);
  // Chunks still tile [0, num_keys); a window clips the row's live range to [first, len).
  const uint begin = max(split * chunk, first);
  const uint end = min(split * chunk + chunk, len);

  if (begin >= end) {  // uniform across the threadgroup
    if (simd_group == 0u && simd_lane == 0u) {
      part[0] = -INFINITY;
      part[1] = 0.0f;
    }
    for (uint j = simd_group * 32u + simd_lane; j < depth; j += CT2_SDPA_SG * 32u)
      part[2u + j] = 0.0f;
    return;
  }

  const uint dims_per_lane = (depth + 31u) / 32u;
  float m = -INFINITY;
  float l_sum = 0.0f;
  float acc[CT2_SDPA_MAX_D / 32u];
  for (uint i = 0u; i < dims_per_lane; ++i)
    acc[i] = 0.0f;

  ct2_sdpa_scan<T>(q_row, k_base, v_base, begin, end, depth, scale, mk.softcap,
                   simd_lane, simd_group, dims_per_lane, m, l_sum, acc);

  // begin < end guarantees group 0 saw key `begin`, so the chunk max is finite.
  ct2_sdpa_publish(m, l_sum, acc, simd_lane, simd_group, dims_per_lane, tg_m, tg_l, tg_acc);

  if (simd_group == 0u) {
    float m_all, l_all, w[CT2_SDPA_SG];
    ct2_sdpa_merge(tg_m, tg_l, m_all, l_all, w);
    if (simd_lane == 0u) {
      part[0] = m_all;
      part[1] = l_all;
    }
    for (uint i = 0u; i < dims_per_lane; ++i) {
      const uint j = simd_lane + 32u * i;
      if (j < depth) {
        float o = 0.0f;
        for (uint g = 0u; g < CT2_SDPA_SG; ++g)
          o += tg_acc[g * CT2_SDPA_MAX_D + j] * w[g];
        part[2u + j] = o;
      }
    }
  }
}

kernel void ct2_sdpa_split_float(device const float* q      [[buffer(0)]],
                                 device const float* k      [[buffer(1)]],
                                 device const float* v      [[buffer(2)]],
                                 device float* partials     [[buffer(3)]],
                                 device const int* lengths  [[buffer(4)]],
                                 constant uint& num_keys     [[buffer(5)]],
                                 constant uint& depth        [[buffer(6)]],
                                 constant uint& rows_per_bh  [[buffer(7)]],
                                 constant float& scale       [[buffer(8)]],
                                 constant uint& has_lengths  [[buffer(9)]],
                                 constant uint& kv_stride    [[buffer(10)]],
                                 constant uint& num_splits   [[buffer(11)]],
                                 constant uint& chunk        [[buffer(12)]],
                                 constant CT2SdpaMaskArgs& mk [[buffer(13)]],
                                 uint2 tg [[threadgroup_position_in_grid]],
                                 uint simd_lane [[thread_index_in_simdgroup]],
                                 uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup float tg_m[CT2_SDPA_SG];
  threadgroup float tg_l[CT2_SDPA_SG];
  threadgroup float tg_acc[CT2_SDPA_SG * CT2_SDPA_MAX_D];
  ct2_sdpa_split_impl<float>(q, k, v, partials, lengths, num_keys, kv_stride, depth,
                             rows_per_bh, scale, has_lengths, num_splits, chunk, mk,
                             tg.y, tg.x, simd_lane, simd_group, tg_m, tg_l, tg_acc);
}

kernel void ct2_sdpa_split_half(device const half* q       [[buffer(0)]],
                                device const half* k       [[buffer(1)]],
                                device const half* v       [[buffer(2)]],
                                device float* partials     [[buffer(3)]],
                                device const int* lengths  [[buffer(4)]],
                                constant uint& num_keys     [[buffer(5)]],
                                constant uint& depth        [[buffer(6)]],
                                constant uint& rows_per_bh  [[buffer(7)]],
                                constant float& scale       [[buffer(8)]],
                                constant uint& has_lengths  [[buffer(9)]],
                                constant uint& kv_stride    [[buffer(10)]],
                                constant uint& num_splits   [[buffer(11)]],
                                constant uint& chunk        [[buffer(12)]],
                                constant CT2SdpaMaskArgs& mk [[buffer(13)]],
                                uint2 tg [[threadgroup_position_in_grid]],
                                uint simd_lane [[thread_index_in_simdgroup]],
                                uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup float tg_m[CT2_SDPA_SG];
  threadgroup float tg_l[CT2_SDPA_SG];
  threadgroup float tg_acc[CT2_SDPA_SG * CT2_SDPA_MAX_D];
  ct2_sdpa_split_impl<half>(q, k, v, partials, lengths, num_keys, kv_stride, depth,
                            rows_per_bh, scale, has_lengths, num_splits, chunk, mk,
                            tg.y, tg.x, simd_lane, simd_group, tg_m, tg_l, tg_acc);
}

// Combine pass: one thread per output element (grid = depth x num_rows). Reads the row's
// num_splits partials and applies M = max m_s, L = sum l_s*exp(m_s - M),
// out = sum acc_s*exp(m_s - M) / L. len == 0 rows produce exact zeros (SoftMax contract);
// for len > 0 split 0 is never empty, so M is finite and empty splits weigh
// exp(-INFINITY - M) == 0 against their zeroed accumulators.
template <typename T>
inline void ct2_sdpa_combine_impl(device const float* partials,
                                  device T* out,
                                  device const int* lengths,
                                  uint depth, uint num_splits, uint has_lengths,
                                  uint j, uint row) {
  device T* o_ptr = out + (ulong)row * depth + j;
  if (ct2_sdpa_row_len(lengths, has_lengths, 1u, row) == 0u) {
    *o_ptr = T(0);
    return;
  }
  const uint stride = depth + 2u;
  device const float* part = partials + (ulong)row * num_splits * stride;
  float m_all = -INFINITY;
  for (uint s = 0u; s < num_splits; ++s)
    m_all = max(m_all, part[s * stride]);
  if (m_all == -INFINITY) {  // every split empty: a window left the row no key
    *o_ptr = T(0);
    return;
  }
  float l_all = 0.0f;
  float o = 0.0f;
  for (uint s = 0u; s < num_splits; ++s) {
    const float w = exp(part[s * stride] - m_all);
    l_all += part[s * stride + 1u] * w;
    o += part[s * stride + 2u + j] * w;
  }
  *o_ptr = T(o * (1.0f / l_all));
}

kernel void ct2_sdpa_combine_float(device const float* partials [[buffer(0)]],
                                   device float* out            [[buffer(1)]],
                                   device const int* lengths    [[buffer(2)]],
                                   constant uint& depth          [[buffer(3)]],
                                   constant uint& num_splits     [[buffer(4)]],
                                   constant uint& has_lengths    [[buffer(5)]],
                                   uint2 gid [[thread_position_in_grid]]) {
  ct2_sdpa_combine_impl<float>(partials, out, lengths, depth, num_splits, has_lengths,
                               gid.x, gid.y);
}

kernel void ct2_sdpa_combine_half(device const float* partials [[buffer(0)]],
                                  device half* out             [[buffer(1)]],
                                  device const int* lengths    [[buffer(2)]],
                                  constant uint& depth          [[buffer(3)]],
                                  constant uint& num_splits     [[buffer(4)]],
                                  constant uint& has_lengths    [[buffer(5)]],
                                  uint2 gid [[thread_position_in_grid]]) {
  ct2_sdpa_combine_impl<half>(partials, out, lengths, depth, num_splits, has_lengths,
                              gid.x, gid.y);
}

// ---- Capacity-strided KV cache append ----  the cache layout is
// [batch, heads, capacity, depth_bytes]. Only [0, logical_length) is live. The common
// kernel writes just the new suffix in place; the grow kernel copies the live prefix and
// appends the suffix into a larger allocation. K and V share one dispatch.
kernel void ct2_kv_cache_append_bytes(device const uchar* old_k [[buffer(0)]],
                                      device const uchar* old_v [[buffer(1)]],
                                      device const uchar* new_k [[buffer(2)]],
                                      device const uchar* new_v [[buffer(3)]],
                                      device uchar* cache_k     [[buffer(4)]],
                                      device uchar* cache_v     [[buffer(5)]],
                                      constant uint& cache_len  [[buffer(6)]],
                                      constant uint& append_len [[buffer(7)]],
                                      constant uint& old_cap    [[buffer(8)]],
                                      constant uint& new_cap    [[buffer(9)]],
                                      constant uint& row_bytes  [[buffer(10)]],
                                      uint2 g [[thread_position_in_grid]]) {
  const ulong one_tensor = (ulong)append_len * row_bytes;
  const uint kv = g.y;
  const ulong local = g.x;
  const uint bh = uint(local / one_tensor);
  const ulong within = local - (ulong)bh * one_tensor;
  const uchar value = kv == 0u ? new_k[local] : new_v[local];
  const ulong dst = ((ulong)bh * new_cap + cache_len) * row_bytes + within;
  if (kv == 0u) cache_k[dst] = value;
  else          cache_v[dst] = value;
}

kernel void ct2_kv_cache_grow_bytes(device const uchar* old_k [[buffer(0)]],
                                    device const uchar* old_v [[buffer(1)]],
                                    device const uchar* new_k [[buffer(2)]],
                                    device const uchar* new_v [[buffer(3)]],
                                    device uchar* cache_k     [[buffer(4)]],
                                    device uchar* cache_v     [[buffer(5)]],
                                    constant uint& cache_len  [[buffer(6)]],
                                    constant uint& append_len [[buffer(7)]],
                                    constant uint& old_cap    [[buffer(8)]],
                                    constant uint& new_cap    [[buffer(9)]],
                                    constant uint& row_bytes  [[buffer(10)]],
                                    uint2 g [[thread_position_in_grid]]) {
  const uint total_len = cache_len + append_len;
  const ulong one_tensor = (ulong)total_len * row_bytes;
  const uint kv = g.y;
  const ulong local = g.x;
  const uint bh = uint(local / one_tensor);
  const ulong within = local - (ulong)bh * one_tensor;
  const uint t = uint(within / row_bytes);
  const uint d = uint(within - (ulong)t * row_bytes);
  const ulong dst = ((ulong)bh * new_cap + t) * row_bytes + d;
  if (t < cache_len) {
    const ulong src = ((ulong)bh * old_cap + t) * row_bytes + d;
    if (kv == 0u) cache_k[dst] = old_k[src];
    else          cache_v[dst] = old_v[src];
  } else {
    const ulong src = ((ulong)bh * append_len + (t - cache_len)) * row_bytes + d;
    if (kv == 0u) cache_k[dst] = new_k[src];
    else          cache_v[dst] = new_v[src];
  }
}

// ---- Fused one-token QKV post-processing ----  consume the flat fused projection,
// apply RoPE to Q/K, emit head-split Q, replicate GQA K/V heads, and append directly to
// the capacity cache. The grow variant also copies the live cache prefix.
template <typename T>
inline float ct2_qkv_rotate(device const T* x,
                            device const T* sin,
                            device const T* cos,
                            uint e,
                            uint rotary_dim,
                            uint interleave) {
  const float value = (float)x[e];
  if (e >= rotary_dim)
    return value;

  const uint middle = rotary_dim / 2u;
  float pair;
  if (interleave != 0u)
    pair = (e % 2u == 0u) ? -(float)x[e + 1u] : (float)x[e - 1u];
  else
    pair = (e < middle) ? -(float)x[e + middle] : (float)x[e - middle];
  return value * (float)cos[e] + pair * (float)sin[e];
}

template <typename T>
inline void ct2_qkv_post_impl(device const T* fused,
                              device const T* sin,
                              device const T* cos,
                              device const T* old_k,
                              device const T* old_v,
                              device T* q,
                              device T* cache_k,
                              device T* cache_v,
                              uint batch_size,
                              uint num_heads,
                              uint num_kv_heads,
                              uint cache_len,
                              uint old_cap,
                              uint new_cap,
                              uint depth,
                              uint rotary_dim,
                              uint interleave,
                              bool grow,
                              uint2 g) {
  const ulong q_elements = (ulong)batch_size * num_heads * depth;
  const uint plane = g.y;

  if (plane == 0u) {
    if ((ulong)g.x >= q_elements)
      return;
    const uint d = g.x % depth;
    const uint h = (g.x / depth) % num_heads;
    const uint b = g.x / (depth * num_heads);
    const uint fused_width = (num_heads + 2u * num_kv_heads) * depth;
    device const T* q_row = fused + (ulong)b * fused_width + (ulong)h * depth;
    q[g.x] = (T)ct2_qkv_rotate(q_row, sin, cos, d, rotary_dim, interleave);
    return;
  }

  const uint write_len = grow ? cache_len + 1u : 1u;
  const ulong cache_elements = (ulong)batch_size * num_heads * write_len * depth;
  if ((ulong)g.x >= cache_elements)
    return;

  const uint d = g.x % depth;
  const uint t = (g.x / depth) % write_len;
  const uint h = (g.x / (depth * write_len)) % num_heads;
  const uint b = g.x / (depth * write_len * num_heads);
  const ulong dst = (((ulong)b * num_heads + h) * new_cap
                     + (grow ? t : cache_len)) * depth + d;
  device T* cache = plane == 1u ? cache_k : cache_v;

  if (grow && t < cache_len) {
    device const T* old_cache = plane == 1u ? old_k : old_v;
    const ulong src = (((ulong)b * num_heads + h) * old_cap + t) * depth + d;
    cache[dst] = old_cache[src];
    return;
  }

  const uint kv_head = h / (num_heads / num_kv_heads);
  const uint fused_width = (num_heads + 2u * num_kv_heads) * depth;
  const ulong row_base = (ulong)b * fused_width;
  if (plane == 1u) {
    device const T* k_row = fused + row_base
                            + (ulong)(num_heads + kv_head) * depth;
    cache[dst] = (T)ct2_qkv_rotate(k_row, sin, cos, d, rotary_dim, interleave);
  } else {
    const ulong v_base = (ulong)(num_heads + num_kv_heads + kv_head) * depth;
    cache[dst] = fused[row_base + v_base + d];
  }
}

#define CT2_QKV_POST_KERNELS(TYPE, SUFFIX)                                                    \
kernel void ct2_qkv_post_append_##SUFFIX(                                                    \
    device const TYPE* fused [[buffer(0)]], device const TYPE* sin [[buffer(1)]],             \
    device const TYPE* cos [[buffer(2)]], device const TYPE* old_k [[buffer(3)]],             \
    device const TYPE* old_v [[buffer(4)]], device TYPE* q [[buffer(5)]],                     \
    device TYPE* cache_k [[buffer(6)]], device TYPE* cache_v [[buffer(7)]],                   \
    constant uint& batch_size [[buffer(8)]], constant uint& num_heads [[buffer(9)]],          \
    constant uint& num_kv_heads [[buffer(10)]], constant uint& cache_len [[buffer(11)]],      \
    constant uint& old_cap [[buffer(12)]], constant uint& new_cap [[buffer(13)]],             \
    constant uint& depth [[buffer(14)]], constant uint& rotary_dim [[buffer(15)]],            \
    constant uint& interleave [[buffer(16)]], uint2 g [[thread_position_in_grid]]) {          \
  ct2_qkv_post_impl<TYPE>(fused, sin, cos, old_k, old_v, q, cache_k, cache_v, batch_size,     \
                           num_heads, num_kv_heads, cache_len, old_cap, new_cap, depth,        \
                           rotary_dim, interleave, false, g);                                 \
}                                                                                            \
kernel void ct2_qkv_post_grow_##SUFFIX(                                                      \
    device const TYPE* fused [[buffer(0)]], device const TYPE* sin [[buffer(1)]],             \
    device const TYPE* cos [[buffer(2)]], device const TYPE* old_k [[buffer(3)]],             \
    device const TYPE* old_v [[buffer(4)]], device TYPE* q [[buffer(5)]],                     \
    device TYPE* cache_k [[buffer(6)]], device TYPE* cache_v [[buffer(7)]],                   \
    constant uint& batch_size [[buffer(8)]], constant uint& num_heads [[buffer(9)]],          \
    constant uint& num_kv_heads [[buffer(10)]], constant uint& cache_len [[buffer(11)]],      \
    constant uint& old_cap [[buffer(12)]], constant uint& new_cap [[buffer(13)]],             \
    constant uint& depth [[buffer(14)]], constant uint& rotary_dim [[buffer(15)]],            \
    constant uint& interleave [[buffer(16)]], uint2 g [[thread_position_in_grid]]) {          \
  ct2_qkv_post_impl<TYPE>(fused, sin, cos, old_k, old_v, q, cache_k, cache_v, batch_size,     \
                           num_heads, num_kv_heads, cache_len, old_cap, new_cap, depth,        \
                           rotary_dim, interleave, true, g);                                  \
}

CT2_QKV_POST_KERNELS(float, float)
CT2_QKV_POST_KERNELS(half, half)
#undef CT2_QKV_POST_KERNELS

// ---- Normalizations (one threadgroup per row, fixed power-of-two reduction) ----
// Reductions accumulate in float; 1.0f/sqrt is used (not rsqrt) to match the CPU kernels.
constant uint CT2_NORM_TG = 256;

template <typename T>
inline void ct2_rms_norm_impl(device const T* input, device const T* gamma, device T* output,
                              uint depth, float epsilon, uint use_residual,
                              uint row, uint tid, threadgroup float* scratch) {
  device const T* x = input + (ulong)row * (ulong)depth;
  device T* y = output + (ulong)row * (ulong)depth;

  float local_ss = 0.0f;
  for (uint j = tid; j < depth; j += CT2_NORM_TG) {
    const float v = (float)x[j];
    local_ss += v * v;
  }
  scratch[tid] = local_ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint s = CT2_NORM_TG / 2u; s > 0u; s >>= 1) {
    if (tid < s)
      scratch[tid] += scratch[tid + s];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const float inv_rms = 1.0f / sqrt(scratch[0] / (float)depth + epsilon);
  for (uint j = tid; j < depth; j += CT2_NORM_TG) {
    const float g = (float)gamma[j];
    y[j] = (T)((float)x[j] * inv_rms * (use_residual != 0u ? (1.0f + g) : g));
  }
}

kernel void ct2_rms_norm_float(device const float* input  [[buffer(0)]],
                               device const float* gamma  [[buffer(1)]],
                               device float* output        [[buffer(2)]],
                               constant uint& depth         [[buffer(3)]],
                               constant float& epsilon      [[buffer(4)]],
                               constant uint& use_residual  [[buffer(5)]],
                               uint row [[threadgroup_position_in_grid]],
                               uint tid [[thread_position_in_threadgroup]]) {
  threadgroup float scratch[CT2_NORM_TG];
  ct2_rms_norm_impl<float>(input, gamma, output, depth, epsilon, use_residual, row, tid, scratch);
}

kernel void ct2_rms_norm_half(device const half* input  [[buffer(0)]],
                              device const half* gamma  [[buffer(1)]],
                              device half* output        [[buffer(2)]],
                              constant uint& depth         [[buffer(3)]],
                              constant float& epsilon      [[buffer(4)]],
                              constant uint& use_residual  [[buffer(5)]],
                              uint row [[threadgroup_position_in_grid]],
                              uint tid [[thread_position_in_threadgroup]]) {
  threadgroup float scratch[CT2_NORM_TG];
  ct2_rms_norm_impl<half>(input, gamma, output, depth, epsilon, use_residual, row, tid, scratch);
}

// Fused residual-add + RMSNorm. Writes BOTH sum = a + b (the new residual-stream value,
// needed by the next residual add) and normed = rmsnorm(sum) * (use_residual ? 1+g : g).
// vs separate Add+RMSNorm this removes one kernel launch and one device read pass (the Add
// writes sum, then the norm re-reads it; here phase 2 re-reads the sum we just wrote — 3
// reads instead of 4). Same tree reduction as ct2_rms_norm (SIMD-group reduction lost; see
// the perf log). Buffers: a, b, gamma, sum_out, normed_out, then depth/epsilon/use_residual.
template <typename T>
inline void ct2_add_rms_norm_impl(device const T* a, device const T* b, device const T* gamma,
                                  device T* sum_out, device T* normed_out,
                                  uint depth, float epsilon, uint use_residual,
                                  uint row, uint tid, threadgroup float* scratch) {
  const ulong base = (ulong)row * (ulong)depth;
  device const T* a_r = a + base;
  device const T* b_r = b + base;
  device T* s_r = sum_out + base;
  device T* y_r = normed_out + base;

  float local_ss = 0.0f;
  for (uint j = tid; j < depth; j += CT2_NORM_TG) {
    const float v = (float)a_r[j] + (float)b_r[j];
    s_r[j] = (T)v;
    local_ss += v * v;
  }
  scratch[tid] = local_ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint s = CT2_NORM_TG / 2u; s > 0u; s >>= 1) {
    if (tid < s)
      scratch[tid] += scratch[tid + s];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const float inv_rms = 1.0f / sqrt(scratch[0] / (float)depth + epsilon);
  for (uint j = tid; j < depth; j += CT2_NORM_TG) {
    const float g = (float)gamma[j];
    y_r[j] = (T)((float)s_r[j] * inv_rms * (use_residual != 0u ? (1.0f + g) : g));
  }
}

kernel void ct2_add_rms_norm_float(device const float* a [[buffer(0)]],
                                   device const float* b [[buffer(1)]],
                                   device const float* gamma [[buffer(2)]],
                                   device float* sum_out    [[buffer(3)]],
                                   device float* normed_out [[buffer(4)]],
                                   constant uint& depth        [[buffer(5)]],
                                   constant float& epsilon     [[buffer(6)]],
                                   constant uint& use_residual [[buffer(7)]],
                                   uint row [[threadgroup_position_in_grid]],
                                   uint tid [[thread_position_in_threadgroup]]) {
  threadgroup float scratch[CT2_NORM_TG];
  ct2_add_rms_norm_impl<float>(a, b, gamma, sum_out, normed_out, depth, epsilon, use_residual,
                               row, tid, scratch);
}

kernel void ct2_add_rms_norm_half(device const half* a [[buffer(0)]],
                                  device const half* b [[buffer(1)]],
                                  device const half* gamma [[buffer(2)]],
                                  device half* sum_out    [[buffer(3)]],
                                  device half* normed_out [[buffer(4)]],
                                  constant uint& depth        [[buffer(5)]],
                                  constant float& epsilon     [[buffer(6)]],
                                  constant uint& use_residual [[buffer(7)]],
                                  uint row [[threadgroup_position_in_grid]],
                                  uint tid [[thread_position_in_threadgroup]]) {
  threadgroup float scratch[CT2_NORM_TG];
  ct2_add_rms_norm_impl<half>(a, b, gamma, sum_out, normed_out, depth, epsilon, use_residual,
                              row, tid, scratch);
}

template <typename T>
inline void ct2_layer_norm_impl(device const T* input, device const T* gamma,
                                device const T* beta, device T* output,
                                uint depth, float epsilon,
                                uint row, uint tid,
                                threadgroup float* s_sum, threadgroup float* s_sq) {
  device const T* x = input + (ulong)row * (ulong)depth;
  device T* y = output + (ulong)row * (ulong)depth;

  float local_sum = 0.0f;
  float local_sq = 0.0f;
  for (uint j = tid; j < depth; j += CT2_NORM_TG) {
    const float v = (float)x[j];
    local_sum += v;
    local_sq += v * v;
  }
  s_sum[tid] = local_sum;
  s_sq[tid] = local_sq;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint s = CT2_NORM_TG / 2u; s > 0u; s >>= 1) {
    if (tid < s) {
      s_sum[tid] += s_sum[tid + s];
      s_sq[tid] += s_sq[tid + s];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const float mean = s_sum[0] / (float)depth;
  const float variance = max(s_sq[0] / (float)depth - mean * mean, 0.0f);
  const float rstd = 1.0f / sqrt(variance + epsilon);
  for (uint j = tid; j < depth; j += CT2_NORM_TG)
    y[j] = (T)(((float)x[j] - mean) * rstd * (float)gamma[j] + (float)beta[j]);
}

kernel void ct2_layer_norm_float(device const float* input  [[buffer(0)]],
                                 device const float* gamma  [[buffer(1)]],
                                 device const float* beta   [[buffer(2)]],
                                 device float* output        [[buffer(3)]],
                                 constant uint& depth         [[buffer(4)]],
                                 constant float& epsilon      [[buffer(5)]],
                                 uint row [[threadgroup_position_in_grid]],
                                 uint tid [[thread_position_in_threadgroup]]) {
  threadgroup float s_sum[CT2_NORM_TG];
  threadgroup float s_sq[CT2_NORM_TG];
  ct2_layer_norm_impl<float>(input, gamma, beta, output, depth, epsilon, row, tid, s_sum, s_sq);
}

kernel void ct2_layer_norm_half(device const half* input  [[buffer(0)]],
                                device const half* gamma  [[buffer(1)]],
                                device const half* beta   [[buffer(2)]],
                                device half* output        [[buffer(3)]],
                                constant uint& depth         [[buffer(4)]],
                                constant float& epsilon      [[buffer(5)]],
                                uint row [[threadgroup_position_in_grid]],
                                uint tid [[thread_position_in_threadgroup]]) {
  threadgroup float s_sum[CT2_NORM_TG];
  threadgroup float s_sq[CT2_NORM_TG];
  ct2_layer_norm_impl<half>(input, gamma, beta, output, depth, epsilon, row, tid, s_sum, s_sq);
}

// Fused residual-add + LayerNorm (the LayerNorm analogue of ct2_add_rms_norm). Writes
// sum = a + b (new residual stream) and normed = (sum-mean)/sqrt(var+eps)*gamma + beta.
// Uses 1.0f/sqrt (NOT rsqrt) so the result double-rounds like the CPU's 1.0/std::sqrt under
// the library's fast-math default (see apple-silicon/math-functions-and-numeric-parity.md).
template <typename T>
inline void ct2_add_layer_norm_impl(device const T* a, device const T* b,
                                    device const T* gamma, device const T* beta,
                                    device T* sum_out, device T* normed_out,
                                    uint depth, float epsilon, uint row, uint tid,
                                    threadgroup float* s_sum, threadgroup float* s_sq) {
  const ulong base = (ulong)row * (ulong)depth;
  device const T* a_r = a + base;
  device const T* b_r = b + base;
  device T* s_r = sum_out + base;
  device T* y_r = normed_out + base;

  float local_sum = 0.0f;
  float local_sq = 0.0f;
  for (uint j = tid; j < depth; j += CT2_NORM_TG) {
    const float v = (float)a_r[j] + (float)b_r[j];
    s_r[j] = (T)v;
    local_sum += v;
    local_sq += v * v;
  }
  s_sum[tid] = local_sum;
  s_sq[tid] = local_sq;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint s = CT2_NORM_TG / 2u; s > 0u; s >>= 1) {
    if (tid < s) {
      s_sum[tid] += s_sum[tid + s];
      s_sq[tid] += s_sq[tid + s];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const float mean = s_sum[0] / (float)depth;
  const float variance = max(s_sq[0] / (float)depth - mean * mean, 0.0f);
  const float rstd = 1.0f / sqrt(variance + epsilon);
  for (uint j = tid; j < depth; j += CT2_NORM_TG)
    y_r[j] = (T)(((float)s_r[j] - mean) * rstd * (float)gamma[j] + (float)beta[j]);
}

kernel void ct2_add_layer_norm_float(device const float* a [[buffer(0)]],
                                     device const float* b [[buffer(1)]],
                                     device const float* gamma [[buffer(2)]],
                                     device const float* beta  [[buffer(3)]],
                                     device float* sum_out    [[buffer(4)]],
                                     device float* normed_out [[buffer(5)]],
                                     constant uint& depth     [[buffer(6)]],
                                     constant float& epsilon  [[buffer(7)]],
                                     uint row [[threadgroup_position_in_grid]],
                                     uint tid [[thread_position_in_threadgroup]]) {
  threadgroup float s_sum[CT2_NORM_TG];
  threadgroup float s_sq[CT2_NORM_TG];
  ct2_add_layer_norm_impl<float>(a, b, gamma, beta, sum_out, normed_out, depth, epsilon,
                                 row, tid, s_sum, s_sq);
}

kernel void ct2_add_layer_norm_half(device const half* a [[buffer(0)]],
                                    device const half* b [[buffer(1)]],
                                    device const half* gamma [[buffer(2)]],
                                    device const half* beta  [[buffer(3)]],
                                    device half* sum_out    [[buffer(4)]],
                                    device half* normed_out [[buffer(5)]],
                                    constant uint& depth     [[buffer(6)]],
                                    constant float& epsilon  [[buffer(7)]],
                                    uint row [[threadgroup_position_in_grid]],
                                    uint tid [[thread_position_in_threadgroup]]) {
  threadgroup float s_sum[CT2_NORM_TG];
  threadgroup float s_sq[CT2_NORM_TG];
  ct2_add_layer_norm_impl<half>(a, b, gamma, beta, sum_out, normed_out, depth, epsilon,
                                row, tid, s_sum, s_sq);
}

// ---- Rotary (RoPE) ----  one thread per element of the [batch*max_time, depth] tensor.
// sin/cos are indexed by time only (t * ndims). Elements >= ndims are copied through.
template <typename T>
inline void ct2_rotary_impl(device const T* input, device const T* sin, device const T* cos,
                            device T* output, uint max_time, uint ndims, uint depth,
                            uint interleave, uint gid) {
  const uint row = gid / depth;
  const uint e = gid - row * depth;
  const uint t = row % max_time;

  device const T* x = input + (ulong)row * (ulong)depth;
  device T* y = output + (ulong)row * (ulong)depth;

  if (e >= ndims) {
    y[e] = x[e];
    return;
  }

  device const T* s = sin + (ulong)t * (ulong)ndims;
  device const T* c = cos + (ulong)t * (ulong)ndims;
  const uint middle = ndims / 2u;

  float pair;
  if (interleave != 0u)
    pair = (e % 2u == 0u) ? -(float)x[e + 1u] : (float)x[e - 1u];
  else
    pair = (e < middle) ? -(float)x[e + middle] : (float)x[e - middle];

  y[e] = (T)((float)x[e] * (float)c[e] + pair * (float)s[e]);
}

kernel void ct2_rotary_float(device const float* input [[buffer(0)]],
                             device const float* sin   [[buffer(1)]],
                             device const float* cos   [[buffer(2)]],
                             device float* output       [[buffer(3)]],
                             constant uint& max_time     [[buffer(4)]],
                             constant uint& ndims        [[buffer(5)]],
                             constant uint& depth        [[buffer(6)]],
                             constant uint& interleave   [[buffer(7)]],
                             uint gid [[thread_position_in_grid]]) {
  ct2_rotary_impl<float>(input, sin, cos, output, max_time, ndims, depth, interleave, gid);
}

kernel void ct2_rotary_half(device const half* input [[buffer(0)]],
                            device const half* sin   [[buffer(1)]],
                            device const half* cos   [[buffer(2)]],
                            device half* output       [[buffer(3)]],
                            constant uint& max_time     [[buffer(4)]],
                            constant uint& ndims        [[buffer(5)]],
                            constant uint& depth        [[buffer(6)]],
                            constant uint& interleave   [[buffer(7)]],
                            uint gid [[thread_position_in_grid]]) {
  ct2_rotary_impl<half>(input, sin, cos, output, max_time, ndims, depth, interleave, gid);
}

// ---- Fused bias-add + activation ----  out[i] = act(value[i] + bias[i % depth] + res[i]).
// `act` matches the ActivationType enum (0 ReLU, 1 GELUTanh, 2 Swish, 3 GELU(erf),
// 4 GELUSigmoid, 5 Tanh, 6 Sigmoid); any other value means no activation. Formulas mirror
// the CPU kernels exactly.
// Metal has no built-in erf, so approximate it (Abramowitz & Stegun 7.1.26, max abs
// error ~1.5e-7 — comfortably within the float32 test tolerance). Used for exact GELU.
inline float ct2_erf(float x) {
  const float a1 = 0.254829592f, a2 = -0.284496736f, a3 = 1.421413741f;
  const float a4 = -1.453152027f, a5 = 1.061405429f, p = 0.3275911f;
  const float s = (x < 0.0f) ? -1.0f : 1.0f;
  const float ax = fabs(x);
  const float t = 1.0f / (1.0f + p * ax);
  const float y = 1.0f - (((((a5 * t + a4) * t) + a3) * t + a2) * t + a1) * t * exp(-ax * ax);
  return s * y;
}

// Metal's tanh(x) computes (exp(2x)-1)/(exp(2x)+1); for large |x| exp(2x) overflows to Inf
// and Inf/Inf = NaN, whereas tanh mathematically saturates to +-1. tanh(+-15) already equals
// +-1.0 in float32, so clamping the argument to [-15,15] is exact for the saturated region and
// avoids the overflow. This bites GELU-tanh on Gemma2, whose large deep-layer activations make
// the cubic argument huge (NaN -> <pad> collapse on the GPU; CPU std::tanh saturates correctly).
inline float ct2_tanh_safe(float x) {
  return tanh(clamp(x, -15.0f, 15.0f));
}

inline float ct2_apply_activation(float v, int act) {
  switch (act) {
    case 0: return max(v, 0.0f);
    case 1: { const float u = 0.7978845608028654f * (v + 0.044715f * v * v * v);
              return 0.5f * v * (1.0f + ct2_tanh_safe(u)); }
    case 2: return v / (1.0f + exp(-v));
    case 3: return 0.5f * v * (1.0f + ct2_erf(v * 0.7071067811865475f));
    case 4: return v / (1.0f + exp(-1.702f * v));
    case 5: return ct2_tanh_safe(v);
    case 6: return 1.0f / (1.0f + exp(-v));
    default: return v;
  }
}

// bias is indexed (gid / inner) % depth: inner = 1 is the last-axis case, inner = the
// product of the dims after the bias axis otherwise (e.g. Conv1D's [batch, C, L] output
// with a per-channel bias: inner = L).
template <typename T>
inline void ct2_bias_add_impl(device const T* value, device const T* bias,
                              device const T* residual, device T* output,
                              uint depth, uint has_residual, int act, uint inner, uint gid) {
  float v = (float)value[gid] + (float)bias[(gid / inner) % depth];
  if (has_residual != 0u)
    v += (float)residual[gid];
  output[gid] = (T)ct2_apply_activation(v, act);
}

kernel void ct2_bias_add_float(device const float* value    [[buffer(0)]],
                               device const float* bias     [[buffer(1)]],
                               device const float* residual [[buffer(2)]],
                               device float* output         [[buffer(3)]],
                               constant uint& depth          [[buffer(4)]],
                               constant uint& has_residual   [[buffer(5)]],
                               constant int& act             [[buffer(6)]],
                               constant uint& inner          [[buffer(7)]],
                               uint gid [[thread_position_in_grid]]) {
  ct2_bias_add_impl<float>(value, bias, residual, output, depth, has_residual, act, inner, gid);
}

kernel void ct2_bias_add_half(device const half* value    [[buffer(0)]],
                              device const half* bias     [[buffer(1)]],
                              device const half* residual [[buffer(2)]],
                              device half* output         [[buffer(3)]],
                              constant uint& depth          [[buffer(4)]],
                              constant uint& has_residual   [[buffer(5)]],
                              constant int& act             [[buffer(6)]],
                              constant uint& inner          [[buffer(7)]],
                              uint gid [[thread_position_in_grid]]) {
  ct2_bias_add_impl<half>(value, bias, residual, output, depth, has_residual, act, inner, gid);
}

// ---- Standalone activation ----  out[i] = act(in[i]).  `act` matches ActivationType.
template <typename T>
inline void ct2_activation_impl(device const T* x, device T* y, int act, uint gid) {
  y[gid] = (T)ct2_apply_activation((float)x[gid], act);
}

kernel void ct2_activation_float(device const float* x [[buffer(0)]],
                                 device float* y        [[buffer(1)]],
                                 constant int& act       [[buffer(2)]],
                                 uint gid [[thread_position_in_grid]]) {
  ct2_activation_impl<float>(x, y, act, gid);
}

kernel void ct2_activation_half(device const half* x [[buffer(0)]],
                                device half* y        [[buffer(1)]],
                                constant int& act      [[buffer(2)]],
                                uint gid [[thread_position_in_grid]]) {
  ct2_activation_impl<half>(x, y, act, gid);
}

// ---- Elementwise multiply ----  c[i] = a[i] * (b_is_scalar ? scalar : b[i]).
// When b_is_scalar, the scalar is passed by value (the scalar operand may live on the
// host / a different device), and the b buffer is an unused dummy.
template <typename T>
inline void ct2_mul_impl(device const T* a, device const T* b, device T* c,
                         uint b_is_scalar, float scalar, uint gid) {
  const float bv = (b_is_scalar != 0u) ? scalar : (float)b[gid];
  c[gid] = (T)((float)a[gid] * bv);
}

kernel void ct2_mul_float(device const float* a [[buffer(0)]],
                          device const float* b [[buffer(1)]],
                          device float* c        [[buffer(2)]],
                          constant uint& b_is_scalar [[buffer(3)]],
                          constant float& scalar     [[buffer(4)]],
                          uint gid [[thread_position_in_grid]]) {
  ct2_mul_impl<float>(a, b, c, b_is_scalar, scalar, gid);
}

kernel void ct2_mul_half(device const half* a [[buffer(0)]],
                         device const half* b [[buffer(1)]],
                         device half* c        [[buffer(2)]],
                         constant uint& b_is_scalar [[buffer(3)]],
                         constant float& scalar     [[buffer(4)]],
                         uint gid [[thread_position_in_grid]]) {
  ct2_mul_impl<half>(a, b, c, b_is_scalar, scalar, gid);
}

// ---- INT8 quantization ----
// CT2's int8 scheme is symmetric per-row dynamic quantization (no zero-point):
// scale = 127 / amax(row), y = round_or_truncate(x * scale). One threadgroup per row,
// same fixed power-of-two tree reduction as the norms. Divisions use precise::divide:
// the CPU reference divides with IEEE semantics, and the Quantize op tests compare the
// scales near-exactly — fast-math division is not correctly rounded.
constant uint CT2_QUANT_TG = 256;

template <typename T>
inline void ct2_quantize_s8_impl(device const T* input, device char* output,
                                 device float* scales,
                                 uint depth, uint round_before_cast,
                                 uint row, uint tid, threadgroup float* scratch) {
  device const T* x = input + (ulong)row * (ulong)depth;
  device char* y = output + (ulong)row * (ulong)depth;

  float local_amax = 0.0f;
  for (uint j = tid; j < depth; j += CT2_QUANT_TG)
    local_amax = max(local_amax, fabs((float)x[j]));
  scratch[tid] = local_amax;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint s = CT2_QUANT_TG / 2u; s > 0u; s >>= 1) {
    if (tid < s)
      scratch[tid] = max(scratch[tid], scratch[tid + s]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const float amax = scratch[0];
  const float scale = (amax != 0.0f) ? precise::divide(127.0f, amax) : 1.0f;
  if (tid == 0u)
    scales[row] = scale;

  // rint = round half to even, matching the CPU's nearbyintf / vrndnq_f32; the
  // legacy (round_before_cast=false) path truncates toward zero like a C cast.
  for (uint j = tid; j < depth; j += CT2_QUANT_TG) {
    const float v = (float)x[j] * scale;
    y[j] = (char)(round_before_cast != 0u ? rint(v) : v);
  }
}

kernel void ct2_quantize_s8_float(device const float* input [[buffer(0)]],
                                  device char* output        [[buffer(1)]],
                                  device float* scales       [[buffer(2)]],
                                  constant uint& depth        [[buffer(3)]],
                                  constant uint& round_before_cast [[buffer(4)]],
                                  uint row [[threadgroup_position_in_grid]],
                                  uint tid [[thread_position_in_threadgroup]]) {
  threadgroup float scratch[CT2_QUANT_TG];
  ct2_quantize_s8_impl<float>(input, output, scales, depth, round_before_cast, row, tid, scratch);
}

kernel void ct2_quantize_s8_half(device const half* input [[buffer(0)]],
                                 device char* output       [[buffer(1)]],
                                 device float* scales      [[buffer(2)]],
                                 constant uint& depth       [[buffer(3)]],
                                 constant uint& round_before_cast [[buffer(4)]],
                                 uint row [[threadgroup_position_in_grid]],
                                 uint tid [[thread_position_in_threadgroup]]) {
  threadgroup float scratch[CT2_QUANT_TG];
  ct2_quantize_s8_impl<half>(input, output, scales, depth, round_before_cast, row, tid, scratch);
}

// ---- INT8 dequantization (simple form) ----  y = (float)x * (1 / scale[row]).
// The reciprocal-then-multiply spelling matches the CPU kernel exactly (it precomputes
// r_scale = 1/scale per row); one thread per element.
template <typename T>
inline void ct2_dequantize_s8_impl(device const char* input, device const float* scales,
                                   device T* output, uint depth, uint gid) {
  const uint row = gid / depth;
  const float r_scale = precise::divide(1.0f, scales[row]);
  output[gid] = (T)((float)input[gid] * r_scale);
}

kernel void ct2_dequantize_s8_float(device const char* input   [[buffer(0)]],
                                    device const float* scales [[buffer(1)]],
                                    device float* output       [[buffer(2)]],
                                    constant uint& depth        [[buffer(3)]],
                                    uint gid [[thread_position_in_grid]]) {
  ct2_dequantize_s8_impl<float>(input, scales, output, depth, gid);
}

kernel void ct2_dequantize_s8_half(device const char* input   [[buffer(0)]],
                                   device const float* scales [[buffer(1)]],
                                   device half* output        [[buffer(2)]],
                                   constant uint& depth        [[buffer(3)]],
                                   uint gid [[thread_position_in_grid]]) {
  ct2_dequantize_s8_impl<half>(input, scales, output, depth, gid);
}

// ---- INT8 GEMM-output dequantization ----  the Dense epilogue for quantized GEMM:
// y[i][j] = act(((float)c[i][j] * (1/a_scale[i])) / b_scale[j] + bias[j]).
// a_scale is the dynamic per-row activation scale, b_scale the static per-output-channel
// weight scale (the !trans_a && trans_b layout Dense always uses). Operation order and
// the reciprocal/divide split mirror the CPU kernel. One thread per element.
template <typename T>
inline void ct2_dequant_gemm_out_impl(device const int* c, device const float* a_scale,
                                      device const float* b_scale, device const T* bias,
                                      device T* y, uint depth, uint has_bias, int act,
                                      uint gid) {
  const uint row = gid / depth;
  const uint col = gid - row * depth;
  float v = (float)c[gid] * precise::divide(1.0f, a_scale[row]);
  v = precise::divide(v, b_scale[col]);
  if (has_bias != 0u)
    v += (float)bias[col];
  y[gid] = (T)ct2_apply_activation(v, act);
}

kernel void ct2_dequant_gemm_out_float(device const int* c        [[buffer(0)]],
                                       device const float* a_scale [[buffer(1)]],
                                       device const float* b_scale [[buffer(2)]],
                                       device const float* bias    [[buffer(3)]],
                                       device float* y             [[buffer(4)]],
                                       constant uint& depth         [[buffer(5)]],
                                       constant uint& has_bias      [[buffer(6)]],
                                       constant int& act            [[buffer(7)]],
                                       uint gid [[thread_position_in_grid]]) {
  ct2_dequant_gemm_out_impl<float>(c, a_scale, b_scale, bias, y, depth, has_bias, act, gid);
}

kernel void ct2_dequant_gemm_out_half(device const int* c        [[buffer(0)]],
                                      device const float* a_scale [[buffer(1)]],
                                      device const float* b_scale [[buffer(2)]],
                                      device const half* bias     [[buffer(3)]],
                                      device half* y              [[buffer(4)]],
                                      constant uint& depth         [[buffer(5)]],
                                      constant uint& has_bias      [[buffer(6)]],
                                      constant int& act            [[buffer(7)]],
                                      uint gid [[thread_position_in_grid]]) {
  ct2_dequant_gemm_out_impl<half>(c, a_scale, b_scale, bias, y, depth, has_bias, act, gid);
}

// ---- INT8 GEMM (native) ----  C(int32, m*n) = alpha * op(A) * op(B), beta == 0 (the
// only form CT2's quantized Dense and the int8 Gemm tests use; alpha is integral so the
// product stays exact). int8 stays int8 end-to-end: operands are staged through
// threadgroup memory as char and every multiply-accumulate runs in int32 — bit-exact by
// construction, no float detour. MPS has no integer GEMM and simdgroup_matrix has no
// int8 element type (MSL spec 2.4: half/bfloat/float only), so this is hand-tiled.
//
// Each 16x16 threadgroup computes a 64x64 tile of C, looping over k in 32-deep chunks;
// each thread accumulates a 4x4 register micro-tile. Both staging tiles are stored
// depth-major ([kk][i] / [kk][j]) so the inner loop reads both contiguously regardless
// of the transpose flags, which are resolved once at tile-load time. Out-of-range loads
// stage 0 (a no-op in the dot product), so only the C store needs an edge guard.
constant uint CT2_GEMM_S8_BM = 64;
constant uint CT2_GEMM_S8_BN = 64;
constant uint CT2_GEMM_S8_BK = 32;

kernel void ct2_gemm_s8(device const char* a [[buffer(0)]],
                        device const char* b [[buffer(1)]],
                        device int* c         [[buffer(2)]],
                        constant uint& m      [[buffer(3)]],
                        constant uint& n      [[buffer(4)]],
                        constant uint& k      [[buffer(5)]],
                        constant uint& lda    [[buffer(6)]],
                        constant uint& ldb    [[buffer(7)]],
                        constant uint& ldc    [[buffer(8)]],
                        constant uint& trans_a [[buffer(9)]],
                        constant uint& trans_b [[buffer(10)]],
                        constant int& alpha    [[buffer(11)]],
                        uint2 tg  [[threadgroup_position_in_grid]],
                        uint2 tid [[thread_position_in_threadgroup]]) {
  threadgroup char As[CT2_GEMM_S8_BK][CT2_GEMM_S8_BM];  // As[kk][i]: A rows, depth-major
  threadgroup char Bs[CT2_GEMM_S8_BK][CT2_GEMM_S8_BN];  // Bs[kk][j]: B cols, depth-major

  const uint row0 = tg.y * CT2_GEMM_S8_BM;
  const uint col0 = tg.x * CT2_GEMM_S8_BN;
  const uint lin = tid.y * 16u + tid.x;  // 0..255

  int4 acc[4] = {int4(0), int4(0), int4(0), int4(0)};  // acc[r][s]: micro-tile row r, col s

  for (uint k0 = 0; k0 < k; k0 += CT2_GEMM_S8_BK) {
    for (uint t = lin; t < CT2_GEMM_S8_BM * CT2_GEMM_S8_BK; t += 256u) {
      const uint i = t / CT2_GEMM_S8_BK;
      const uint kk = t - i * CT2_GEMM_S8_BK;
      const uint gi = row0 + i;
      const uint gk = k0 + kk;
      char v = 0;
      if (gi < m && gk < k)
        v = (trans_a != 0u) ? a[(ulong)gk * lda + gi] : a[(ulong)gi * lda + gk];
      As[kk][i] = v;
    }
    for (uint t = lin; t < CT2_GEMM_S8_BK * CT2_GEMM_S8_BN; t += 256u) {
      const uint kk = t / CT2_GEMM_S8_BN;
      const uint j = t - kk * CT2_GEMM_S8_BN;
      const uint gj = col0 + j;
      const uint gk = k0 + kk;
      char v = 0;
      if (gj < n && gk < k)
        v = (trans_b != 0u) ? b[(ulong)gj * ldb + gk] : b[(ulong)gk * ldb + gj];
      Bs[kk][j] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // The depth-major tiles make both operand reads contiguous char4s (tid.{x,y}*4 is
    // 4-aligned and the tile rows are 64-byte aligned), 4 MACs per int4 op.
    for (uint kk = 0; kk < CT2_GEMM_S8_BK; ++kk) {
      const int4 av = int4(*(const threadgroup char4*)(&As[kk][tid.y * 4u]));
      const int4 bv = int4(*(const threadgroup char4*)(&Bs[kk][tid.x * 4u]));
      acc[0] += av.x * bv;
      acc[1] += av.y * bv;
      acc[2] += av.z * bv;
      acc[3] += av.w * bv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (uint r = 0; r < 4u; ++r) {
    const uint gi = row0 + tid.y * 4u + r;
    if (gi >= m)
      continue;
    for (uint s = 0; s < 4u; ++s) {
      const uint gj = col0 + tid.x * 4u + s;
      if (gj < n)
        c[(ulong)gi * ldc + gj] = alpha * acc[r][s];
    }
  }
}

// ---- INT8 GEMV ----  the small-m fast path (autoregressive decode runs every Dense at
// m = batch). The tiled kernel wastes 63/64 of its A-tile there; this one assigns one
// SIMD-group per output element instead: lanes stride the k axis in char4 steps and a
// single simd_sum folds the int32 partials. Dense layout only (!trans_a && trans_b, so
// both the A row and the B row are k-contiguous); the host routes here only when k and
// the operand alignments allow the char4 reinterpretation. This regime is memory-bound,
// and int8 moves half the bytes of fp16 — it beats the float GEMM rather than losing.
kernel void ct2_gemv_s8(device const char* a [[buffer(0)]],
                        device const char* b [[buffer(1)]],
                        device int* c         [[buffer(2)]],
                        constant uint& n      [[buffer(3)]],
                        constant uint& k      [[buffer(4)]],
                        constant uint& lda    [[buffer(5)]],
                        constant uint& ldb    [[buffer(6)]],
                        constant uint& ldc    [[buffer(7)]],
                        constant int& alpha   [[buffer(8)]],
                        uint2 tg  [[threadgroup_position_in_grid]],
                        uint simd_size [[threads_per_simdgroup]],
                        uint simd_lane [[thread_index_in_simdgroup]],
                        uint simd_group [[simdgroup_index_in_threadgroup]]) {
  const uint i = tg.y;
  const uint j = tg.x * 8u + simd_group;  // 8 SIMD-groups per threadgroup (see host)
  if (j >= n)
    return;  // uniform per SIMD-group, so the simd_sum below stays in uniform control flow

  device const char4* a4 = (device const char4*)(a + (ulong)i * lda);
  device const char4* b4 = (device const char4*)(b + (ulong)j * ldb);
  const uint kvec = k / 4u;

  int acc = 0;
  for (uint v = simd_lane; v < kvec; v += simd_size) {
    const int4 av = int4(a4[v]);
    const int4 bv = int4(b4[v]);
    acc += av.x * bv.x + av.y * bv.y + av.z * bv.z + av.w * bv.w;
  }
  acc = simd_sum(acc);
  if (simd_lane == 0u)
    c[(ulong)i * ldc + j] = alpha * acc;
}

// ---- Strided copy ----  type-agnostic byte copy underlying Concat/Split/Slide:
// dst[i*dst_step + d] = src[i*src_step + d] for i in [0,iter), d in [0,copy_size) (bytes).
kernel void ct2_strided_copy_bytes(device const uchar* src   [[buffer(0)]],
                                   device uchar* dst          [[buffer(1)]],
                                   constant uint& copy_size    [[buffer(2)]],
                                   constant uint& src_step     [[buffer(3)]],
                                   constant uint& dst_step     [[buffer(4)]],
                                   uint g [[thread_position_in_grid]]) {
  const uint i = g / copy_size;
  const uint d = g - i * copy_size;
  dst[(ulong)i * dst_step + d] = src[(ulong)i * src_step + d];
}

// ---- Gather ----  type-agnostic byte copy, parallel across rows AND within each row.
// output[i] = data[batch_of(i) * batch_stride + indices[i] * copy_size], copy_size bytes.
// The grid is 2D: g.y indexes the gathered row, g.x a CT2_GATHER_CHUNK-byte chunk of it.
// Beam-search KV-cache reorder gathers a handful of ~megabyte rows; a one-thread-per-row
// copy leaves the GPU nearly idle there (it was the dominant decode cost for Whisper).
#define CT2_GATHER_CHUNK 16u
kernel void ct2_gather_bytes(device const uchar* data    [[buffer(0)]],
                             device const int* indices    [[buffer(1)]],
                             device uchar* output         [[buffer(2)]],
                             constant uint& copy_size      [[buffer(3)]],
                             constant uint& batch_stride   [[buffer(4)]],
                             constant uint& num_per_batch  [[buffer(5)]],
                             uint2 g [[thread_position_in_grid]]) {
  const uint i = g.y;
  const uint offset = g.x * CT2_GATHER_CHUNK;
  if (offset >= copy_size)
    return;
  const uint batch = i / num_per_batch;
  const uint read = (uint)indices[i];
  device const uchar* src = data + (ulong)batch * (ulong)batch_stride
                            + (ulong)read * (ulong)copy_size + offset;
  device uchar* dst = output + (ulong)i * (ulong)copy_size + offset;
  const uint n = min(copy_size - offset, CT2_GATHER_CHUNK);
  for (uint b = 0; b < n; ++b)
    dst[b] = src[b];
}

// ---- Transpose ----  type-agnostic permute for ranks <= 4 (leading dims padded to 1).
// One thread per element: g is the output linear index, decomposed into output coords;
// the input offset applies the permuted input strides (element units). For permutations
// that keep the innermost axis (e.g. split/combine heads' {0,2,1,3}) consecutive threads
// read consecutive input elements, so loads stay coalesced.
template <typename T>
inline void ct2_transpose_impl(device const T* x, device T* y,
                               uint4 dims, uint4 strides, uint g) {
  uint r = g;
  const uint i3 = r % dims.w; r /= dims.w;
  const uint i2 = r % dims.z; r /= dims.z;
  const uint i1 = r % dims.y;
  const uint i0 = r / dims.y;
  y[g] = x[(ulong)i0 * strides.x + (ulong)i1 * strides.y
           + (ulong)i2 * strides.z + (ulong)i3 * strides.w];
}

kernel void ct2_transpose_b1(device const uchar* x [[buffer(0)]],
                             device uchar* y [[buffer(1)]],
                             constant uint4& dims [[buffer(2)]],
                             constant uint4& strides [[buffer(3)]],
                             uint g [[thread_position_in_grid]]) {
  ct2_transpose_impl<uchar>(x, y, dims, strides, g);
}

kernel void ct2_transpose_b2(device const ushort* x [[buffer(0)]],
                             device ushort* y [[buffer(1)]],
                             constant uint4& dims [[buffer(2)]],
                             constant uint4& strides [[buffer(3)]],
                             uint g [[thread_position_in_grid]]) {
  ct2_transpose_impl<ushort>(x, y, dims, strides, g);
}

kernel void ct2_transpose_b4(device const uint* x [[buffer(0)]],
                             device uint* y [[buffer(1)]],
                             constant uint4& dims [[buffer(2)]],
                             constant uint4& strides [[buffer(3)]],
                             uint g [[thread_position_in_grid]]) {
  ct2_transpose_impl<uint>(x, y, dims, strides, g);
}

// ---- Sampling ops ----

// "a ranks before b" in the shared (value desc, index asc) total order used by TopK and
// TopPMask. index -1 marks "no candidate" and ranks after everything.
inline bool ct2_rank_before(float va, int ia, float vb, int ib) {
  if (ib < 0) return ia >= 0;
  if (ia < 0) return false;
  return va > vb || (va == vb && ia < ib);
}

// TopK: one threadgroup per row, k extract-max passes over the row. Each pass scans the
// row for the best element ranking strictly after the previously selected one, then
// tree-reduces. Values are re-read from the input at the selected index so the output is
// a bit-copy (half stays half). Tie-break is deterministic (smaller index first); the CPU
// partial_sort leaves tie order unspecified, so parity on ties is not promised. The
// host dispatches a power-of-two threadgroup size <= CT2_TOPK_MAX_TG.
constant uint CT2_TOPK_MAX_TG = 1024;

template <typename T>
inline void ct2_topk_impl(device const T* x, device T* values, device int* indices,
                          uint depth, uint k, uint row, uint tid, uint tg,
                          threadgroup float* red_v, threadgroup int* red_i,
                          threadgroup float* bound_v, threadgroup int* bound_i) {
  device const T* x_row = x + (ulong)row * (ulong)depth;
  device T* v_row = values + (ulong)row * (ulong)k;
  device int* i_row = indices + (ulong)row * (ulong)k;

  if (tid == 0u) {
    *bound_v = INFINITY;
    *bound_i = -1;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint it = 0; it < k; ++it) {
    const float bv = *bound_v;
    const int bi = *bound_i;

    float best_v = 0.0f;
    int best_i = -1;
    for (uint j = tid; j < depth; j += tg) {
      const float v = (float)x_row[j];
      // Candidate iff it ranks strictly after the current bound (bi < 0 is the initial
      // bound, before everything).
      const bool after_bound = bi < 0 || v < bv || (v == bv && (int)j > bi);
      if (after_bound && ct2_rank_before(v, (int)j, best_v, best_i)) {
        best_v = v;
        best_i = (int)j;
      }
    }
    red_v[tid] = best_v;
    red_i[tid] = best_i;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg / 2u; s > 0u; s >>= 1) {
      if (tid < s && ct2_rank_before(red_v[tid + s], red_i[tid + s], red_v[tid], red_i[tid])) {
        red_v[tid] = red_v[tid + s];
        red_i[tid] = red_i[tid + s];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
      const int sel = red_i[0] >= 0 ? red_i[0] : 0;  // k <= depth guarantees a candidate
      v_row[it] = x_row[sel];
      i_row[it] = sel;
      *bound_v = red_v[0];
      *bound_i = red_i[0];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

kernel void ct2_topk_float(device const float* x   [[buffer(0)]],
                           device float* values     [[buffer(1)]],
                           device int* indices      [[buffer(2)]],
                           constant uint& depth      [[buffer(3)]],
                           constant uint& k          [[buffer(4)]],
                           uint row [[threadgroup_position_in_grid]],
                           uint tid [[thread_position_in_threadgroup]],
                           uint tg  [[threads_per_threadgroup]]) {
  threadgroup float red_v[CT2_TOPK_MAX_TG];
  threadgroup int red_i[CT2_TOPK_MAX_TG];
  threadgroup float bound_v;
  threadgroup int bound_i;
  ct2_topk_impl<float>(x, values, indices, depth, k, row, tid, tg,
                       red_v, red_i, &bound_v, &bound_i);
}

kernel void ct2_topk_half(device const half* x   [[buffer(0)]],
                          device half* values     [[buffer(1)]],
                          device int* indices     [[buffer(2)]],
                          constant uint& depth     [[buffer(3)]],
                          constant uint& k         [[buffer(4)]],
                          uint row [[threadgroup_position_in_grid]],
                          uint tid [[thread_position_in_threadgroup]],
                          uint tg  [[threads_per_threadgroup]]) {
  threadgroup float red_v[CT2_TOPK_MAX_TG];
  threadgroup int red_i[CT2_TOPK_MAX_TG];
  threadgroup float bound_v;
  threadgroup int bound_i;
  ct2_topk_impl<half>(x, values, indices, depth, k, row, tid, tg,
                      red_v, red_i, &bound_v, &bound_i);
}

// Order-preserving float <-> uint mapping (u1 < u2 iff f1 < f2) for sort keys.
inline uint ct2_float_order_key(float f) {
  const uint u = as_type<uint>(f);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

inline float ct2_float_from_order_key(uint key) {
  const uint u = (key & 0x80000000u) ? (key & 0x7FFFFFFFu) : ~key;
  return as_type<float>(u);
}

// TopPMask: one threadgroup per row, whole row sorted in threadgroup memory (depth must
// be <= CT2_TOPP_MAX_DEPTH; the op falls back to the CPU kernel above that). Mirrors the
// CPU reference exactly: sort by probability descending, then a single thread accumulates
// the exclusive prefix sum sequentially in float — same addition order and rounding as
// the CPU loop — and y[id] = prefix < p ? x[id] : mask. Tie order is (prob desc, index
// asc), deterministic; the CPU std::sort tie order is unspecified.
constant uint CT2_TOPP_TG = 256;
constant uint CT2_TOPP_MAX_DEPTH = 4096;

template <typename T>
inline void ct2_topp_mask_impl(device const T* x, device const T* probs, device T* y,
                               float p, float mask, uint depth, uint row, uint tid,
                               threadgroup uint* keys, threadgroup ushort* ids,
                               threadgroup uint* kept_count) {
  device const T* x_row = x + (ulong)row * (ulong)depth;
  device const T* probs_row = probs + (ulong)row * (ulong)depth;
  device T* y_row = y + (ulong)row * (ulong)depth;

  // Padded power-of-two size for the bitonic network.
  uint n = 1;
  while (n < depth)
    n <<= 1;

  for (uint i = tid; i < n; i += CT2_TOPP_TG) {
    if (i < depth) {
      keys[i] = ct2_float_order_key((float)probs_row[i]);
      ids[i] = (ushort)i;
    } else {
      keys[i] = 0u;          // ranks after every real probability (probs are >= 0)
      ids[i] = 0xFFFFu;      // and after real elements on a key tie
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Bitonic sort, descending by (key, then id ascending).
  for (uint size = 2; size <= n; size <<= 1) {
    for (uint stride = size >> 1; stride > 0; stride >>= 1) {
      for (uint i = tid; i < n; i += CT2_TOPP_TG) {
        const uint partner = i ^ stride;
        if (partner > i) {
          const bool descending = (i & size) == 0u;
          const uint k1 = keys[i], k2 = keys[partner];
          const ushort d1 = ids[i], d2 = ids[partner];
          const bool first_ranks_before = k1 > k2 || (k1 == k2 && d1 < d2);
          if (first_ranks_before != descending) {
            keys[i] = k2; keys[partner] = k1;
            ids[i] = d2; ids[partner] = d1;
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  // Sequential exclusive prefix walk, same float accumulation order as the CPU loop.
  if (tid == 0u) {
    uint kept = depth;
    float total_p = 0.0f;
    for (uint r = 0; r < depth; ++r) {
      if (!(total_p < p)) {
        kept = r;
        break;
      }
      total_p += ct2_float_from_order_key(keys[r]);
    }
    *kept_count = kept;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint kept = *kept_count;
  for (uint r = tid; r < depth; r += CT2_TOPP_TG) {
    const uint id = (uint)ids[r];
    y_row[id] = r < kept ? x_row[id] : (T)mask;
  }
}

kernel void ct2_topp_mask_float(device const float* x      [[buffer(0)]],
                                device const float* probs   [[buffer(1)]],
                                device float* y             [[buffer(2)]],
                                constant uint& depth         [[buffer(3)]],
                                constant float& p            [[buffer(4)]],
                                constant float& mask         [[buffer(5)]],
                                uint row [[threadgroup_position_in_grid]],
                                uint tid [[thread_position_in_threadgroup]]) {
  threadgroup uint keys[CT2_TOPP_MAX_DEPTH];
  threadgroup ushort ids[CT2_TOPP_MAX_DEPTH];
  threadgroup uint kept_count;
  ct2_topp_mask_impl<float>(x, probs, y, p, mask, depth, row, tid, keys, ids, &kept_count);
}

kernel void ct2_topp_mask_half(device const half* x      [[buffer(0)]],
                               device const half* probs   [[buffer(1)]],
                               device half* y             [[buffer(2)]],
                               constant uint& depth        [[buffer(3)]],
                               constant float& p           [[buffer(4)]],
                               constant float& mask        [[buffer(5)]],
                               uint row [[threadgroup_position_in_grid]],
                               uint tid [[thread_position_in_threadgroup]]) {
  threadgroup uint keys[CT2_TOPP_MAX_DEPTH];
  threadgroup ushort ids[CT2_TOPP_MAX_DEPTH];
  threadgroup uint kept_count;
  ct2_topp_mask_impl<half>(x, probs, y, p, mask, depth, row, tid, keys, ids, &kept_count);
}

// Multinomial (one sample per row): inverse-CDF sampling. The uniform draw u in (0, 1]
// comes from the host (the CT2 random generator, so set_random_seed reproducibility
// holds); the kernel finds the smallest index whose inclusive prefix sum reaches
// u * sum(probs). Thread t owns the contiguous chunk [t*chunk, (t+1)*chunk); chunk sums
// are combined by thread 0 so the prefix order is the row order; the min-reduce resolves
// any rounding ambiguity at chunk boundaries to the earliest crossing.
constant uint CT2_MULTINOMIAL_TG = 256;

template <typename T>
inline void ct2_multinomial_impl(device const T* probs, device const float* uniforms,
                                 device int* output, uint depth, uint row, uint tid,
                                 threadgroup float* chunk_sum, threadgroup float* chunk_prefix,
                                 threadgroup float* target, threadgroup int* red_i) {
  device const T* probs_row = probs + (ulong)row * (ulong)depth;

  const uint chunk = (depth + CT2_MULTINOMIAL_TG - 1u) / CT2_MULTINOMIAL_TG;
  const uint begin = tid * chunk;
  const uint end = min(begin + chunk, depth);

  float s = 0.0f;
  for (uint i = begin; i < end; ++i)
    s += (float)probs_row[i];
  chunk_sum[tid] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    float running = 0.0f;
    for (uint t = 0; t < CT2_MULTINOMIAL_TG; ++t) {
      chunk_prefix[t] = running;
      running += chunk_sum[t];
    }
    *target = uniforms[row] * running;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float tgt = *target;
  int candidate = 0x7FFFFFFF;
  if (begin < end && chunk_prefix[tid] < tgt) {
    float run = chunk_prefix[tid];
    for (uint i = begin; i < end; ++i) {
      run += (float)probs_row[i];
      if (run >= tgt) {
        candidate = (int)i;
        break;
      }
    }
  }
  red_i[tid] = candidate;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint sred = CT2_MULTINOMIAL_TG / 2u; sred > 0u; sred >>= 1) {
    if (tid < sred)
      red_i[tid] = min(red_i[tid], red_i[tid + sred]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (tid == 0u)
    output[row] = red_i[0] != 0x7FFFFFFF ? red_i[0] : (int)depth - 1;
}

kernel void ct2_multinomial_float(device const float* probs    [[buffer(0)]],
                                  device const float* uniforms  [[buffer(1)]],
                                  device int* output            [[buffer(2)]],
                                  constant uint& depth           [[buffer(3)]],
                                  uint row [[threadgroup_position_in_grid]],
                                  uint tid [[thread_position_in_threadgroup]]) {
  threadgroup float chunk_sum[CT2_MULTINOMIAL_TG];
  threadgroup float chunk_prefix[CT2_MULTINOMIAL_TG];
  threadgroup float target;
  threadgroup int red_i[CT2_MULTINOMIAL_TG];
  ct2_multinomial_impl<float>(probs, uniforms, output, depth, row, tid,
                              chunk_sum, chunk_prefix, &target, red_i);
}

kernel void ct2_multinomial_half(device const half* probs     [[buffer(0)]],
                                 device const float* uniforms  [[buffer(1)]],
                                 device int* output            [[buffer(2)]],
                                 constant uint& depth           [[buffer(3)]],
                                 uint row [[threadgroup_position_in_grid]],
                                 uint tid [[thread_position_in_threadgroup]]) {
  threadgroup float chunk_sum[CT2_MULTINOMIAL_TG];
  threadgroup float chunk_prefix[CT2_MULTINOMIAL_TG];
  threadgroup float target;
  threadgroup int red_i[CT2_MULTINOMIAL_TG];
  ct2_multinomial_impl<half>(probs, uniforms, output, depth, row, tid,
                             chunk_sum, chunk_prefix, &target, red_i);
}

// Gumbel-max noise: y[i] = x[i] + (-log(u_i)), u_i ~ U(0, 1), matching the CPU and CUDA
// add_gumbel_noise semantics. The RNG is counter-based (splitmix64 of seed + index) with
// a per-launch seed drawn from the host CT2 generator: a different stream than the CPU
// std::mt19937 (bit-parity with the CPU draw order is not meaningful), but deterministic
// under set_random_seed. u is built from 24 random bits offset by 0.5, so u is in (0, 1)
// and -log(u) is finite (same finite-tail property as curand_uniform on CUDA).
inline float ct2_gumbel_noise(ulong seed, uint gid) {
  ulong z = seed + (ulong)gid * 0x9E3779B97F4A7C15UL;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9UL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBUL;
  z = z ^ (z >> 31);
  const float u = ((float)(uint)(z >> 40) + 0.5f) * 0x1p-24f;
  return -log(u);
}

kernel void ct2_gumbel_noise_float(device const float* x [[buffer(0)]],
                                   device float* y        [[buffer(1)]],
                                   constant ulong& seed    [[buffer(2)]],
                                   uint gid [[thread_position_in_grid]]) {
  y[gid] = x[gid] + ct2_gumbel_noise(seed, gid);
}

kernel void ct2_gumbel_noise_half(device const half* x [[buffer(0)]],
                                  device half* y        [[buffer(1)]],
                                  constant ulong& seed   [[buffer(2)]],
                                  uint gid [[thread_position_in_grid]]) {
  y[gid] = (half)((float)x[gid] + ct2_gumbel_noise(seed, gid));
}

// ---- Attention score masks (in place, one threadgroup per score row) ----
// GPU ports of primitives<CPU>::mask_attention_window and ::mask_merged_attention.
// The CPU versions are reached on Metal through the CPU dispatch binding, which has no
// fp16 case (Gemma 2's sliding window threw "AttentionWindow only supports float types")
// and costs a full GPU flush per call. Index math is signed (long) to mirror the CPU
// code exactly, including its clamps.

struct CT2AttentionWindowArgs {
  long rows, queries, keys, offset, window;
  uint has_lengths;
};

template <typename T>
inline void ct2_attention_window_impl(device T* scores, device const int* lengths,
                                      constant CT2AttentionWindowArgs& a,
                                      uint row, uint tid, uint nt) {
  if ((long)row >= a.rows)
    return;
  long position = a.offset + (long)row % a.queries + 1;
  if (a.has_lengths)
    position = min(position, (long)max(0, lengths[row]));
  const long first = min(a.keys, max(0L, position - a.window));
  device T* row_scores = scores + (ulong)row * (ulong)a.keys;
  for (long key = tid; key < first; key += nt)
    row_scores[key] = T(-INFINITY);
}

kernel void ct2_attention_window_float(device float* scores                  [[buffer(0)]],
                                       device const int* lengths              [[buffer(1)]],
                                       constant CT2AttentionWindowArgs& a     [[buffer(2)]],
                                       uint row [[threadgroup_position_in_grid]],
                                       uint tid [[thread_position_in_threadgroup]],
                                       uint nt  [[threads_per_threadgroup]]) {
  ct2_attention_window_impl<float>(scores, lengths, a, row, tid, nt);
}

kernel void ct2_attention_window_half(device half* scores                    [[buffer(0)]],
                                      device const int* lengths               [[buffer(1)]],
                                      constant CT2AttentionWindowArgs& a      [[buffer(2)]],
                                      uint row [[threadgroup_position_in_grid]],
                                      uint tid [[thread_position_in_threadgroup]],
                                      uint nt  [[threads_per_threadgroup]]) {
  ct2_attention_window_impl<half>(scores, lengths, a, row, tid, nt);
}

struct CT2MergedAttentionArgs {
  long rows, self_size, memory_size, query_size, offset, window, right_window;
  uint has_self_lengths, has_memory_lengths;
};

template <typename T>
inline void ct2_merged_attention_impl(device T* scores, device const int* self_lengths,
                                      device const int* memory_lengths,
                                      constant CT2MergedAttentionArgs& a,
                                      uint row, uint tid, uint nt) {
  if ((long)row >= a.rows)
    return;
  const long depth = a.self_size + a.memory_size;
  const long q = (long)row % a.query_size;
  const long length = a.has_self_lengths ? (long)self_lengths[row] : a.self_size;
  // Padded encoder queries are discarded later; keep a nonempty key range so their
  // all-masked softmax cannot introduce NaNs (same rule as the CPU primitive).
  const long first = (a.window && !(a.right_window && q >= length))
                         ? max(0L, a.offset + q + 1 - a.window) : 0L;
  const long self_end = a.right_window ? min(length, a.offset + q + a.right_window) : length;
  const long memory_end = a.has_memory_lengths ? (long)memory_lengths[row] : a.memory_size;

  const long r0_end = min(first, a.self_size);
  const long r1_begin = clamp(self_end, 0L, a.self_size);
  const long r2_begin = a.self_size + clamp(memory_end, 0L, a.memory_size);
  device T* row_scores = scores + (ulong)row * (ulong)depth;
  for (long key = tid; key < depth; key += nt) {
    const bool masked = key < r0_end || (key >= r1_begin && key < a.self_size) || key >= r2_begin;
    if (masked)
      row_scores[key] = T(-INFINITY);
  }
}

kernel void ct2_merged_attention_float(device float* scores                  [[buffer(0)]],
                                       device const int* self_lengths         [[buffer(1)]],
                                       device const int* memory_lengths       [[buffer(2)]],
                                       constant CT2MergedAttentionArgs& a     [[buffer(3)]],
                                       uint row [[threadgroup_position_in_grid]],
                                       uint tid [[thread_position_in_threadgroup]],
                                       uint nt  [[threads_per_threadgroup]]) {
  ct2_merged_attention_impl<float>(scores, self_lengths, memory_lengths, a, row, tid, nt);
}

kernel void ct2_merged_attention_half(device half* scores                    [[buffer(0)]],
                                      device const int* self_lengths          [[buffer(1)]],
                                      device const int* memory_lengths        [[buffer(2)]],
                                      constant CT2MergedAttentionArgs& a      [[buffer(3)]],
                                      uint row [[threadgroup_position_in_grid]],
                                      uint tid [[thread_position_in_threadgroup]],
                                      uint nt  [[threads_per_threadgroup]]) {
  ct2_merged_attention_impl<half>(scores, self_lengths, memory_lengths, a, row, tid, nt);
}

// ---- Many-query fused attention (FlashAttention-2 forward) ----  the encoder regime the
// decode SDPA above does not cover: many queries per (batch, head), e.g. Whisper's 1500 x
// 1500 encoder self-attention, where the unfused MatMul -> SoftMax -> MatMul materializes
// and re-reads a [heads, S, S] score tensor (20 x 1500 x 1500 per layer for large-v3).
// q, k, v, out are [batch*heads, seq, CT2_FA_D] contiguous, no mask. A threadgroup of
// CT2_FA_NSG SIMD-groups owns CT2_FA_BR query rows of one (batch, head), 8 rows per
// SIMD-group; keys stream in tiles of CT2_FA_BC through threadgroup memory. Per tile:
// S = Q K^T, online softmax, O = diag(alpha) O + P V. All matrix math is
// simdgroup_float8x8 (MSL has no mixed-precision simdgroup matmul), so half inputs are
// widened to float while staging and accumulation is fp32 throughout. The running output
// is rescaled by multiplying with a diagonal matrix, which avoids depending on the
// unspecified lane-to-element layout of simdgroup_matrix, and the rescale is skipped
// when no row's max moved. Developed in a standalone harness against MPSGraph's fused
// SDPA (~/Documents/dev/ct2-ane-rig/attn_bench, 2026-12-16): 76 ms (first version)
// -> 41 (half4 staging, 64-row tiles) -> 38 ms per 32 large-v3 layers, vs MPSGraph 30.
// Rejected: 16 rows per SIMD-group (register spill, 474 ms); pre-transposed K (no gain).
constant constexpr uint CT2_FA_D = 64;
constant constexpr uint CT2_FA_BR = 64;
constant constexpr uint CT2_FA_BC = 32;
constant constexpr uint CT2_FA_NSG = 8;   // CT2_FA_BR / 8 rows per SIMD-group
constant constexpr uint CT2_FA_NT = CT2_FA_NSG * 32;

// Strides are in elements. Batch-head index bh splits into b = bh / heads, h = bh % heads,
// and row r of (b, h) starts at base + b * b_stride + h * h_stride + r * row_stride; the
// D head elements of a row are contiguous. A contiguous [batch*heads, seq, D] tensor is
// heads = 1, b_stride = seq * D, h_stride = 0, row_stride = D. Q/K/V read straight out of
// a fused [batch, seq, 3 * heads * D] projection use row_stride = 3 * heads * D and
// h_stride = D (K and V at base offsets heads * D and 2 * heads * D).
struct CT2FlashAttnArgs {
  uint seq_q;
  uint seq_k;
  float scale;
  uint heads;
  ulong q_b, q_h, q_row;
  ulong kv_b, kv_h, kv_row;
  ulong o_b, o_h, o_row;
};

template <typename T>
inline void ct2_flash_attn_impl(device const T* q, device const T* k, device const T* v,
                        device T* o, constant CT2FlashAttnArgs& a,
                        uint2 tg, uint tid, uint sg, uint lane,
                        threadgroup float* Ks, threadgroup float* Vs,
                        threadgroup float* Ss, threadgroup float* Dg) {
  const uint bh = tg.y;
  const uint q0 = tg.x * CT2_FA_BR;
  const ulong b_idx = bh / a.heads, h_idx = bh % a.heads;
  device const T* qb = q + b_idx * a.q_b + h_idx * a.q_h;
  device const T* kb = k + b_idx * a.kv_b + h_idx * a.kv_h;
  device const T* vb = v + b_idx * a.kv_b + h_idx * a.kv_h;
  device T* ob = o + b_idx * a.o_b + h_idx * a.o_h;

  // Stage the scaled Q tile (rows past seq_q are zero) and keep it in registers.
  for (uint i = tid * 4; i < CT2_FA_BR * CT2_FA_D; i += CT2_FA_NT * 4) {
    const uint r = q0 + i / CT2_FA_D;
    float4 x = 0.0f;
    if (r < a.seq_q)
      x = float4(*reinterpret_cast<device const vec<T, 4>*>(qb + (ulong)r * a.q_row + i % CT2_FA_D)) * a.scale;
    *reinterpret_cast<threadgroup float4*>(Ks + i) = x;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  simdgroup_float8x8 qm[CT2_FA_D / 8];
  for (uint d = 0; d < CT2_FA_D / 8; ++d)
    simdgroup_load(qm[d], Ks + (sg * 8) * CT2_FA_D + d * 8, CT2_FA_D);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  simdgroup_float8x8 om[CT2_FA_D / 8];
  for (uint d = 0; d < CT2_FA_D / 8; ++d)
    om[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  threadgroup float* S = Ss + sg * 8 * CT2_FA_BC;  // this SIMD-group's 8 x CT2_FA_BC scores
  threadgroup float* Dm = Dg + sg * 64;     // this SIMD-group's 8 x 8 diagonal
  const uint row = lane / 4;                // softmax: 4 lanes per row,
  const uint part = lane % 4;               // 8 columns each
  float m_row = -INFINITY;
  float l_row = 0.0f;

  for (uint k0 = 0; k0 < a.seq_k; k0 += CT2_FA_BC) {
    for (uint i = tid * 4; i < CT2_FA_BC * CT2_FA_D; i += CT2_FA_NT * 4) {
      const uint r = k0 + i / CT2_FA_D;
      float4 kx = 0.0f, vx = 0.0f;
      if (r < a.seq_k) {
        const ulong at = (ulong)r * a.kv_row + i % CT2_FA_D;
        kx = float4(*reinterpret_cast<device const vec<T, 4>*>(kb + at));
        vx = float4(*reinterpret_cast<device const vec<T, 4>*>(vb + at));
      }
      *reinterpret_cast<threadgroup float4*>(Ks + i) = kx;
      *reinterpret_cast<threadgroup float4*>(Vs + i) = vx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // S = Q K^T
    for (uint j = 0; j < CT2_FA_BC / 8; ++j) {
      simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      for (uint d = 0; d < CT2_FA_D / 8; ++d) {
        simdgroup_float8x8 kt;
        simdgroup_load(kt, Ks + (j * 8) * CT2_FA_D + d * 8, CT2_FA_D, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(acc, qm[d], kt, acc);
      }
      simdgroup_store(acc, S + j * 8, CT2_FA_BC);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    // Online softmax over this tile; keys past seq_k are masked.
    float vals[8];
    float tile_max = -INFINITY;
    for (uint c = 0; c < 8; ++c) {
      const uint col = part * 8 + c;
      const float s = (k0 + col < a.seq_k) ? S[row * CT2_FA_BC + col] : -INFINITY;
      vals[c] = s;
      tile_max = max(tile_max, s);
    }
    tile_max = max(tile_max, simd_shuffle_xor(tile_max, 1));
    tile_max = max(tile_max, simd_shuffle_xor(tile_max, 2));
    const float m_new = max(m_row, tile_max);
    const float alpha = exp(m_row - m_new);
    float psum = 0.0f;
    for (uint c = 0; c < 8; ++c) {
      const float p = exp(vals[c] - m_new);
      S[row * CT2_FA_BC + part * 8 + c] = p;
      psum += p;
    }
    psum += simd_shuffle_xor(psum, 1);
    psum += simd_shuffle_xor(psum, 2);
    l_row = l_row * alpha + psum;
    m_row = m_new;

    // O = diag(alpha) O, skipped when no row's max moved (alpha == 1 for all 8 rows,
    // the common case once the running max settles). simd_all is uniform across the
    // SIMD-group, so the skip is too.
    if (!simd_all(alpha == 1.0f)) {
      for (uint i = lane; i < 64; i += 32)
        Dm[i] = 0.0f;
      simdgroup_barrier(mem_flags::mem_threadgroup);
      if (part == 0)
        Dm[row * 8 + row] = alpha;
      simdgroup_barrier(mem_flags::mem_threadgroup);
      simdgroup_float8x8 dg;
      simdgroup_load(dg, Dm, 8);
      for (uint d = 0; d < CT2_FA_D / 8; ++d)
        simdgroup_multiply(om[d], dg, om[d]);
    }

    // O += P V
    for (uint j = 0; j < CT2_FA_BC / 8; ++j) {
      simdgroup_float8x8 pm;
      simdgroup_load(pm, S + j * 8, CT2_FA_BC);
      for (uint d = 0; d < CT2_FA_D / 8; ++d) {
        simdgroup_float8x8 vm;
        simdgroup_load(vm, Vs + (j * 8) * CT2_FA_D + d * 8, CT2_FA_D);
        simdgroup_multiply_accumulate(om[d], pm, vm, om[d]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);  // Ks/Vs are rewritten next tile
  }

  // O = diag(1 / l) O, then write through threadgroup memory (converting to T).
  for (uint i = lane; i < 64; i += 32)
    Dm[i] = 0.0f;
  simdgroup_barrier(mem_flags::mem_threadgroup);
  if (part == 0)
    Dm[row * 8 + row] = l_row > 0.0f ? 1.0f / l_row : 0.0f;
  simdgroup_barrier(mem_flags::mem_threadgroup);
  simdgroup_float8x8 dg;
  simdgroup_load(dg, Dm, 8);
  threadgroup float* Os = Ks + (sg * 8) * CT2_FA_D;
  for (uint d = 0; d < CT2_FA_D / 8; ++d) {
    simdgroup_multiply(om[d], dg, om[d]);
    simdgroup_store(om[d], Os + d * 8, CT2_FA_D);
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = lane; i < 8 * CT2_FA_D; i += 32) {
    const uint r = q0 + sg * 8 + i / CT2_FA_D;
    if (r < a.seq_q)
      ob[(ulong)r * a.o_row + i % CT2_FA_D] = T(Os[i]);
  }
}

#define CT2_FA_KERNEL(NAME, T)                                                              \
kernel void NAME(device const T* q [[buffer(0)]], device const T* k [[buffer(1)]],      \
                 device const T* v [[buffer(2)]], device T* o [[buffer(3)]],            \
                 constant CT2FlashAttnArgs& a [[buffer(4)]],                                       \
                 uint2 tg [[threadgroup_position_in_grid]],                              \
                 uint tid [[thread_index_in_threadgroup]],                               \
                 uint sg [[simdgroup_index_in_threadgroup]],                             \
                 uint lane [[thread_index_in_simdgroup]]) {                              \
  threadgroup float KV[2 * CT2_FA_BC * CT2_FA_D];  /* K | V tiles; also Q and output staging */       \
  threadgroup float Ss[CT2_FA_NSG * 8 * CT2_FA_BC];                                                    \
  threadgroup float Dg[CT2_FA_NSG * 64];                                                        \
  ct2_flash_attn_impl<T>(q, k, v, o, a, tg, tid, sg, lane, KV, KV + CT2_FA_BC * CT2_FA_D, Ss, Dg);            \
}
CT2_FA_KERNEL(ct2_flash_attn_float, float)
CT2_FA_KERNEL(ct2_flash_attn_half, half)

// ---- Conv1D im2col (transposed) ----  GPU port of Conv1D::im2col_transposed for
// groups == 1: col[b][t][ci * K + k] = in[b][ci][t * stride + k * dilation - padding],
// zero outside [0, input_length). One thread per output element; the GEMM that follows
// computes out[b] = W[C_out, C_in * K] x col[b]^T.
struct CT2Im2colArgs {
  uint in_channels, input_length, output_length, kernel_size;
  int stride, padding, dilation;
  ulong total;
};

template <typename T>
inline void ct2_im2col_impl(device const T* in, device T* col, constant CT2Im2colArgs& a,
                            ulong gid) {
  if (gid >= a.total)
    return;
  const uint k = gid % a.kernel_size;
  ulong rest = gid / a.kernel_size;
  const uint ci = rest % a.in_channels;
  rest /= a.in_channels;
  const uint t = rest % a.output_length;
  const ulong b = rest / a.output_length;
  const int pos = int(t) * a.stride + int(k) * a.dilation - a.padding;
  col[gid] = (pos >= 0 && pos < int(a.input_length))
    ? in[(b * a.in_channels + ci) * a.input_length + uint(pos)] : T(0);
}

kernel void ct2_im2col_float(device const float* in        [[buffer(0)]],
                             device float* col             [[buffer(1)]],
                             constant CT2Im2colArgs& a     [[buffer(2)]],
                             uint gid [[thread_position_in_grid]]) {
  ct2_im2col_impl<float>(in, col, a, gid);
}

kernel void ct2_im2col_half(device const half* in          [[buffer(0)]],
                            device half* col               [[buffer(1)]],
                            constant CT2Im2colArgs& a      [[buffer(2)]],
                            uint gid [[thread_position_in_grid]]) {
  ct2_im2col_impl<half>(in, col, a, gid);
}
)MSL";
    }

  }
}
