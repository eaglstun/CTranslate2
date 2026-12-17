#include "test_utils.h"
#include "ctranslate2/layers/attention.h"
#include "layers/attention_utils.h"

#include <algorithm>
#include <cmath>

class WindowAttentionTest : public ::testing::TestWithParam<Device> {};

TEST_P(WindowAttentionTest, SoftcapPrecedesWindowAndCausalMask) {
  const Device device = GetParam();
  const std::vector<float> q{3, 7, 11}, k{10, -3, 2, -9, 5}, v{1, 3, 5, 7, 9};
  StorageView queries({1, 1, 3, 1}, q, device), keys({1, 1, 5, 1}, k, device),
    values({1, 1, 5, 1}, v, device), lengths({3}, std::vector<int32_t>{3, 4, 5}, device);
  std::vector<float> expected(3), weights(15, 0);
  for (size_t row = 0; row < q.size(); ++row) {
    double sum = 0;
    for (size_t key = row + 1; key < row + 3; ++key) {
      const double p = std::exp(0.5 * std::tanh(double(q[row]) * k[key] / 0.5));
      weights[row * 5 + key] = p;
      sum += p;
    }
    for (size_t key = row + 1; key < row + 3; ++key) {
      weights[row * 5 + key] /= sum;
      expected[row] += weights[row * 5 + key] * v[key];
    }
  }
  for (bool return_attention : {false, true}) {
    StorageView output(DataType::FLOAT32, device), attention(DataType::FLOAT32, device);
    layers::dot_product_attention(queries, keys, values, &lengths,
      nullptr, nullptr, nullptr, nullptr, 0, 0, 0, output,
      return_attention ? &attention : nullptr, true, 1.f, true, true, 1,
      nullptr, nullptr, false, 2, 2, 0.5f);
    expect_storage_eq(output, StorageView({1, 1, 3, 1}, expected), 1e-5f);
    if (return_attention)
      expect_storage_eq(attention, StorageView({1, 1, 3, 5}, weights), 1e-5f);
  }
}

// The same case at fp16 on GPU devices. On Metal this threw "AttentionWindow only
// supports float types" before the masks had GPU kernels (Gemma 2 sliding window).
TEST_P(WindowAttentionTest, SoftcapWindowFloat16) {
  const Device device = GetParam();
  if (device == Device::CPU)
    GTEST_SKIP() << "CPU has no fp16 attention";
  const std::vector<float> q{3, 7, 11}, k{10, -3, 2, -9, 5}, v{1, 3, 5, 7, 9};
  StorageView queries = StorageView({1, 1, 3, 1}, q).to(device).to_float16();
  StorageView keys = StorageView({1, 1, 5, 1}, k).to(device).to_float16();
  StorageView values = StorageView({1, 1, 5, 1}, v).to(device).to_float16();
  StorageView lengths({3}, std::vector<int32_t>{3, 4, 5}, device);
  std::vector<float> expected(3);
  for (size_t row = 0; row < q.size(); ++row) {
    double sum = 0, acc = 0;
    for (size_t key = row + 1; key < row + 3; ++key) {
      const double p = std::exp(0.5 * std::tanh(double(q[row]) * k[key] / 0.5));
      sum += p;
      acc += p * v[key];
    }
    expected[row] = acc / sum;
  }
  StorageView output(DataType::FLOAT16, device);
  layers::dot_product_attention(queries, keys, values, &lengths,
    nullptr, nullptr, nullptr, nullptr, 0, 0, 0, output,
    nullptr, true, 1.f, true, true, 1,
    nullptr, nullptr, false, 2, 2, 0.5f);
  expect_storage_eq(output.to_float32().to(Device::CPU),
                    StorageView({1, 1, 3, 1}, expected), 2e-2f);
}

INSTANTIATE_TEST_SUITE_P(CPU, WindowAttentionTest, ::testing::Values(Device::CPU));
#ifdef CT2_WITH_CUDA
INSTANTIATE_TEST_SUITE_P(CUDA, WindowAttentionTest, ::testing::Values(Device::CUDA));
#endif
#ifdef CT2_WITH_MPS
INSTANTIATE_TEST_SUITE_P(MPS, WindowAttentionTest, ::testing::Values(Device::MPS));
#endif
#ifdef CT2_WITH_METAL
// Fork: the fused Metal SDPA returns early and implements no softcap/window, so this
// proves dot_product_attention routes those cases to the generic path on Metal.
INSTANTIATE_TEST_SUITE_P(METAL, WindowAttentionTest, ::testing::Values(Device::METAL));
#endif

#ifdef CT2_WITH_CUDA
#  include "cuda/utils.h"

TEST(AttentionTest, Float16ScoreAccumulation) {
  const ctranslate2::cuda::UseTrueFp16GemmInScope use_true_fp16_gemm(true);
  // The unscaled dot product (160000) overflows FP16; the scaled score (20000) fits.
  for (const dim_t heads : {1, 2}) {
    StorageView queries = StorageView({1, heads, 1, 64}, 50.f).to(Device::CUDA).to_float16();
    StorageView values = StorageView({1, heads, 2, 64}, 2.f).to(Device::CUDA).to_float16();
    StorageView relative_keys = StorageView({3, 64}, 50.f).to(Device::CUDA).to_float16();
    for (const bool use_relative_keys : {false, true}) {
      StorageView keys = StorageView({1, heads, 2, 64}, use_relative_keys ? 0.f : 50.f)
        .to(Device::CUDA).to_float16();
      StorageView output(DataType::FLOAT16, Device::CUDA);
      StorageView attention(DataType::FLOAT16, Device::CUDA);
      layers::dot_product_attention(queries, keys, values, nullptr,
                                    use_relative_keys ? &relative_keys : nullptr,
                                    nullptr, nullptr, nullptr,
                                    0, 0, 1, output, &attention, true, 0.125f);
      EXPECT_TRUE(ctranslate2::cuda::use_true_fp16_gemm());
      expect_storage_eq(output.to_float32(), StorageView({1, heads, 1, 64}, 2.f));
      expect_storage_eq(attention.to_float32(), StorageView({1, heads, 1, 2}, 0.5f));
    }
  }
}

TEST(AttentionTest, LowPrecisionAlignmentWithCachedAlibi) {
  for (const DataType dtype : {DataType::FLOAT16, DataType::BFLOAT16}) {
    SCOPED_TRACE(dtype_name(dtype));
    StorageView queries = StorageView({1, 1, 1, 64}, 1.f).to(Device::CUDA).to(dtype);
    StorageView keys = StorageView({1, 1, 2, 64}, 1.f).to(Device::CUDA).to(dtype);
    StorageView values = StorageView({1, 1, 2, 64}, 2.f).to(Device::CUDA).to(dtype);
    layers::Alibi alibi;
    for (const bool return_attention : {false, true, false, true}) {
      StorageView output(dtype, Device::CUDA);
      StorageView attention(dtype, Device::CUDA);
      layers::dot_product_attention(queries, keys, values, nullptr,
                                    nullptr, nullptr, nullptr, nullptr,
                                    0, 0, 0, output,
                                    return_attention ? &attention : nullptr,
                                    true, 0.125f, true, true, 1, &alibi);
      expect_storage_eq(output.to_float32(), StorageView({1, 1, 1, 64}, 2.f), 0.02f);
    }
  }
}

#endif

TEST(AttentionTest, AlignmentScorePrecision) {
  std::vector<FloatType> types{{Device::CPU, DataType::FLOAT32, 0.001f}};
#ifdef CT2_WITH_CUDA
  types.push_back({Device::CUDA, DataType::FLOAT16, 0.001f});
  types.push_back({Device::CUDA, DataType::BFLOAT16, 0.002f});
#endif
  for (const auto& type : types) {
    const Device device = type.device;
    const DataType dtype = type.dtype;
    SCOPED_TRACE(dtype_name(dtype));
    for (const dim_t heads : {1, 2}) {
      for (const dim_t beam : {1, 2}) {
        // Scores 32768 and 32764 round to the same FP16/BF16 number before softmax.
        StorageView queries({1, heads, beam, 64}, 64.f);
        std::vector<float> keys_data(heads * 3 * 64, 64.f);
        std::vector<float> values_data(heads * 3 * 64, 0.f);
        for (dim_t h = 0; h < heads; ++h) {
          keys_data[h * 3 * 64 + 64] = 63.5f;
          std::fill_n(values_data.begin() + h * 3 * 64, 64, 1.f);
        }
        StorageView keys({1, heads, 3, 64}, keys_data);
        StorageView values({1, heads, 3, 64}, values_data);
        StorageView lengths({heads * beam}, std::vector<int32_t>(heads * beam, 2));
        queries = queries.to(device).to(dtype);
        keys = keys.to(device).to(dtype);
        values = values.to(device).to(dtype);
        lengths = lengths.to(device);
        for (const bool normalized : {false, true}) {
          StorageView output(dtype, device), attention(dtype, device);
          layers::dot_product_attention(queries, keys, values, &lengths,
                                        nullptr, nullptr, nullptr, nullptr,
                                        0, 0, 0, output, &attention, normalized,
                                        0.125f, true, true, beam);
          const float winner = 1.f / (1.f + std::exp(-4.f));
          expect_storage_eq(output.to_float32(),
                            StorageView({1, heads, beam, 64}, winner), type.error);
          std::vector<float> expected;
          for (dim_t row = 0; row < heads * beam; ++row) {
            const std::vector<float> scores = normalized
              ? std::vector<float>{winner, 1.f - winner, 0.f}
              : std::vector<float>{32768.f, 32764.f, 32768.f};
            expected.insert(expected.end(), scores.begin(), scores.end());
          }
          expect_storage_eq(attention.to_float32(),
                            StorageView({beam, heads, 1, 3}, expected).to(dtype).to_float32(), type.error);
          EXPECT_EQ(output.dtype(), dtype);
          EXPECT_EQ(attention.dtype(), dtype);
        }
      }
    }
  }
}

class MockModel : public models::Model {
public:
  MockModel(dim_t num_heads, dim_t num_heads_kv) {
    const dim_t d_model = 64;
    const dim_t d_head = d_model / num_heads;
    
    std::vector<float> linear_0_data(num_heads * d_head * d_model, 0.01f);
    std::vector<float> linear_1_data(2 * num_heads_kv * d_head * d_model, 0.01f);
    
    register_variable("attn/linear_0/weight",
                      StorageView({num_heads * d_head, d_model}, linear_0_data));
    register_variable("attn/linear_1/weight",
                      StorageView({2 * num_heads_kv * d_head, d_model}, linear_1_data));
    register_variable("attn/linear_2/weight",
                      StorageView({d_model, num_heads * d_head}, DataType::FLOAT32));
    register_variable("attn/q_norm/gamma",
                      StorageView({d_model}, std::vector<float>(d_model, 1.0f)));
    register_variable("attn/k_norm/gamma",
                      StorageView({d_head}, std::vector<float>(d_head, 1.0f)));
    
    register_variable("attn/num_heads_kv",
                      StorageView(static_cast<int32_t>(num_heads_kv)));

    set_compute_type(ComputeType::FLOAT32, Device::CPU, 0, false);
  }
protected:
  std::unique_ptr<Model> clone() const override { return nullptr; }
};

class TestableAttention : public layers::MultiHeadAttention {
public:
  using MultiHeadAttention::MultiHeadAttention;
  using MultiHeadAttention::process_cross_attention;
};

class CrossAttentionTest : public ::testing::Test {
protected:
  static constexpr dim_t NUM_HEADS = 4;
  static constexpr dim_t D_MODEL = 64;
  static constexpr dim_t D_HEAD = D_MODEL / NUM_HEADS;
  static constexpr dim_t BATCH = 2;
  static constexpr dim_t Q_LEN = 6;
  static constexpr dim_t V_LEN = 8;

  float get_4d(const StorageView& view, dim_t b, dim_t h, dim_t t, dim_t d) {
    const auto& shape = view.shape();
    return view.data<float>()[b * shape[1] * shape[2] * shape[3] +
                              h * shape[2] * shape[3] + t * shape[3] + d];
  }

};

// MQA: All heads share same K/V
TEST_F(CrossAttentionTest, MultiQueryAttention) {
  MockModel model(NUM_HEADS, /*num_heads_kv=*/1);
  TestableAttention attention(model, "attn", NUM_HEADS, false, false, true);
  // Use non-uniform values to verify normalization is applied
  std::vector<float> value_data(BATCH * V_LEN * D_MODEL);
  for (size_t i = 0; i < value_data.size(); ++i)
    value_data[i] = static_cast<float>(i % 10 + 1);
  std::vector<float> fused_data(BATCH * Q_LEN * NUM_HEADS * D_HEAD);
  for (size_t i = 0; i < fused_data.size(); ++i)
    fused_data[i] = static_cast<float>(i % 10 + 1);
  StorageView queries({BATCH, Q_LEN, D_MODEL}, DataType::FLOAT32);
  StorageView values({BATCH, V_LEN, D_MODEL}, value_data);
  StorageView fused_proj({BATCH, Q_LEN, NUM_HEADS * D_HEAD}, fused_data);
  StorageView q_proj(DataType::FLOAT32), k_proj(DataType::FLOAT32), v_proj(DataType::FLOAT32);
  StorageView cached_keys(DataType::FLOAT32), cached_values(DataType::FLOAT32);
  dim_t beam = 1;
  attention.process_cross_attention(queries, values, fused_proj, q_proj, k_proj, v_proj,
                                    &cached_keys, &cached_values, nullptr, nullptr, beam);
  // MQA: K/V are replicated to 4D format [batch, num_heads, time, d_head]
  ASSERT_EQ(cached_keys.shape(), (Shape{BATCH, NUM_HEADS, V_LEN, D_HEAD}));
  ASSERT_EQ(cached_values.shape(), (Shape{BATCH, NUM_HEADS, V_LEN, D_HEAD}));
  // Verify K/V values are consistent across batch and time dimensions
  // (In MQA, there's only one set of K/V, so we just verify the tensor is valid)
  float k0 = get_4d(cached_keys, 0, 0, 0, 0);
  float v0 = get_4d(cached_values, 0, 0, 0, 0);
  EXPECT_NE(k0, 0.0f) << "K values should be non-zero after projection";
  EXPECT_NE(v0, 0.0f) << "V values should be non-zero after projection";
  // Verify q_norm and k_norm are applied (RMSNorm normalizes to ~1.0 magnitude)
  float q_val = q_proj.data<float>()[0];
  float k_val = cached_keys.data<float>()[0];
  EXPECT_GT(std::abs(q_val), 0.1f) << "q_norm should produce non-zero output";
  EXPECT_LT(std::abs(q_val), 2.0f) << "q_norm should normalize values";
  EXPECT_GT(std::abs(k_val), 0.1f) << "k_norm should produce non-zero output";
  EXPECT_LT(std::abs(k_val), 2.0f) << "k_norm should normalize values";
}

// GQA: Heads within same group share K/V
TEST_F(CrossAttentionTest, GroupedQueryAttention) {
  constexpr dim_t NUM_KV_HEADS = 2;
  constexpr dim_t HEADS_PER_GROUP = NUM_HEADS / NUM_KV_HEADS;

  MockModel model(NUM_HEADS, NUM_KV_HEADS);
  TestableAttention attention(model, "attn", NUM_HEADS, false, false, true);

  StorageView queries({BATCH, Q_LEN, D_MODEL}, DataType::FLOAT32);
  StorageView values({BATCH, V_LEN, D_MODEL}, std::vector<float>(BATCH * V_LEN * D_MODEL, 1.0f));
  StorageView fused_proj({BATCH, Q_LEN, NUM_HEADS * D_HEAD}, DataType::FLOAT32);
  StorageView q_proj(DataType::FLOAT32), k_proj(DataType::FLOAT32), v_proj(DataType::FLOAT32);
  StorageView cached_keys(DataType::FLOAT32), cached_values(DataType::FLOAT32);
  dim_t beam = 1;

  attention.process_cross_attention(queries, values, fused_proj, q_proj, k_proj, v_proj,
                                    &cached_keys, &cached_values, nullptr, nullptr, beam);

  // GQA: After head replication, shape is [batch, num_heads, time, d_head]
  ASSERT_EQ(cached_keys.shape(), (Shape{BATCH, NUM_HEADS, V_LEN, D_HEAD}));

  // Heads in same group share K/V
  for (dim_t group = 0; group < NUM_KV_HEADS; ++group) {
    dim_t first = group * HEADS_PER_GROUP;
    float k_group = get_4d(cached_keys, 0, first, 0, 0);
    float v_group = get_4d(cached_values, 0, first, 0, 0);
    for (dim_t h = first + 1; h < first + HEADS_PER_GROUP; ++h) {
      EXPECT_EQ(get_4d(cached_keys, 0, h, 0, 0), k_group);
      EXPECT_EQ(get_4d(cached_values, 0, h, 0, 0), v_group);
    }
  }
}

// Merged self+cross attention (T5Gemma2 style): self-attention layer also
// projects encoder memory through a separate `memory_kv` linear and concatenates
// the result onto the self-attention K/V before softmax.
class MergedAttentionTest : public ::testing::TestWithParam<Device> {
};

TEST_P(MergedAttentionTest, PaddedBatchWithBeams) {
  const Device device = GetParam();
  constexpr dim_t NUM_HEADS = 4, NUM_KV = 1, D_HEAD = 16;
  constexpr dim_t D_MODEL = NUM_HEADS * D_HEAD;
  constexpr dim_t QKV_ROWS = (NUM_HEADS + 2 * NUM_KV) * D_HEAD;
  constexpr dim_t KV_ROWS = 2 * NUM_KV * D_HEAD;

  class MergedMockModel : public models::Model {
  public:
    MergedMockModel(Device device) {
      register_variable("attn/linear_0/weight",
                        StorageView({QKV_ROWS, D_MODEL}, std::vector<float>(QKV_ROWS * D_MODEL, 0.01f)));
      register_variable("attn/linear_1/weight",
                        StorageView({D_MODEL, NUM_HEADS * D_HEAD},
                                    std::vector<float>(D_MODEL * NUM_HEADS * D_HEAD, 0.01f)));
      register_variable("attn/memory_kv/weight",
                        StorageView({KV_ROWS, D_MODEL}, std::vector<float>(KV_ROWS * D_MODEL, 0.01f)));
      register_variable("attn/q_norm/gamma", StorageView({D_HEAD}, std::vector<float>(D_HEAD, 1.0f)));
      register_variable("attn/k_norm/gamma", StorageView({D_HEAD}, std::vector<float>(D_HEAD, 1.0f)));
      register_variable("attn/num_heads_kv", StorageView(static_cast<int32_t>(NUM_KV)));
      set_compute_type(ComputeType::FLOAT32, device, 0, false);
      set_device(device);
    }
  protected:
    std::unique_ptr<Model> clone() const override { return nullptr; }
  };

  MergedMockModel model(device);
  layers::MultiHeadAttention attention(model, "attn", NUM_HEADS, /*self_attention=*/true);
  ASSERT_TRUE(attention.has_merged_encoder_attention());

  constexpr dim_t B = 2, BEAM = 2, Q_LEN = 1, MEM_LEN = 5;
  StorageView queries({B * BEAM, Q_LEN, D_MODEL}, 1.f, device);
  std::vector<float> memory_data(B * MEM_LEN * D_MODEL, 1.f);
  std::fill(memory_data.begin() + MEM_LEN * D_MODEL, memory_data.end(), 2.f);
  StorageView memory({B, MEM_LEN, D_MODEL}, memory_data, device);
  const StorageView lengths({B}, std::vector<int32_t>{3, 5}, device);
  const Padder padder(lengths, MEM_LEN);
  StorageView packed_memory(memory);
  padder.remove_padding(packed_memory);
  ASSERT_EQ(packed_memory.dim(0), 8);

  StorageView output(device), reference(device);
  StorageView self_k(device), self_v(device), mem_k(device), mem_v(device);
  StorageView ref_self_k(device), ref_self_v(device), ref_mem_k(device), ref_mem_v(device);
  for (dim_t step = 0; step < 2; ++step) {
    // Padded values duplicate the last live token, matching Padder::add_padding.
    attention.forward_merged(queries, step == 0 ? &memory : nullptr,
                             nullptr, nullptr, reference,
                             &ref_self_k, &ref_self_v, &ref_mem_k, &ref_mem_v,
                             nullptr, nullptr, step);
    attention.forward_merged(queries, step == 0 ? &packed_memory : nullptr,
                             nullptr, nullptr, output,
                             &self_k, &self_v, &mem_k, &mem_v,
                             nullptr, &padder, step);

    expect_storage_eq(output, reference, 1e-5);
    EXPECT_EQ(output.shape(), (Shape{B * BEAM, Q_LEN, D_MODEL}));
    EXPECT_EQ(mem_k.shape(), (Shape{B, NUM_HEADS, MEM_LEN, D_HEAD}));
    EXPECT_EQ(self_k.shape(), (Shape{B * BEAM, NUM_HEADS, step + 1, D_HEAD}));
  }
}

TEST_P(MergedAttentionTest, PaddedCausalPrefixWithWindow) {
  const Device device = GetParam();
  constexpr dim_t HEADS = 2, WIDTH = 6, BATCH = 2, BEAM = 3, QUERIES = 3, MEMORY = 5;
  class UniformMergedModel : public models::Model {
  public:
    UniformMergedModel(Device device) {
      std::vector<float> qkv(3 * WIDTH * WIDTH, 0.f);
      std::vector<float> memory_kv(2 * WIDTH * WIDTH, 0.f);
      std::vector<float> out(WIDTH * WIDTH, 0.f);
      for (dim_t i = 0; i < WIDTH; ++i) {
        qkv[2 * WIDTH * WIDTH + i * WIDTH + i] = 1.f;
        memory_kv[WIDTH * WIDTH + i * WIDTH + i] = 1.f;
        out[i * WIDTH + i] = 1.f;
      }
      register_variable("attn/linear_0/weight", StorageView({3 * WIDTH, WIDTH}, qkv));
      register_variable("attn/linear_1/weight", StorageView({WIDTH, WIDTH}, out));
      register_variable("attn/memory_kv/weight", StorageView({2 * WIDTH, WIDTH}, memory_kv));
      register_variable("attn/sliding_window", StorageView(int32_t(2)));
      set_compute_type(ComputeType::FLOAT32, device, 0, false);
      set_device(device);
    }
  protected:
    std::unique_ptr<Model> clone() const override { return nullptr; }
  };
  UniformMergedModel model(device);
  layers::MultiHeadAttention attention(model, "attn", HEADS, /*self_attention=*/true);
  std::vector<float> query_data(BATCH * BEAM * QUERIES * WIDTH);
  std::vector<float> memory_data(BATCH * MEMORY * WIDTH);
  std::vector<float> expected_data;
  for (dim_t b = 0; b < BATCH; ++b) {
    for (dim_t m = 0; m < MEMORY; ++m)
      for (dim_t d = 0; d < WIDTH; ++d)
        memory_data[(b * MEMORY + m) * WIDTH + d] =
          (b == 0 ? (m < 2 ? float(2 * (m + 1)) : 1000.f) : float(10 * (m + 1)))
          + 10 * d;
    for (dim_t beam = 0; beam < BEAM; ++beam)
      for (dim_t q = 0; q < QUERIES; ++q) {
        float sum = b == 0 ? 6.f : 150.f;
        const dim_t memory_count = b == 0 ? 2 : MEMORY;
        dim_t count = memory_count;
        for (dim_t key = std::max<dim_t>(0, q - 1); key <= q; ++key) {
          sum += key + 1;
          ++count;
        }
        for (dim_t d = 0; d < WIDTH; ++d) {
          query_data[((b * BEAM + beam) * QUERIES + q) * WIDTH + d] = float(q + 1 + d);
          expected_data.push_back((sum + d * (10 * memory_count + count - memory_count)) / count);
        }
      }
  }
  StorageView queries({BATCH * BEAM, QUERIES, WIDTH}, query_data, device);
  StorageView memory({BATCH, MEMORY, WIDTH}, memory_data, device);
  StorageView query_lengths({BATCH * BEAM}, int32_t(QUERIES), device);
  StorageView memory_lengths({BATCH}, std::vector<int32_t>{2, 5}, device);
  auto self_mask = layers::MultiHeadAttention::prepare_length_mask(
    query_lengths, HEADS, QUERIES, /*mask_future=*/true);
  auto memory_mask = layers::MultiHeadAttention::prepare_length_mask(
    memory_lengths, HEADS, BEAM * QUERIES);
  StorageView output(device);
  attention.forward_merged(queries, &memory, &memory_mask, &self_mask, output,
                           nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0);
  expect_storage_eq(output, StorageView({BATCH * BEAM, QUERIES, WIDTH}, expected_data, device), 1e-5);
}

INSTANTIATE_TEST_SUITE_P(CPU, MergedAttentionTest, ::testing::Values(Device::CPU));
#ifdef CT2_WITH_CUDA
INSTANTIATE_TEST_SUITE_P(CUDA, MergedAttentionTest,
                        ::testing::Values(Device::CUDA));
#endif
#ifdef CT2_WITH_MPS
INSTANTIATE_TEST_SUITE_P(MPS, MergedAttentionTest, ::testing::Values(Device::MPS));
#endif
#ifdef CT2_WITH_METAL
INSTANTIATE_TEST_SUITE_P(METAL, MergedAttentionTest, ::testing::Values(Device::METAL));
#endif

#ifdef CT2_WITH_METAL
#  include "ctranslate2/primitives.h"
#  include "metal/primitives.h"

// Metal attention-mask kernels vs the CPU primitives they port, over a parameter sweep.
// Unmasked scores are left untouched, so the comparison is exact: same -inf positions,
// same finite values (fp16 compares against the fp16-rounded input).
namespace {
  std::vector<float> distinct_scores(dim_t size) {
    std::vector<float> values(size);
    for (dim_t i = 0; i < size; ++i)
      values[i] = float(i % 97) * 0.25f - 12.f;
    return values;
  }

  void expect_same_mask(const StorageView& metal_result, const std::vector<float>& expected) {
    const StorageView host = metal_result.to_float32().to(Device::CPU);
    const float* got = host.data<float>();
    ASSERT_EQ(dim_t(expected.size()), host.size());
    for (size_t i = 0; i < expected.size(); ++i) {
      if (std::isinf(expected[i]))
        ASSERT_TRUE(std::isinf(got[i]) && got[i] < 0) << "index " << i << " should be masked";
      else
        ASSERT_EQ(got[i], expected[i]) << "index " << i << " should be untouched";
    }
  }
}

// Fused Metal SDPA with Gemma 2's score modifiers (softcap, causal window) against an
// independent double-precision reference, single pass and forced split-K. The reference
// follows dot_product_attention: score = softcap(scale * q.k), row keys [first, len) with
// first = max(0, min(offset + q + 1, len) - window); a row with no key is all zeros.
TEST(MetalFusedSdpaTest, SoftcapAndWindowMatchReference) {
  constexpr dim_t B = 2, H = 2, D = 64;
  const float scale = 0.5f;  // large enough that a softcap of 5 really bends scores
  uint32_t state = 7;
  auto next = [&state]() {
    state = state * 1664525u + 1013904223u;
    return static_cast<float>(state >> 8) / static_cast<float>(1u << 23) - 1.f;
  };
  for (const dim_t R : {1, 3, 8})
  for (const dim_t N : {1, 9, 200})
  for (const float softcap : {0.f, 5.f})
  for (const dim_t window : {0, 1, 4, 64})
  for (const dim_t offset : {dim_t(0), N > R ? N - R : dim_t(0)})
  for (const bool with_lengths : {false, true})
  for (const dim_t splits : {1, 3, 7})
  for (const DataType dtype : {DataType::FLOAT32, DataType::FLOAT16}) {
    if (splits > N)
      continue;
    SCOPED_TRACE(::testing::Message() << "R=" << R << " N=" << N << " softcap=" << softcap
                 << " window=" << window << " offset=" << offset << " lengths="
                 << with_lengths << " splits=" << splits
                 << " fp16=" << (dtype == DataType::FLOAT16));
    std::vector<float> q(B * H * R * D), k(B * H * N * D), v(B * H * N * D);
    for (auto* vec : {&q, &k, &v})
      for (auto& x : *vec)
        x = next();
    const dim_t rows = B * H * R;
    std::vector<int32_t> lengths(rows);
    for (dim_t r = 0; r < rows; ++r)
      lengths[r] = int32_t((r * 7 + 3) % (N + 1));  // includes 0 (fully masked rows)

    // Round inputs to the tested type so the reference sees what the kernel sees.
    const StorageView qs = StorageView({B, H, R, D}, q).to(dtype);
    const StorageView ks = StorageView({B, H, N, D}, k).to(dtype);
    const StorageView vs = StorageView({B, H, N, D}, v).to(dtype);
    const std::vector<float> qr = qs.to_float32().to_vector<float>();
    const std::vector<float> kr = ks.to_float32().to_vector<float>();
    const std::vector<float> vr = vs.to_float32().to_vector<float>();

    std::vector<float> expected(rows * D, 0.f);
    for (dim_t row = 0; row < rows; ++row) {
      const dim_t bh = row / R, qi = row % R;
      const dim_t len = with_lengths ? std::max<int32_t>(0, lengths[row]) : N;
      dim_t first = 0;
      if (window > 0) {
        dim_t position = offset + qi + 1;
        if (with_lengths)
          position = std::min(position, len);
        first = std::min(len, std::max<dim_t>(0, position - window));
      }
      if (first >= len)
        continue;  // zeros
      std::vector<double> sc(len - first);
      double mx = -INFINITY;
      for (dim_t t = first; t < len; ++t) {
        double dot = 0;
        for (dim_t d = 0; d < D; ++d)
          dot += double(qr[row * D + d]) * kr[(bh * N + t) * D + d];
        double score = dot * scale;
        if (softcap > 0)
          score = softcap * std::tanh(score / softcap);
        sc[t - first] = score;
        mx = std::max(mx, score);
      }
      double sum = 0;
      for (auto& x : sc) { x = std::exp(x - mx); sum += x; }
      for (dim_t d = 0; d < D; ++d) {
        double o = 0;
        for (dim_t t = first; t < len; ++t)
          o += sc[t - first] * vr[(bh * N + t) * D + d];
        expected[row * D + d] = float(o / sum);
      }
    }

    const StorageView qm = qs.to(Device::METAL), km = ks.to(Device::METAL),
                      vm = vs.to(Device::METAL);
    const StorageView lm = StorageView({rows}, lengths).to(Device::METAL);
    const int32_t* lp = with_lengths ? lm.data<int32_t>() : nullptr;
    StorageView out({B, H, R, D}, dtype, Device::METAL);
    if (dtype == DataType::FLOAT32)
      metal::sdpa_split(qm.data<float>(), km.data<float>(), vm.data<float>(), lp,
                        out.data<float>(), rows, R, N, N * D, D, scale, splits,
                        softcap, window, offset);
    else
      metal::sdpa_split(qm.data<float16_t>(), km.data<float16_t>(), vm.data<float16_t>(), lp,
                        out.data<float16_t>(), rows, R, N, N * D, D, scale, splits,
                        softcap, window, offset);
    expect_storage_eq(out.to_float32().to(Device::CPU), StorageView({B, H, R, D}, expected),
                      dtype == DataType::FLOAT16 ? 1e-2f : 1e-4f);
  }
}

// The MSL 4.0 (MPP) library must build wherever the OS supports it: when it fails to
// compile, every MPP kernel silently falls back to its classic twin and all parity tests
// still pass, so only this test notices.
TEST(MetalMppTest, KernelLibraryBuildsOnMacOS26) {
  if (__builtin_available(macOS 26.0, *))
    EXPECT_TRUE(metal::mpp_kernels_available());
  else
    GTEST_SKIP() << "MPP needs macOS 26";
}

// Many-query fused attention vs a double-precision reference. Ragged sizes on both axes
// exercise the partial query tile and the masked key tail; the input spread makes rows'
// running max move between key tiles, so the conditional rescale really runs.
TEST(MetalFlashAttentionTest, MatchesReference) {
  const dim_t D = metal::flash_attention_depth();
  uint32_t state = 11;
  auto next = [&state]() {
    state = state * 1664525u + 1013904223u;
    return static_cast<float>(state >> 8) / static_cast<float>(1u << 23) - 1.f;
  };
  for (const dim_t BH : {1, 3})
  for (const dim_t SQ : {9, 64, 65, 130})
  for (const dim_t SK : {1, 31, 33, 200})
  for (const float spread : {1.f, 4.f})
  for (const DataType dtype : {DataType::FLOAT32, DataType::FLOAT16}) {
    SCOPED_TRACE(::testing::Message() << "BH=" << BH << " SQ=" << SQ << " SK=" << SK
                 << " spread=" << spread << " fp16=" << (dtype == DataType::FLOAT16));
    const float scale = 0.125f;
    std::vector<float> q(BH * SQ * D), k(BH * SK * D), v(BH * SK * D);
    for (auto& x : q) x = next() * spread;
    for (auto& x : k) x = next() * spread;
    for (auto& x : v) x = next();
    const StorageView qs = StorageView({BH, SQ, D}, q).to(dtype);
    const StorageView ks = StorageView({BH, SK, D}, k).to(dtype);
    const StorageView vs = StorageView({BH, SK, D}, v).to(dtype);
    const std::vector<float> qr = qs.to_float32().to_vector<float>();
    const std::vector<float> kr = ks.to_float32().to_vector<float>();
    const std::vector<float> vr = vs.to_float32().to_vector<float>();

    std::vector<float> expected(BH * SQ * D);
    std::vector<double> sc(SK);
    for (dim_t bh = 0; bh < BH; ++bh)
      for (dim_t i = 0; i < SQ; ++i) {
        double mx = -INFINITY, sum = 0;
        for (dim_t t = 0; t < SK; ++t) {
          double dot = 0;
          for (dim_t d = 0; d < D; ++d)
            dot += double(qr[(bh * SQ + i) * D + d]) * kr[(bh * SK + t) * D + d];
          sc[t] = dot * scale;
          mx = std::max(mx, sc[t]);
        }
        for (dim_t t = 0; t < SK; ++t) { sc[t] = std::exp(sc[t] - mx); sum += sc[t]; }
        for (dim_t d = 0; d < D; ++d) {
          double o = 0;
          for (dim_t t = 0; t < SK; ++t)
            o += sc[t] * vr[(bh * SK + t) * D + d];
          expected[(bh * SQ + i) * D + d] = float(o / sum);
        }
      }

    const StorageView qm = qs.to(Device::METAL), km = ks.to(Device::METAL),
                      vm = vs.to(Device::METAL);
    StorageView out({BH, SQ, D}, dtype, Device::METAL);
    if (dtype == DataType::FLOAT32)
      metal::flash_attention(qm.data<float>(), km.data<float>(), vm.data<float>(),
                             out.data<float>(), BH, SQ, SK, D, scale);
    else
      metal::flash_attention(qm.data<float16_t>(), km.data<float16_t>(),
                             vm.data<float16_t>(), out.data<float16_t>(), BH, SQ, SK, D,
                             scale);
    expect_storage_eq(out.to_float32().to(Device::CPU), StorageView({BH, SQ, D}, expected),
                      dtype == DataType::FLOAT16 ? 5e-3f : 1e-4f);
  }
}

// dot_product_attention routes unmasked many-query attention to the fused kernel on
// Metal; it must match the CPU path.
TEST(MetalFlashAttentionTest, DotProductAttentionMatchesCpu) {
  uint32_t state = 5;
  auto fill = [&state](dim_t n) {
    std::vector<float> x(n);
    for (auto& e : x) {
      state = state * 1664525u + 1013904223u;
      e = static_cast<float>(state >> 8) / static_cast<float>(1u << 23) - 1.f;
    }
    return x;
  };
  const dim_t B = 2, H = 3, SQ = 70, SK = 90, D = metal::flash_attention_depth();
  const StorageView q({B, H, SQ, D}, fill(B * H * SQ * D));
  const StorageView k({B, H, SK, D}, fill(B * H * SK * D));
  const StorageView v({B, H, SK, D}, fill(B * H * SK * D));
  StorageView expected;
  layers::dot_product_attention(q, k, v, nullptr, nullptr, nullptr, nullptr, nullptr,
                                0, 0, 0, expected, nullptr, false, 0.125f);
  for (const DataType dtype : {DataType::FLOAT32, DataType::FLOAT16}) {
    SCOPED_TRACE(dtype == DataType::FLOAT16 ? "fp16" : "fp32");
    StorageView out(dtype, Device::METAL);
    layers::dot_product_attention(q.to(dtype).to(Device::METAL), k.to(dtype).to(Device::METAL),
                                  v.to(dtype).to(Device::METAL), nullptr, nullptr, nullptr,
                                  nullptr, nullptr, 0, 0, 0, out, nullptr, false, 0.125f);
    expect_storage_eq(out.to_float32().to(Device::CPU), expected,
                      dtype == DataType::FLOAT16 ? 1e-2f : 1e-4f);
  }
}

// Strided form: Q/K/V read in place from a fused [B, S, 3*H*D] projection and the
// output written as [B, S, H*D], against the contiguous kernel on explicitly split heads.
TEST(MetalFlashAttentionTest, StridedFusedQkvMatchesContiguous) {
  const dim_t D = metal::flash_attention_depth();
  uint32_t state = 21;
  auto next = [&state]() {
    state = state * 1664525u + 1013904223u;
    return static_cast<float>(state >> 8) / static_cast<float>(1u << 23) - 1.f;
  };
  for (const dim_t B : {1, 2})
  for (const dim_t H : {1, 3})
  for (const dim_t S : {9, 70, 130})
  for (const DataType dtype : {DataType::FLOAT32, DataType::FLOAT16}) {
    SCOPED_TRACE(::testing::Message() << "B=" << B << " H=" << H << " S=" << S
                 << " fp16=" << (dtype == DataType::FLOAT16));
    const dim_t HD = H * D;
    std::vector<float> fused(B * S * 3 * HD);
    for (auto& x : fused) x = next() * 2.f;
    // Reference: split heads on the host into contiguous [B*H, S, D] q/k/v.
    std::vector<float> q(B * H * S * D), k(q.size()), v(q.size());
    for (dim_t b = 0; b < B; ++b)
      for (dim_t s2 = 0; s2 < S; ++s2)
        for (dim_t h = 0; h < H; ++h)
          for (dim_t d = 0; d < D; ++d) {
            const dim_t src = (b * S + s2) * 3 * HD + h * D + d;
            const dim_t dst = ((b * H + h) * S + s2) * D + d;
            q[dst] = fused[src];
            k[dst] = fused[src + HD];
            v[dst] = fused[src + 2 * HD];
          }
    const auto on_metal = [&](const std::vector<float>& x, Shape shape) {
      return StorageView(std::move(shape), x).to(dtype).to(Device::METAL);
    };
    const StorageView fm = on_metal(fused, {B, S, 3 * HD});
    const StorageView qm = on_metal(q, {B * H, S, D}), km = on_metal(k, {B * H, S, D}),
                      vm = on_metal(v, {B * H, S, D});
    StorageView ref({B * H, S, D}, dtype, Device::METAL), out({B, S, HD}, dtype, Device::METAL);
    const metal::FlashAttentionStrides st{H, S * 3 * HD, D, 3 * HD, S * 3 * HD, D, 3 * HD,
                                          S * HD, D, HD};
    if (dtype == DataType::FLOAT32) {
      metal::flash_attention(qm.data<float>(), km.data<float>(), vm.data<float>(),
                             ref.data<float>(), B * H, S, S, D, 0.125f);
      const float* base = fm.data<float>();
      metal::flash_attention_strided(base, base + HD, base + 2 * HD, out.data<float>(),
                                     B * H, S, S, D, 0.125f, st);
    } else {
      metal::flash_attention(qm.data<float16_t>(), km.data<float16_t>(), vm.data<float16_t>(),
                             ref.data<float16_t>(), B * H, S, S, D, 0.125f);
      const float16_t* base = fm.data<float16_t>();
      metal::flash_attention_strided(base, base + HD, base + 2 * HD,
                                     out.data<float16_t>(), B * H, S, S, D, 0.125f, st);
    }
    // Same kernel and summation order: the in-place result must be bit-identical once
    // the reference is rearranged from [B*H, S, D] to [B, S, H*D].
    const std::vector<float> r = ref.to_float32().to(Device::CPU).to_vector<float>();
    const std::vector<float> o = out.to_float32().to(Device::CPU).to_vector<float>();
    for (dim_t b = 0; b < B; ++b)
      for (dim_t h = 0; h < H; ++h)
        for (dim_t s2 = 0; s2 < S; ++s2)
          for (dim_t d = 0; d < D; ++d)
            ASSERT_EQ(o[(b * S + s2) * HD + h * D + d], r[((b * H + h) * S + s2) * D + d])
              << "b=" << b << " h=" << h << " s=" << s2 << " d=" << d;
  }
}

// Encoder self-attention layer with d_head 64 takes the in-place path on Metal; it must
// match the CPU layer.
TEST(MetalFlashAttentionTest, SelfAttentionLayerMatchesCpu) {
  constexpr dim_t HEADS = 2, DH = 64, DM = HEADS * DH, SEQ = 40;
  uint32_t state = 9;
  auto fill = [&state](dim_t n, float amp) {
    std::vector<float> x(n);
    for (auto& e : x) {
      state = state * 1664525u + 1013904223u;
      e = amp * (static_cast<float>(state >> 8) / static_cast<float>(1u << 23) - 1.f);
    }
    return x;
  };
  class LayerModel : public models::Model {
  public:
    LayerModel(Device device, ComputeType ct, const std::vector<float>& w0,
               const std::vector<float>& b0, const std::vector<float>& w1,
               const std::vector<float>& b1) {
      // A mock model does not convert registered weights; store them in the compute type.
      const DataType dt = ct == ComputeType::FLOAT16 ? DataType::FLOAT16 : DataType::FLOAT32;
      register_variable("attn/linear_0/weight", StorageView({3 * DM, DM}, w0).to(dt));
      register_variable("attn/linear_0/bias", StorageView({3 * DM}, b0).to(dt));
      register_variable("attn/linear_1/weight", StorageView({DM, DM}, w1).to(dt));
      register_variable("attn/linear_1/bias", StorageView({DM}, b1).to(dt));
      set_compute_type(ct, device, 0, false);
      set_device(device);
    }
  protected:
    std::unique_ptr<Model> clone() const override { return nullptr; }
  };
  const auto w0 = fill(3 * DM * DM, 0.1f), b0 = fill(3 * DM, 0.1f);
  const auto w1 = fill(DM * DM, 0.1f), b1 = fill(DM, 0.1f);
  const StorageView input({2, SEQ, DM}, fill(2 * SEQ * DM, 1.f));

  LayerModel cpu_model(Device::CPU, ComputeType::FLOAT32, w0, b0, w1, b1);
  layers::MultiHeadAttention cpu_attn(cpu_model, "attn", HEADS, /*self_attention=*/true);
  StorageView expected;
  cpu_attn(input, input, nullptr, expected);

  for (const auto ct : {ComputeType::FLOAT32, ComputeType::FLOAT16}) {
    const DataType dtype = ct == ComputeType::FLOAT16 ? DataType::FLOAT16 : DataType::FLOAT32;
    SCOPED_TRACE(dtype == DataType::FLOAT16 ? "fp16" : "fp32");
    LayerModel model(Device::METAL, ct, w0, b0, w1, b1);
    layers::MultiHeadAttention attn(model, "attn", HEADS, /*self_attention=*/true);
    const StorageView x = input.to(dtype).to(Device::METAL);
    StorageView out(dtype, Device::METAL);
    attn(x, x, nullptr, out);
    ASSERT_EQ(out.shape(), expected.shape());
    expect_storage_eq(out.to_float32().to(Device::CPU), expected,
                      dtype == DataType::FLOAT16 ? 2e-2f : 1e-4f);
  }
}

TEST(MetalAttentionMaskTest, WindowMatchesCpuPrimitive) {
  for (const dim_t queries : {1, 3, 5})
  for (const dim_t keys : {1, 7, 33, 130})
  for (const dim_t offset : {0, 2, 9})
  for (const dim_t window : {1, 2, 4, 200})
  for (const bool with_lengths : {false, true})
  for (const DataType dtype : {DataType::FLOAT32, DataType::FLOAT16}) {
    SCOPED_TRACE(::testing::Message() << "queries=" << queries << " keys=" << keys
                 << " offset=" << offset << " window=" << window
                 << " lengths=" << with_lengths << " fp16=" << (dtype == DataType::FLOAT16));
    const dim_t rows = 2 * queries;
    StorageView scores = StorageView({rows, keys}, distinct_scores(rows * keys)).to(dtype);
    std::vector<int32_t> lengths(rows);
    for (dim_t r = 0; r < rows; ++r)
      lengths[r] = int32_t((r * 5) % (keys + offset + 3));
    const StorageView lengths_cpu({rows}, lengths);

    std::vector<float> expected = scores.to_float32().to_vector<float>();
    primitives<Device::CPU>::mask_attention_window(
      expected.data(), with_lengths ? lengths.data() : nullptr, rows, queries, keys, offset,
      window);

    StorageView on_metal = scores.to(Device::METAL);
    const StorageView lengths_metal = lengths_cpu.to(Device::METAL);
    const int32_t* lengths_ptr = with_lengths ? lengths_metal.data<int32_t>() : nullptr;
    if (dtype == DataType::FLOAT32)
      metal::mask_attention_window(on_metal.data<float>(), lengths_ptr, rows, queries, keys,
                                   offset, window);
    else
      metal::mask_attention_window(on_metal.data<float16_t>(), lengths_ptr, rows, queries,
                                   keys, offset, window);
    expect_same_mask(on_metal, expected);
  }
}

TEST(MetalAttentionMaskTest, MergedMatchesCpuPrimitive) {
  for (const dim_t query_size : {1, 4})
  for (const dim_t self_size : {1, 6, 140})
  for (const dim_t memory_size : {0, 5})
  for (const dim_t window : {0, 2, 3})
  for (const dim_t right_window : {0, 1, 3})
  for (const dim_t offset : {0, 3})
  for (const int lengths_mode : {0, 1, 2, 3})  // none, self, memory, both
  for (const DataType dtype : {DataType::FLOAT32, DataType::FLOAT16}) {
    SCOPED_TRACE(::testing::Message() << "q=" << query_size << " self=" << self_size
                 << " memory=" << memory_size << " window=" << window
                 << " right=" << right_window << " offset=" << offset
                 << " lengths_mode=" << lengths_mode
                 << " fp16=" << (dtype == DataType::FLOAT16));
    const dim_t rows = 3 * query_size, depth = self_size + memory_size;
    StorageView scores = StorageView({rows, depth}, distinct_scores(rows * depth)).to(dtype);
    std::vector<int32_t> self_lengths(rows), memory_lengths(rows);
    for (dim_t r = 0; r < rows; ++r) {
      self_lengths[r] = int32_t((r * 3) % (self_size + 2));
      memory_lengths[r] = int32_t((r * 2) % (memory_size + 2));
    }
    const bool use_self = lengths_mode & 1, use_memory = lengths_mode & 2;

    std::vector<float> expected = scores.to_float32().to_vector<float>();
    primitives<Device::CPU>::mask_merged_attention(
      expected.data(), use_self ? self_lengths.data() : nullptr,
      use_memory ? memory_lengths.data() : nullptr, rows, self_size, memory_size,
      query_size, offset, window, right_window);

    StorageView on_metal = scores.to(Device::METAL);
    const StorageView self_metal = StorageView({rows}, self_lengths).to(Device::METAL);
    const StorageView memory_metal = StorageView({rows}, memory_lengths).to(Device::METAL);
    const int32_t* self_ptr = use_self ? self_metal.data<int32_t>() : nullptr;
    const int32_t* memory_ptr = use_memory ? memory_metal.data<int32_t>() : nullptr;
    if (dtype == DataType::FLOAT32)
      metal::mask_merged_attention(on_metal.data<float>(), self_ptr, memory_ptr, rows,
                                   self_size, memory_size, query_size, offset, window,
                                   right_window);
    else
      metal::mask_merged_attention(on_metal.data<float16_t>(), self_ptr, memory_ptr, rows,
                                   self_size, memory_size, query_size, offset, window,
                                   right_window);
    expect_same_mask(on_metal, expected);
  }
}
#endif

TEST(AttentionTest, EncoderWindowRecognizesPackedMemoryProjection) {
  constexpr dim_t WIDTH = 4;
  class WindowModel : public models::Model {
  public:
    WindowModel(bool packed) {
      // Zero Q/K gives uniform attention over the sliding window; V/output
      // are identity projections. Only the decoder marker's name changes.
      std::vector<float> qkv(3 * WIDTH * WIDTH, 0.f), out(WIDTH * WIDTH, 0.f);
      for (dim_t i = 0; i < WIDTH; ++i) {
        qkv[2 * WIDTH * WIDTH + i * WIDTH + i] = 1.f;
        out[i * WIDTH + i] = 1.f;
      }
      register_variable("attn/linear_0/weight", StorageView({3 * WIDTH, WIDTH}, qkv));
      register_variable("attn/linear_1/weight", StorageView({WIDTH, WIDTH}, out));
      register_variable("attn/sliding_window", StorageView(int32_t(3)));
      register_variable(std::string("decoder/layer_0/self_attention/memory_kv/")
                          + (packed ? "weight_packed" : "weight"),
                        StorageView(0.f));
      set_compute_type(ComputeType::FLOAT32, Device::CPU, 0, false);
    }
  protected:
    std::unique_ptr<Model> clone() const override { return nullptr; }
  };

  std::vector<float> input_data, expected_data;
  for (const float value : {1.f, 2.f, 4.f, 8.f, 16.f})
    input_data.insert(input_data.end(), WIDTH, value);
  for (const float value : {1.5f, 7.f / 3, 14.f / 3, 28.f / 3, 12.f})
    expected_data.insert(expected_data.end(), WIDTH, value);
  const StorageView input({1, 5, WIDTH}, input_data);
  const StorageView expected({1, 5, WIDTH}, expected_data);
  for (const bool packed : {false, true}) {
    SCOPED_TRACE(packed);
    WindowModel model(packed);
    layers::MultiHeadAttention attention(model, "attn", 1, /*self_attention=*/true);
    StorageView output;
    attention(input, input, nullptr, output);
    expect_storage_eq(output, expected, 1e-5);
  }
}

// MHA: Each head has independent K/V
TEST_F(CrossAttentionTest, StandardMultiHeadAttention) {
  MockModel model(NUM_HEADS, NUM_HEADS);
  TestableAttention attention(model, "attn", NUM_HEADS, false, false, true);

  StorageView queries({BATCH, Q_LEN, D_MODEL}, DataType::FLOAT32);
  StorageView values({BATCH, V_LEN, D_MODEL}, std::vector<float>(BATCH * V_LEN * D_MODEL, 1.0f));
  StorageView fused_proj({BATCH, Q_LEN, NUM_HEADS * D_HEAD}, DataType::FLOAT32);
  StorageView q_proj(DataType::FLOAT32), k_proj(DataType::FLOAT32), v_proj(DataType::FLOAT32);
  StorageView cached_keys(DataType::FLOAT32), cached_values(DataType::FLOAT32);
  dim_t beam = 1;

  attention.process_cross_attention(queries, values, fused_proj, q_proj, k_proj, v_proj,
                                    &cached_keys, &cached_values, nullptr, nullptr, beam);

  // Shape: [batch, num_heads, time, d_head] - each head has own K/V
  ASSERT_EQ(cached_keys.shape(), (Shape{BATCH, NUM_HEADS, V_LEN, D_HEAD}));
  ASSERT_EQ(cached_values.shape(), cached_keys.shape());
}
