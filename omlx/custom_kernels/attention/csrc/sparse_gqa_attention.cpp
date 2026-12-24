// SPDX-License-Identifier: Apache-2.0

#include "sparse_gqa_attention.h"
#include "omlx/binary_dir.h"

#include <dlfcn.h>
#include <filesystem>
#include <sstream>

#include "mlx/backend/common/utils.h"
#include "mlx/backend/metal/device.h"
#include "mlx/backend/metal/utils.h"
#include "mlx/ops.h"
#include "mlx/utils.h"

namespace omlx::attention {

namespace {

using namespace mlx::core;

bool last_dim_contiguous(const array &arr) { return arr.strides(-1) == 1; }

struct Qwen4QSASparseGQAParams {
  int B;
  int q_heads;
  int kv_heads;
  int qL;
  int kL;
  int topk;
  int gqa_factor;
  int q_offset;

  float scale;

  int64_t Q_strides[3];
  int64_t K_strides[3];
  int64_t V_strides[3];
  int64_t Topk_strides[3];
  int64_t O_strides[3];
};

struct Qwen4QSAAffineStrides {
  int64_t Kw_strides[2];
  int64_t Ks_strides[2];
  int64_t Kb_strides[2];
  int64_t Vw_strides[2];
  int64_t Vs_strides[2];
  int64_t Vb_strides[2];
};

class SparseGQAAttentionPrimitive : public Primitive {
public:
  SparseGQAAttentionPrimitive(Stream stream, float scale, int q_offset,
                             int key_tile, int dimension_tile, int bits)
      : Primitive(stream), scale_(scale), q_offset_(q_offset),
        key_tile_(key_tile), dimension_tile_(dimension_tile), bits_(bits) {}

  static bool unsupported_query(const array &q, const array &selected,
                                int q_offset, int key_tile,
                                int dimension_tile, Stream stream) {
    if (stream.device == Device::cpu) {
      return true;
    }
    if (q.dtype() != float16 && q.dtype() != bfloat16) {
      return true;
    }
    if (q.ndim() != 4 || selected.ndim() != 4 || selected.dtype() != uint32) {
      return true;
    }
    if (!last_dim_contiguous(q) || !last_dim_contiguous(selected)) {
      return true;
    }
    if (q.shape(0) != 1 || selected.shape(0) != 1 ||
        (q.shape(1) != 16 && q.shape(1) != 24) || q.shape(3) != 256 ||
        q.shape(2) <= 0 || selected.shape(1) != 1 ||
        selected.shape(2) != q.shape(2) || selected.shape(3) != 512) {
      return true;
    }
    return q_offset < 0 ||
           !((dimension_tile == 32 && (key_tile == 128 || key_tile == 256)) ||
             (dimension_tile == 64 && (key_tile == 64 || key_tile == 128)));
  }

  static bool unsupported(const array &q, const array &k, const array &v,
                          const array &selected, int q_offset, int key_tile,
                          int dimension_tile, Stream stream) {
    if (unsupported_query(q, selected, q_offset, key_tile, dimension_tile,
                          stream)) {
      return true;
    }
    if (q.dtype() != k.dtype() || q.dtype() != v.dtype() || k.ndim() != 4 ||
        v.ndim() != 4 || !last_dim_contiguous(k) || !last_dim_contiguous(v)) {
      return true;
    }
    return k.shape(0) != 1 || v.shape(0) != 1 || k.shape(1) != 2 ||
           v.shape(1) != 2 || k.shape(3) != 256 || v.shape(3) != 256 ||
           k.shape(2) != v.shape(2) || q_offset + q.shape(2) > k.shape(2);
  }

  static bool unsupported_affine(const array &q,
                                 const std::vector<array> &rows,
                                 const array &selected, int q_offset,
                                 int bits, int key_tile, int dimension_tile,
                                 Stream stream) {
    if (unsupported_query(q, selected, q_offset, key_tile, dimension_tile,
                          stream) ||
        (bits != 4 && bits != 8) || rows.size() != 6 || rows[0].ndim() != 4) {
      return true;
    }
    const int tokens = rows[0].shape(2);
    for (size_t i = 0; i < rows.size(); ++i) {
      const auto &part = rows[i];
      const bool words = i % 3 == 0;
      if (part.ndim() != 4 || !last_dim_contiguous(part) ||
          part.dtype() != (words ? uint32 : q.dtype()) || part.shape(0) != 1 ||
          part.shape(1) != 2 || part.shape(2) != tokens ||
          part.shape(3) != (words ? 8 * bits : 256 / 64)) {
        return true;
      }
    }
    return q_offset + q.shape(2) > tokens;
  }

  void eval_cpu(const std::vector<array> & /* inputs */,
                std::vector<array> & /* outputs */) override {
    throw std::runtime_error("SparseGQAAttentionPrimitive has no CPU path.");
  }

  void eval_gpu(const std::vector<array> &inputs,
                std::vector<array> &outputs) override {
    auto &stream = this->stream();
    auto &device = metal::device(stream.device);
    const auto &q = inputs[0];
    const auto &k = inputs[1];
    const auto &selected = inputs.back();
    auto &out = outputs[0];

    const int gqa = q.shape(1) / k.shape(1);
    constexpr int dim = 256;
    constexpr int wm = 2;
    constexpr int hpad = 16;

    out.set_data(allocator::malloc(out.nbytes()));
    Qwen4QSASparseGQAParams params{
        /* int B = */ 1,
        q.shape(1),
        k.shape(1),
        /* int qL = */ q.shape(2),
        /* int kL = */ k.shape(2),
        /* int topk = */ selected.shape(3),
        /* int gqa_factor = */ gqa,
        /* int q_offset = */ q_offset_,
        /* float scale = */ scale_,
        /* int64_t Q_strides[3] = */ {q.strides(0), q.strides(1), q.strides(2)},
        /* int64_t K_strides[3] = */ {k.strides(0), k.strides(1), k.strides(2)},
        /* int64_t V_strides[3] = */ {0, 0, 0},
        /* int64_t Topk_strides[3] = */
        {selected.strides(0), selected.strides(1), selected.strides(2)},
        /* int64_t O_strides[3] = */
        {out.strides(0), out.strides(1), out.strides(2)}};
    if (bits_ == 0) {
      const auto &v = inputs[2];
      params.V_strides[0] = v.strides(0);
      params.V_strides[1] = v.strides(1);
      params.V_strides[2] = v.strides(2);
    }

    std::string variant = bits_ == 0 ? "" : "affine" + std::to_string(bits_) + "_";
    std::string kernel_name;
    concatenate(kernel_name, "qwen4_qsa_sparse_gqa_", variant, type_to_name(q),
                "_bk", key_tile_, "_dc", dimension_tile_, "_gqa", gqa, "_hp",
                hpad, "_d", dim, "_wm", wm);

    auto library = device.get_library("omlx_attention_kernels", binary_dir());
    auto kernel = device.get_kernel(kernel_name, library);
    auto &encoder = metal::get_command_encoder(stream);
    encoder.set_compute_pipeline_state(kernel);
    encoder.set_input_array(q, 0);
    int index = 1;
    for (size_t i = 1; i + 1 < inputs.size(); ++i) {
      encoder.set_input_array(inputs[i], index++);
    }
    encoder.set_input_array(selected, index++);
    encoder.set_output_array(out, index++);
    encoder.set_bytes(params, index++);
    if (bits_ != 0) {
      Qwen4QSAAffineStrides rows{};
      int64_t *const slots[6] = {rows.Kw_strides, rows.Ks_strides,
                                 rows.Kb_strides, rows.Vw_strides,
                                 rows.Vs_strides, rows.Vb_strides};
      for (size_t i = 0; i < 6; ++i) {
        slots[i][0] = inputs[i + 1].strides(1);
        slots[i][1] = inputs[i + 1].strides(2);
      }
      encoder.set_bytes(rows, index++);
    }
    encoder.dispatch_threadgroups(MTL::Size(q.shape(2), k.shape(1), 1),
                                  MTL::Size(32, wm, 1));
  }

  DEFINE_NAME(OMLXSparseGQAAttention)
  DEFINE_INPUT_OUTPUT_SHAPE()
  bool is_equivalent(const Primitive &other) const override {
    const auto &rhs = static_cast<const SparseGQAAttentionPrimitive &>(other);
    return scale_ == rhs.scale_ && q_offset_ == rhs.q_offset_ &&
           key_tile_ == rhs.key_tile_ &&
           dimension_tile_ == rhs.dimension_tile_ && bits_ == rhs.bits_;
  }
  auto state() const {
    return std::make_tuple(nullptr, scale_, q_offset_, key_tile_,
                           dimension_tile_, bits_);
  }

private:
  float scale_;
  int q_offset_;
  int key_tile_;
  int dimension_tile_;
  int bits_;
};

} // namespace

array sparse_gqa_attention(const array &queries, const array &keys,
                                     const array &values,
                                     const array &selected_blocks, float scale,
                                     int q_offset, int key_tile,
                                     int dimension_tile, StreamOrDevice s) {
  auto stream = to_stream(s);
  if (SparseGQAAttentionPrimitive::unsupported(
          queries, keys, values, selected_blocks, q_offset, key_tile,
          dimension_tile, stream)) {
    std::ostringstream msg;
    msg << "[attention.sparse_gqa_attention] expected "
        << "q=[1,16|24,M,256], k/v=[1,2,K,256], uint32 selected blocks="
        << "[1,1,M,512], q_offset>=0, (BK,DC) in "
        << "{(128,32),(256,32),(64,64),(128,64)}; got " << queries.shape()
        << ", " << keys.shape() << ", " << values.shape() << ", "
        << selected_blocks.shape() << ".";
    throw std::invalid_argument(msg.str());
  }

  Shape out_shape{queries.shape(0), queries.shape(1), queries.shape(2),
                  queries.shape(3)};
  return array(std::move(out_shape), queries.dtype(),
               std::make_shared<SparseGQAAttentionPrimitive>(
                   stream, scale, q_offset, key_tile, dimension_tile, 0),
               std::vector<array>{queries, keys, values, selected_blocks});
}

array sparse_gqa_attention_affine(
    const array &queries, const array &key_words, const array &key_scales,
    const array &key_biases, const array &value_words,
    const array &value_scales, const array &value_biases,
    const array &selected_blocks, float scale, int q_offset, int bits,
    int key_tile, int dimension_tile, StreamOrDevice s) {
  auto stream = to_stream(s);
  std::vector<array> rows{key_words,   key_scales,   key_biases,
                          value_words, value_scales, value_biases};
  if (SparseGQAAttentionPrimitive::unsupported_affine(
          queries, rows, selected_blocks, q_offset, bits, key_tile,
          dimension_tile, stream)) {
    std::ostringstream msg;
    msg << "[attention.sparse_gqa_attention_affine] expected "
        << "q=[1,16|24,M,256], K/V words=[1,2,K,8*bits] uint32 with "
        << "scales/biases=[1,2,K,4] in the query dtype, bits in {4,8}, uint32 "
        << "selected blocks=[1,1,M,512], q_offset>=0; got " << queries.shape()
        << ", " << key_words.shape() << ", " << key_scales.shape() << ", "
        << selected_blocks.shape() << ", bits=" << bits << ".";
    throw std::invalid_argument(msg.str());
  }

  std::vector<array> inputs{queries};
  inputs.insert(inputs.end(), rows.begin(), rows.end());
  inputs.push_back(selected_blocks);
  Shape out_shape{queries.shape(0), queries.shape(1), queries.shape(2),
                  queries.shape(3)};
  return array(std::move(out_shape), queries.dtype(),
               std::make_shared<SparseGQAAttentionPrimitive>(
                   stream, scale, q_offset, key_tile, dimension_tile, bits),
               std::move(inputs));
}

} // namespace omlx::attention
