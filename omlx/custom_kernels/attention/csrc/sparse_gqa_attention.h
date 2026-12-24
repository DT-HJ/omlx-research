// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "mlx/array.h"
#include "mlx/stream.h"
#include "mlx/utils.h"

namespace mx = mlx::core;

namespace omlx::attention {

mx::array sparse_gqa_attention(
    const mx::array &queries, const mx::array &keys, const mx::array &values,
    const mx::array &selected_blocks, float scale, int q_offset,
    int key_tile = 128, int dimension_tile = 32, mx::StreamOrDevice s = {});

// The same attention over MLX affine-quantized (group 64) K/V, without
// dequantizing the cached history: only the selected rows are read and
// dequantized inside the kernel.
mx::array sparse_gqa_attention_affine(
    const mx::array &queries, const mx::array &key_words,
    const mx::array &key_scales, const mx::array &key_biases,
    const mx::array &value_words, const mx::array &value_scales,
    const mx::array &value_biases, const mx::array &selected_blocks,
    float scale, int q_offset, int bits, int key_tile = 128,
    int dimension_tile = 32, mx::StreamOrDevice s = {});

} // namespace omlx::attention
