#include "forward/vision/cogvit/vision_forward_cogvit.h"

#include "image/patch_embedding_forward/patch_embedding_forward.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <string>
#include <vector>

#ifndef ACCELERATE_NEW_LAPACK
#define ACCELERATE_NEW_LAPACK
#endif
#include <Accelerate/Accelerate.h>

namespace llm {
namespace {

constexpr const char kVisualPrefix[] = "model.visual.";

bool fail(std::string *error, const std::string &message) {
  if (error != nullptr) {
    *error = std::string("vision_forward_cogvit: ") + message;
  }
  return false;
}

std::string shape_string(const std::vector<int64_t> &shape) {
  std::string out = "[";
  for (size_t i = 0; i < shape.size(); ++i) {
    if (i != 0) out += ", ";
    out += std::to_string(shape[i]);
  }
  out += "]";
  return out;
}

float bf16_to_float(uint16_t bits) {
  const uint32_t wide = static_cast<uint32_t>(bits) << 16;
  float value = 0.0f;
  std::memcpy(&value, &wide, sizeof value);
  return value;
}

float f16_to_float(uint16_t bits) {
  const uint32_t sign = static_cast<uint32_t>(bits >> 15) & 1u;
  const uint32_t exponent = static_cast<uint32_t>(bits >> 10) & 0x1fu;
  const uint32_t mantissa = static_cast<uint32_t>(bits) & 0x3ffu;
  uint32_t wide = 0;
  if (exponent == 0) {
    if (mantissa != 0) {
      int shift = -14;
      uint32_t m = mantissa;
      while ((m & 0x400u) == 0) {
        m <<= 1;
        --shift;
      }
      wide = (sign << 31) | (static_cast<uint32_t>(shift + 127) << 23) |
             ((m & 0x3ffu) << 13);
    }
  } else {
    wide = (sign << 31) | ((exponent + 112u) << 23) | (mantissa << 13);
  }
  float value = 0.0f;
  std::memcpy(&value, &wide, sizeof value);
  return value;
}

bool load_tensor(const WeightMap &weights, const std::string &name,
                 std::initializer_list<int64_t> shape, std::vector<float> *out,
                 std::string *error) {
  const TensorView *view = weights.find(name);
  if (view == nullptr) return fail(error, "missing weight " + name);
  const std::vector<int64_t> expected(shape);
  if (view->shape != expected) {
    return fail(error, name + " has shape " + shape_string(view->shape) +
                           ", expected " + shape_string(expected));
  }
  if (view->data == nullptr) return fail(error, name + " has no data");
  const size_t count = static_cast<size_t>(view->numel());
  const uint8_t *raw = static_cast<const uint8_t *>(view->data);
  out->resize(count);
  switch (view->dtype) {
    case DType::kF32: {
      for (size_t i = 0; i < count; ++i) {
        float value = 0.0f;
        std::memcpy(&value, raw + i * sizeof(float), sizeof value);
        (*out)[i] = value;
      }
      break;
    }
    case DType::kF64: {
      for (size_t i = 0; i < count; ++i) {
        double value = 0.0;
        std::memcpy(&value, raw + i * sizeof(double), sizeof value);
        (*out)[i] = static_cast<float>(value);
      }
      break;
    }
    case DType::kBF16: {
      for (size_t i = 0; i < count; ++i) {
        uint16_t bits = 0;
        std::memcpy(&bits, raw + i * sizeof(uint16_t), sizeof bits);
        (*out)[i] = bf16_to_float(bits);
      }
      break;
    }
    case DType::kF16: {
      for (size_t i = 0; i < count; ++i) {
        uint16_t bits = 0;
        std::memcpy(&bits, raw + i * sizeof(uint16_t), sizeof bits);
        (*out)[i] = f16_to_float(bits);
      }
      break;
    }
    default:
      return fail(error, name + " has unsupported dtype " +
                             std::string(dtype_name(view->dtype)));
  }
  return true;
}

struct Linear {
  int in = 0;
  int out = 0;
  bool has_bias = false;
  std::vector<float> weight;
  std::vector<float> bias;

  bool load(const WeightMap &weights, const std::string &name, int in_dim,
            int out_dim, bool with_bias, std::string *error) {
    in = in_dim;
    out = out_dim;
    has_bias = with_bias;
    if (!load_tensor(weights, name + ".weight", {out_dim, in_dim}, &weight,
                     error)) {
      return false;
    }
    if (with_bias &&
        !load_tensor(weights, name + ".bias", {out_dim}, &bias, error)) {
      return false;
    }
    return true;
  }
};

// c[m, n] = alpha * a[m, k] * b[n, k]^T
void matmul_nt(const float *a, const float *b, int m, int k, int n, float alpha,
               float *c) {
  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, m, n, k, alpha, a, k, b,
              k, 0.0f, c, n);
}

void linear_forward(const Linear &layer, const float *x, int rows, float *y) {
  matmul_nt(x, layer.weight.data(), rows, layer.in, layer.out, 1.0f, y);
  if (layer.has_bias) {
    for (int r = 0; r < rows; ++r) {
      float *y_row = y + static_cast<size_t>(r) * layer.out;
      for (int o = 0; o < layer.out; ++o) y_row[o] += layer.bias[o];
    }
  }
}

void rms_norm_vec(float *x, int dim, const float *weight, float eps) {
  float sum = 0.0f;
  for (int i = 0; i < dim; ++i) sum += x[i] * x[i];
  const float scale = 1.0f / std::sqrt(sum / static_cast<float>(dim) + eps);
  for (int i = 0; i < dim; ++i) x[i] = x[i] * scale * weight[i];
}

void rms_norm_rows(const float *x, int rows, int dim, const float *weight,
                   float eps, float *y) {
  for (int r = 0; r < rows; ++r) {
    const float *in_row = x + static_cast<size_t>(r) * dim;
    float *out_row = y + static_cast<size_t>(r) * dim;
    float sum = 0.0f;
    for (int i = 0; i < dim; ++i) sum += in_row[i] * in_row[i];
    const float scale = 1.0f / std::sqrt(sum / static_cast<float>(dim) + eps);
    for (int i = 0; i < dim; ++i) out_row[i] = in_row[i] * scale * weight[i];
  }
}

void layer_norm_rows(const float *x, int rows, int dim, const float *weight,
                     const float *bias, float eps, float *y) {
  for (int r = 0; r < rows; ++r) {
    const float *in_row = x + static_cast<size_t>(r) * dim;
    float *out_row = y + static_cast<size_t>(r) * dim;
    float mean = 0.0f;
    for (int i = 0; i < dim; ++i) mean += in_row[i];
    mean /= static_cast<float>(dim);
    float variance = 0.0f;
    for (int i = 0; i < dim; ++i) {
      const float delta = in_row[i] - mean;
      variance += delta * delta;
    }
    variance /= static_cast<float>(dim);
    const float inv = 1.0f / std::sqrt(variance + eps);
    for (int i = 0; i < dim; ++i) {
      out_row[i] = (in_row[i] - mean) * inv * weight[i] + bias[i];
    }
  }
}

float silu(float x) { return x / (1.0f + std::exp(-x)); }

float gelu(float x) {
  return 0.5f * x * (1.0f + std::erf(x * 0.7071067811865476f));
}

// Axial 2D RoPE over the whole head: the first half of the head rotates with
// the patch row index, the second half with the column index, both repeated
// over the head (i.e. [h, w, h, w] frequencies).
void build_rope(const CogVitConfig &config, int grid_h, int grid_w,
                std::vector<float> *cos_out, std::vector<float> *sin_out) {
  const int head_dim = config.head_dim;
  const int half = head_dim / 2;
  const int freqs = half / 2;
  const int merge = config.merge;
  const int seq = grid_h * grid_w * merge * merge;

  std::vector<float> inv_freq(static_cast<size_t>(freqs));
  for (int j = 0; j < freqs; ++j) {
    inv_freq[j] =
        1.0f / std::pow(config.rope_theta, 2.0f * j / static_cast<float>(half));
  }

  cos_out->assign(static_cast<size_t>(seq) * head_dim, 0.0f);
  sin_out->assign(static_cast<size_t>(seq) * head_dim, 0.0f);
  for (int cy = 0; cy < grid_h; ++cy) {
    for (int cx = 0; cx < grid_w; ++cx) {
      for (int my = 0; my < merge; ++my) {
        for (int mx = 0; mx < merge; ++mx) {
          const int token = ((cy * grid_w + cx) * merge + my) * merge + mx;
          const float row = static_cast<float>(cy * merge + my);
          const float col = static_cast<float>(cx * merge + mx);
          float *c = cos_out->data() + static_cast<size_t>(token) * head_dim;
          float *s = sin_out->data() + static_cast<size_t>(token) * head_dim;
          for (int j = 0; j < freqs; ++j) {
            const float angle_h = row * inv_freq[j];
            const float angle_w = col * inv_freq[j];
            c[j] = std::cos(angle_h);
            s[j] = std::sin(angle_h);
            c[freqs + j] = std::cos(angle_w);
            s[freqs + j] = std::sin(angle_w);
          }
          for (int i = half; i < head_dim; ++i) {
            c[i] = c[i - half];
            s[i] = s[i - half];
          }
        }
      }
    }
  }
}

// out = x * cos + rotate_half(x) * sin, with rotate_half(x) = [-x2, x1].
void apply_rope(float *x, int head_dim, const float *cos_t,
                const float *sin_t) {
  const int half = head_dim / 2;
  for (int i = 0; i < half; ++i) {
    const float a = x[i];
    const float b = x[i + half];
    x[i] = a * cos_t[i] - b * sin_t[i];
    x[i + half] = b * cos_t[i + half] + a * sin_t[i + half];
  }
}

// Non-causal attention for one head over the full sequence. q, k, v, out are
// [seq, dim]; a full attention window over the image is used (as in the
// reference, which passes no attention mask).
void attention_head(const float *q, const float *k, const float *v, int seq,
                    int dim, float scale, float *out) {
  const int block = 64;
  std::vector<float> scores(static_cast<size_t>(std::min(block, seq)) * seq);
  for (int start = 0; start < seq; start += block) {
    const int rows = std::min(block, seq - start);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, rows, seq, dim, scale,
                q + static_cast<size_t>(start) * dim, dim, k, dim, 0.0f,
                scores.data(), seq);
    for (int r = 0; r < rows; ++r) {
      float *row = scores.data() + static_cast<size_t>(r) * seq;
      float max = row[0];
      for (int j = 1; j < seq; ++j) max = std::max(max, row[j]);
      float sum = 0.0f;
      for (int j = 0; j < seq; ++j) {
        row[j] = std::exp(row[j] - max);
        sum += row[j];
      }
      const float inv = 1.0f / sum;
      for (int j = 0; j < seq; ++j) row[j] *= inv;
    }
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, rows, dim, seq, 1.0f,
                scores.data(), seq, v, dim, 0.0f,
                out + static_cast<size_t>(start) * dim, dim);
  }
}


// One vision block's weights; loaded per layer and dropped afterwards so only
// a single layer is resident as f32.
struct BlockWeights {
  std::vector<float> norm1;
  std::vector<float> norm2;
  std::vector<float> q_norm;
  std::vector<float> k_norm;
  Linear qkv;
  Linear proj;
  Linear gate;
  Linear up;
  Linear down;

  bool load(const WeightMap &weights, int layer, const CogVitConfig &config,
            std::string *error) {
    const std::string base =
        std::string(kVisualPrefix) + "blocks." + std::to_string(layer) + ".";
    const int hidden = config.hidden;
    const int head_dim = config.head_dim;
    return load_tensor(weights, base + "norm1.weight", {hidden}, &norm1,
                       error) &&
           load_tensor(weights, base + "norm2.weight", {hidden}, &norm2,
                       error) &&
           load_tensor(weights, base + "attn.q_norm.weight", {head_dim},
                       &q_norm, error) &&
           load_tensor(weights, base + "attn.k_norm.weight", {head_dim},
                       &k_norm, error) &&
           qkv.load(weights, base + "attn.qkv", hidden, 3 * hidden, true,
                    error) &&
           proj.load(weights, base + "attn.proj", hidden, hidden, true,
                     error) &&
           gate.load(weights, base + "mlp.gate_proj", hidden,
                     config.intermediate, true, error) &&
           up.load(weights, base + "mlp.up_proj", hidden, config.intermediate,
                   true, error) &&
           down.load(weights, base + "mlp.down_proj", config.intermediate,
                     hidden, true, error);
  }
};

// Reused across layers: one buffer per intermediate tensor of a block.
struct BlockScratch {
  std::vector<float> normed;
  std::vector<float> qkv;
  std::vector<float> mixed;
  std::vector<float> gate;
  std::vector<float> up;
  std::vector<float> projected;
  std::vector<float> head_q;
  std::vector<float> head_k;
  std::vector<float> head_v;
  std::vector<float> head_out;

  void allocate(int seq, const CogVitConfig &config) {
    const size_t hidden_span = static_cast<size_t>(seq) * config.hidden;
    const size_t head_span = static_cast<size_t>(seq) * config.head_dim;
    normed.assign(hidden_span, 0.0f);
    qkv.assign(static_cast<size_t>(seq) * 3 * config.hidden, 0.0f);
    mixed.assign(hidden_span, 0.0f);
    gate.assign(static_cast<size_t>(seq) * config.intermediate, 0.0f);
    up.assign(gate.size(), 0.0f);
    projected.assign(hidden_span, 0.0f);
    head_q.assign(head_span, 0.0f);
    head_k.assign(head_span, 0.0f);
    head_v.assign(head_span, 0.0f);
    head_out.assign(head_span, 0.0f);
  }
};

void add_in_place(std::vector<float> *dst, const std::vector<float> &src) {
  for (size_t i = 0; i < dst->size(); ++i) (*dst)[i] += src[i];
}

// Per-head QK RMSNorm and 2D axial RoPE on scratch->qkv, then full attention
// per head into scratch->mixed.
void attention_forward(const BlockWeights &weights, const CogVitConfig &config,
                       int seq, const std::vector<float> &rope_cos,
                       const std::vector<float> &rope_sin,
                       BlockScratch *scratch) {
  const int hidden = config.hidden;
  const int head_dim = config.head_dim;
  const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

  for (int t = 0; t < seq; ++t) {
    float *row = scratch->qkv.data() + static_cast<size_t>(t) * 3 * hidden;
    const float *cos_t = rope_cos.data() + static_cast<size_t>(t) * head_dim;
    const float *sin_t = rope_sin.data() + static_cast<size_t>(t) * head_dim;
    for (int h = 0; h < config.heads; ++h) {
      float *q = row + static_cast<size_t>(h) * head_dim;
      float *k = row + hidden + static_cast<size_t>(h) * head_dim;
      rms_norm_vec(q, head_dim, weights.q_norm.data(), config.eps);
      rms_norm_vec(k, head_dim, weights.k_norm.data(), config.eps);
      apply_rope(q, head_dim, cos_t, sin_t);
      apply_rope(k, head_dim, cos_t, sin_t);
    }
  }

  for (int h = 0; h < config.heads; ++h) {
    for (int t = 0; t < seq; ++t) {
      const float *row =
          scratch->qkv.data() + static_cast<size_t>(t) * 3 * hidden;
      const size_t offset = static_cast<size_t>(h) * head_dim;
      const size_t slot = static_cast<size_t>(t) * head_dim;
      std::memcpy(scratch->head_q.data() + slot, row + offset,
                  head_dim * sizeof(float));
      std::memcpy(scratch->head_k.data() + slot, row + hidden + offset,
                  head_dim * sizeof(float));
      std::memcpy(scratch->head_v.data() + slot, row + 2 * hidden + offset,
                  head_dim * sizeof(float));
    }
    attention_head(scratch->head_q.data(), scratch->head_k.data(),
                   scratch->head_v.data(), seq, head_dim, scale,
                   scratch->head_out.data());
    for (int t = 0; t < seq; ++t) {
      std::memcpy(scratch->mixed.data() + static_cast<size_t>(t) * hidden +
                      static_cast<size_t>(h) * head_dim,
                  scratch->head_out.data() + static_cast<size_t>(t) * head_dim,
                  head_dim * sizeof(float));
    }
  }
}

// norm1 -> attention -> residual, then norm2 -> SwiGLU MLP -> residual.
void block_forward(const BlockWeights &weights, const CogVitConfig &config,
                   int seq, const std::vector<float> &rope_cos,
                   const std::vector<float> &rope_sin, BlockScratch *scratch,
                   std::vector<float> *x) {
  const int hidden = config.hidden;

  rms_norm_rows(x->data(), seq, hidden, weights.norm1.data(), config.eps,
                scratch->normed.data());
  linear_forward(weights.qkv, scratch->normed.data(), seq, scratch->qkv.data());
  attention_forward(weights, config, seq, rope_cos, rope_sin, scratch);
  linear_forward(weights.proj, scratch->mixed.data(), seq,
                 scratch->projected.data());
  add_in_place(x, scratch->projected);

  rms_norm_rows(x->data(), seq, hidden, weights.norm2.data(), config.eps,
                scratch->normed.data());
  linear_forward(weights.gate, scratch->normed.data(), seq,
                 scratch->gate.data());
  linear_forward(weights.up, scratch->normed.data(), seq,
                 scratch->up.data());
  for (size_t i = 0; i < scratch->gate.size(); ++i) {
    scratch->gate[i] = silu(scratch->gate[i]) * scratch->up[i];
  }
  linear_forward(weights.down, scratch->gate.data(), seq,
                 scratch->projected.data());
  add_in_place(x, scratch->projected);
}

bool run_blocks(std::vector<float> *x, const WeightMap &weights,
                const CogVitConfig &config, int seq,
                const std::vector<float> &rope_cos,
                const std::vector<float> &rope_sin, std::string *error) {
  BlockScratch scratch;
  scratch.allocate(seq, config);
  for (int layer = 0; layer < config.layers; ++layer) {
    BlockWeights layer_weights;
    if (!layer_weights.load(weights, layer, config, error)) return false;
    block_forward(layer_weights, config, seq, rope_cos, rope_sin, &scratch, x);
  }
  return true;
}

// Loads the Conv3d patch-embed projection and hands off to the image layer.
bool patch_embed_forward(const PatchGrid &grid, const WeightMap &weights,
                         const CogVitConfig &config, std::vector<float> *out,
                         std::string *error) {
  const std::string prefix = kVisualPrefix;
  std::vector<float> conv_weight;
  std::vector<float> conv_bias;
  if (!load_tensor(weights, prefix + "patch_embed.proj.weight",
                   {config.hidden, config.in_channels, config.temporal,
                    config.patch, config.patch},
                   &conv_weight, error) ||
      !load_tensor(weights, prefix + "patch_embed.proj.bias", {config.hidden},
                   &conv_bias, error)) {
    return false;
  }
  const PatchProjection projection{config.hidden, config.in_channels,
                                   config.temporal, config.patch};
  return patch_embedding_forward(grid, conv_weight.data(), conv_bias.data(),
                                 projection, out, error);
}

bool post_layernorm_forward(std::vector<float> *x, const WeightMap &weights,
                            const CogVitConfig &config, int seq,
                            std::string *error) {
  std::vector<float> weight;
  if (!load_tensor(weights,
                   std::string(kVisualPrefix) + "post_layernorm.weight",
                   {config.hidden}, &weight, error)) {
    return false;
  }
  rms_norm_rows(x->data(), seq, config.hidden, weight.data(), config.eps,
                x->data());
  return true;
}

// 2x2 stride-2 conv over the patch grid: the four tokens of a merge cell
// become one out_hidden vector per cell.
bool downsample_forward(const std::vector<float> &x, const WeightMap &weights,
                        const CogVitConfig &config, int cells,
                        std::vector<float> *out, std::string *error) {
  const int hidden = config.hidden;
  const int merge = config.merge;
  const int out_hidden = config.out_hidden;
  const std::string prefix = kVisualPrefix;
  std::vector<float> weight;
  std::vector<float> bias;
  if (!load_tensor(weights, prefix + "downsample.weight",
                   {out_hidden, hidden, merge, merge}, &weight, error) ||
      !load_tensor(weights, prefix + "downsample.bias", {out_hidden}, &bias,
                   error)) {
    return false;
  }

  const int cell_dim = hidden * merge * merge;
  std::vector<float> cell_input(static_cast<size_t>(cells) * cell_dim);
  for (int n = 0; n < cells; ++n) {
    for (int c = 0; c < hidden; ++c) {
      for (int ky = 0; ky < merge; ++ky) {
        for (int kx = 0; kx < merge; ++kx) {
          const int token = n * merge * merge + ky * merge + kx;
          cell_input[static_cast<size_t>(n) * cell_dim +
                     (static_cast<size_t>(c) * merge + ky) * merge + kx] =
              x[static_cast<size_t>(token) * hidden + c];
        }
      }
    }
  }
  out->assign(static_cast<size_t>(cells) * out_hidden, 0.0f);
  matmul_nt(cell_input.data(), weight.data(), cells, cell_dim, out_hidden, 1.0f,
            out->data());
  for (int n = 0; n < cells; ++n) {
    float *row = out->data() + static_cast<size_t>(n) * out_hidden;
    for (int o = 0; o < out_hidden; ++o) row[o] += bias[o];
  }
  return true;
}

// proj -> LayerNorm -> GELU -> SwiGLU.
bool merger_forward(const std::vector<float> &merged, const WeightMap &weights,
                    const CogVitConfig &config, int cells,
                    std::vector<float> *out, std::string *error) {
  const std::string prefix = std::string(kVisualPrefix) + "merger.";
  const int out_hidden = config.out_hidden;
  Linear proj;
  Linear gate;
  Linear up;
  Linear down;
  std::vector<float> norm_weight;
  std::vector<float> norm_bias;
  if (!proj.load(weights, prefix + "proj", out_hidden, out_hidden, false,
                 error) ||
      !load_tensor(weights, prefix + "post_projection_norm.weight",
                   {out_hidden}, &norm_weight, error) ||
      !load_tensor(weights, prefix + "post_projection_norm.bias", {out_hidden},
                   &norm_bias, error) ||
      !gate.load(weights, prefix + "gate_proj", out_hidden,
                 config.merger_hidden, false, error) ||
      !up.load(weights, prefix + "up_proj", out_hidden, config.merger_hidden,
               false, error) ||
      !down.load(weights, prefix + "down_proj", config.merger_hidden,
                 out_hidden, false, error)) {
    return false;
  }

  std::vector<float> input(merged.size());
  linear_forward(proj, merged.data(), cells, input.data());
  layer_norm_rows(input.data(), cells, out_hidden, norm_weight.data(),
                  norm_bias.data(), config.eps, input.data());
  for (float &value : input) value = gelu(value);

  const size_t span = static_cast<size_t>(cells) * config.merger_hidden;
  std::vector<float> gate_out(span);
  std::vector<float> up_out(span);
  linear_forward(gate, input.data(), cells, gate_out.data());
  linear_forward(up, input.data(), cells, up_out.data());
  for (size_t i = 0; i < span; ++i) {
    gate_out[i] = silu(gate_out[i]) * up_out[i];
  }

  out->assign(merged.size(), 0.0f);
  linear_forward(down, gate_out.data(), cells, out->data());
  return true;
}

bool validate_inputs(const CogVitConfig &config, const PatchGrid &grid,
                     std::string *error) {
  if (config.hidden <= 0 || config.layers < 0 || config.heads <= 0 ||
      config.head_dim <= 0 || config.merge <= 0 || config.in_channels <= 0 ||
      config.patch <= 0 || config.temporal <= 0 || config.intermediate <= 0 ||
      config.out_hidden <= 0 || config.merger_hidden <= 0) {
    return fail(error, "invalid CogVitConfig");
  }
  if (config.hidden != config.heads * config.head_dim) {
    return fail(error, "hidden must equal heads * head_dim");
  }
  if (config.head_dim != 2 * config.rope_dim) {
    return fail(error, "head_dim must equal 2 * rope_dim");
  }
  if (grid.grid_h <= 0 || grid.grid_w <= 0) {
    return fail(error, "patch grid has no tokens");
  }
  const int seq = grid.grid_h * grid.grid_w * config.merge * config.merge;
  const int sub = config.in_channels * config.patch * config.patch;
  if (grid.values.size() != static_cast<size_t>(seq) * sub) {
    return fail(error, "patch grid has " + std::to_string(grid.values.size()) +
                           " values, expected " + std::to_string(seq * sub));
  }
  return true;
}

}  // namespace

std::vector<float> vision_forward_cogvit(const PatchGrid &grid,
                                         const WeightMap &weights,
                                         const CogVitConfig &config,
                                         std::string *error) {
  if (error != nullptr) error->clear();
  if (!validate_inputs(config, grid, error)) return {};

  const int cells = grid.grid_h * grid.grid_w;
  const int seq = cells * config.merge * config.merge;

  std::vector<float> hidden_states;
  if (!patch_embed_forward(grid, weights, config, &hidden_states, error)) {
    return {};
  }

  std::vector<float> rope_cos;
  std::vector<float> rope_sin;
  build_rope(config, grid.grid_h, grid.grid_w, &rope_cos, &rope_sin);

  if (!run_blocks(&hidden_states, weights, config, seq, rope_cos, rope_sin,
                  error) ||
      !post_layernorm_forward(&hidden_states, weights, config, seq, error)) {
    return {};
  }

  std::vector<float> merged;
  if (!downsample_forward(hidden_states, weights, config, cells, &merged,
                          error)) {
    return {};
  }
  std::vector<float> output;
  if (!merger_forward(merged, weights, config, cells, &output, error)) {
    return {};
  }
  return output;
}

}  // namespace llm
