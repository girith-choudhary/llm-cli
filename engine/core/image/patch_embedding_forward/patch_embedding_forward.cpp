#include "image/patch_embedding_forward/patch_embedding_forward.h"

#include <cstddef>
#include <string>

#ifndef ACCELERATE_NEW_LAPACK
#define ACCELERATE_NEW_LAPACK
#endif
#include <Accelerate/Accelerate.h>

namespace llm {
namespace {

bool fail(std::string *error, const std::string &message) {
  if (error != nullptr) {
    *error = std::string("patch_embedding_forward: ") + message;
  }
  return false;
}

}  // namespace

bool patch_embedding_forward(const PatchGrid &grid, const float *weight,
                             const float *bias,
                             const PatchProjection &projection,
                             std::vector<float> *out, std::string *error) {
  if (projection.hidden <= 0 || projection.in_channels <= 0 ||
      projection.temporal <= 0 || projection.patch <= 0) {
    return fail(error, "invalid PatchProjection");
  }
  if (weight == nullptr || out == nullptr) {
    return fail(error, "missing weight or output buffer");
  }

  const int hidden = projection.hidden;
  const int patch = projection.patch;
  const int sub = projection.in_channels * patch * patch;
  if (grid.values.empty() || grid.values.size() % sub != 0) {
    return fail(error, "patch grid has " +
                           std::to_string(grid.values.size()) +
                           " values, expected a multiple of " +
                           std::to_string(sub));
  }
  const int seq = static_cast<int>(grid.values.size() / sub);

  // Still images repeat the frame across the temporal taps, so folding them
  // into one patch x patch kernel matches the Conv3d over the repeated clip.
  const int patch_elems = patch * patch;
  const size_t per_channel =
      static_cast<size_t>(projection.temporal) * patch_elems;
  std::vector<float> folded(static_cast<size_t>(hidden) * sub);
  for (int o = 0; o < hidden; ++o) {
    for (int c = 0; c < projection.in_channels; ++c) {
      const size_t channel =
          static_cast<size_t>(o) * projection.in_channels + c;
      const float *source = weight + channel * per_channel;
      float *dest = folded.data() + channel * patch_elems;
      for (int i = 0; i < patch_elems; ++i) {
        float sum = 0.0f;
        for (int t = 0; t < projection.temporal; ++t) {
          sum += source[static_cast<size_t>(t) * patch_elems + i];
        }
        dest[i] = sum;
      }
    }
  }

  // out[seq, hidden] = grid[seq, sub] * folded[hidden, sub]^T
  out->assign(static_cast<size_t>(seq) * hidden, 0.0f);
  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, seq, hidden, sub, 1.0f,
              grid.values.data(), sub, folded.data(), sub, 0.0f, out->data(),
              hidden);
  if (bias != nullptr) {
    for (int t = 0; t < seq; ++t) {
      float *row = out->data() + static_cast<size_t>(t) * hidden;
      for (int o = 0; o < hidden; ++o) row[o] += bias[o];
    }
  }
  return true;
}

}  // namespace llm
