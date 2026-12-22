#pragma once

#include <string>
#include <vector>

#include "image/patch_embedding/patch_embedding.h"

namespace llm {

// Dimensions of the learned Conv3d patch-embed projection that follows
// patchify().
struct PatchProjection {
  int hidden = 0;       // output channels per token
  int in_channels = 0;  // channels in the patch grid
  int temporal = 1;     // temporal taps of the Conv3d kernel
  int patch = 0;        // patch side length used by patchify()
};

// Projects every patch token through the patch-embed conv. A still image
// repeats one frame across the temporal taps, so the Conv3d kernel is summed
// into a single patch x patch kernel before the projection.
//   weight: [hidden, in_channels, temporal, patch, patch], row-major
//   bias:   [hidden], or nullptr for no bias
//   out:    [seq, hidden], row-major, one row per patch token
// Returns false and sets *error when the grid and projection do not match.
bool patch_embedding_forward(const PatchGrid &grid, const float *weight,
                             const float *bias,
                             const PatchProjection &projection,
                             std::vector<float> *out, std::string *error);

}  // namespace llm
