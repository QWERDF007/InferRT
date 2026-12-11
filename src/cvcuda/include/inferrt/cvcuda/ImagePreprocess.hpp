#pragma once

#include <cuda_runtime_api.h>
#include <inferrt/core/PreprocessSpec.hpp>
#include <inferrt/cvcuda/Export.h>

namespace irt::cvcuda {

/** A borrowed U8 interleaved device image. data points at the first pixel of the ROI. */
struct DeviceImageView
{
    const uint8_t *data;
    int            width, height;
    size_t         step_bytes;
};

/** Maximum scratch for this source extent. The caller owns it until the stream finishes. */
[[nodiscard]] INFERRT_CVCUDA_API size_t imagePreprocessWorkspaceBytes(const PreprocessSpec &spec, int width, int height,
                                                                      bool placed_view = false);

/** Submit a CHW float image to the caller's stream. Source, destination and workspace must not overlap.
 */
INFERRT_CVCUDA_API void preprocessImage(DeviceImageView src, const PreprocessSpec &spec, float *dst,
                                        size_t dst_elements, void *workspace, size_t workspace_bytes,
                                        cudaStream_t stream);

/** Render a resized source ROI into an explicitly placed canvas for semantic feature views.
 * The destination outside content is zero. Optional device mask is in canvas coordinates. */
INFERRT_CVCUDA_API void preprocessView(DeviceImageView src, const PreprocessSpec &spec, int left, int top,
                                       int content_width, int content_height, const float *mask, float background_keep,
                                       float *dst, size_t dst_elements, void *workspace, size_t workspace_bytes,
                                       cudaStream_t stream);

} // namespace irt::cvcuda
