#pragma once

#include <opencv2/core.hpp>
#include <pybind11/numpy.h>

#include <climits>
#include <vector>

namespace irt::python {
namespace py = pybind11;

// The local py::array owns the original view or its contiguous replacement until the GIL is reacquired.
inline cv::Mat imageView(py::array &a, bool copy)
{
    if (!a.dtype().is(py::dtype::of<uint8_t>()) || (a.ndim() != 2 && a.ndim() != 3) || a.shape(0) <= 0
        || a.shape(1) <= 0 || a.shape(0) > INT_MAX || a.shape(1) > INT_MAX)
        throw py::value_error("Expected a nonempty uint8 image [H,W] or [H,W,C]");
    auto channels = a.ndim() == 2 ? 1 : a.shape(2);
    if (channels != 1 && channels != 3 && channels != 4)
        throw py::value_error("Expected gray, BGR or BGRA");
    if (a.strides(0) < a.shape(1) * channels || a.strides(1) != channels || (a.ndim() == 3 && a.strides(2) != 1))
    {
        if (!copy)
            throw py::value_error("Image pixel stride requires a copy");
        a = py::array::ensure(a, py::array::c_style);
        if (!a)
            throw py::value_error("Cannot materialize image");
    }
    return {int(a.shape(0)), int(a.shape(1)), CV_8UC(int(channels)), const_cast<void *>(a.data()),
            size_t(a.strides(0))};
}

inline std::vector<cv::Mat> imageViews(std::vector<py::array> &images, bool copy)
{
    std::vector<cv::Mat> views;
    views.reserve(images.size());
    for (auto &image : images)
        views.push_back(imageView(image, copy));
    return views;
}
} // namespace irt::python
