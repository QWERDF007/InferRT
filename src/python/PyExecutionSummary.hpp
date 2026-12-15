#pragma once

#include <inferrt/core/ExecutionContract.hpp>
#include <pybind11/pybind11.h>

namespace irt::python {

inline pybind11::dict executionSummaryToDict(const irt::ExecutionSummary &summary)
{
    pybind11::dict out;
    out["model_name"]          = summary.model_name;
    out["runtime"]             = summary.runtime;
    out["device"]              = summary.device;
    out["requested_precision"] = summary.requested_precision;
    out["verified_precision"]  = summary.verified_precision;
    out["preprocess_backend"]  = summary.preprocess_backend;
    out["input_memory"]        = summary.input_memory;
    out["input_width"]         = summary.input_width;
    out["input_height"]        = summary.input_height;
    out["max_batch"]           = summary.max_batch;
    out["cache_identity"]      = summary.cache_identity;
    out["workspace_bytes"]     = summary.workspace_bytes ? pybind11::cast(*summary.workspace_bytes) : pybind11::none();
    return out;
}

} // namespace irt::python
