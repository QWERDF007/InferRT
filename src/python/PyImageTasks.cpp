#include "PyImageTasks.hpp"
#include <inferrt/core/Exception.hpp>

PYBIND11_MODULE(inferrt_image_py, m)
{
    pybind11::register_local_exception<irt::Exception>(m, "InferRTError");
    irt::python::bindImageTasks(m);
    extern void bindEncoder(pybind11::module_ &);
    extern void bindRoiEncoder(pybind11::module_ &);
    bindEncoder(m);
    bindRoiEncoder(m);
}
