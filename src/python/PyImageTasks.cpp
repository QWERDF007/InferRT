#include "PyImageTasks.hpp"
#include <inferrt/core/Exception.hpp>

PYBIND11_MODULE(inferrt_image_py, m)
{
    irt::python::bindBackendFlags(m);
    pybind11::register_local_exception<irt::Exception>(m, "InferRTError");
#if INFERRT_PYTHON_HAS_ENGINE
    irt::python::bindEngineStreamTypes(m);
#endif
    irt::python::bindImageTasks(m);
    extern void bindEncoder(pybind11::module_ &);
    extern void bindRoiEncoder(pybind11::module_ &);
    bindEncoder(m);
    bindRoiEncoder(m);
}
