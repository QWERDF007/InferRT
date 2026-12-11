# miniz 3.1.2 release archive SHA-256: f0446d863f9c19926ad9483c523fdc42e42b8d4a6a431d27e09d49c79a140d9a
add_library(inferrt_miniz_internal OBJECT ../../3rdparty/miniz/miniz.c)
target_compile_definitions(inferrt_miniz_internal PUBLIC MINIZ_NO_STDIO MINIZ_NO_TIME MINIZ_NO_ZLIB_APIS MINIZ_NO_DEFLATE_APIS)
set_target_properties(inferrt_miniz_internal PROPERTIES POSITION_INDEPENDENT_CODE ON C_VISIBILITY_PRESET hidden)
target_include_directories(inferrt_miniz_internal SYSTEM PUBLIC "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../../3rdparty/miniz>")

install(FILES ../../3rdparty/miniz/LICENSE DESTINATION "${CMAKE_INSTALL_DATADIR}/licenses/InferRT" RENAME miniz-LICENSE)

set(_INFERRT_MODEL_PUBLIC_LIBS
    opencv_core opencv_imgproc
    CUDA::cudart
    inferrt_core
    inferrt_util
)
set(_INFERRT_MODEL_PRIVATE_LIBS
    inferrt_vision
    inferrt_cvcuda
    TensorRT::TensorRT
    inferrt_miniz_internal
    inferrt_json_internal
)
set(_INFERRT_MODEL_EXCLUDE_SOURCES)

if(${PROJECT_NAME_UPPER}_BUILD_ONNX)
    list(APPEND _INFERRT_MODEL_PRIVATE_LIBS ONNXRuntime::ONNXRuntime)
else()
    list(APPEND _INFERRT_MODEL_EXCLUDE_SOURCES priv/ONNXRuntimeBackend.cpp)
endif()

if(${PROJECT_NAME_UPPER}_BUILD_OPENVINO)
    list(APPEND _INFERRT_MODEL_PRIVATE_LIBS openvino::runtime)
else()
    list(APPEND _INFERRT_MODEL_EXCLUDE_SOURCES priv/OpenVINOBackend.cpp)
endif()

add_plugin_library(model
    EXCLUDE_SOURCES ${_INFERRT_MODEL_EXCLUDE_SOURCES}
    PRIVATE_INCS ${CMAKE_CURRENT_SOURCE_DIR}/../internal
    PUBLIC_LIBS ${_INFERRT_MODEL_PUBLIC_LIBS}
    PRIVATE_LIBS ${_INFERRT_MODEL_PRIVATE_LIBS}
)

# 确保 OpenVINO 前端与 CPU/GPU 插件在 inferrt_model 之前完成构建，避免链接时缺少对应产物。
if(${PROJECT_NAME_UPPER}_BUILD_OPENVINO)
    foreach(_ov_target
            openvino_onnx_frontend
            openvino_ir_frontend
            openvino_intel_cpu_plugin
            openvino_intel_gpu_plugin)
        if(TARGET ${_ov_target})
            add_dependencies(inferrt_model ${_ov_target})
        endif()
    endforeach()
endif()
