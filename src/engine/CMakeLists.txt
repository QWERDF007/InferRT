set(_engine_private inferrt_vision $<BUILD_INTERFACE:inferrt_json_internal>)
set(_engine_public opencv_core opencv_imgproc inferrt_core inferrt_util inferrt_model)
if(INFERRT_ENABLE_CUDA)
    list(APPEND _engine_private inferrt_cvcuda)
    list(APPEND _engine_public CUDA::cudart)
endif()

add_plugin_library(engine
    PRIVATE_LIBS
        ${_engine_private}
    PUBLIC_LIBS
        ${_engine_public}
)

if(INFERRT_ENABLE_CUDA)
    target_compile_definitions(inferrt_engine PUBLIC INFERRT_ENGINE_HAS_CUDA=1)
else()
    target_compile_definitions(inferrt_engine PUBLIC INFERRT_ENGINE_HAS_CUDA=0)
endif()
