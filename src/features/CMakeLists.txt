if(MSVC)
    set_source_files_properties(priv/dino/DinoSimilarityAvx2.cpp
        PROPERTIES
            COMPILE_OPTIONS "/arch:AVX2"
            COMPILE_DEFINITIONS "INFERRT_DINO_SIMD_AVX2=1")
else()
    set_source_files_properties(priv/dino/DinoSimilarityAvx2.cpp
        PROPERTIES
            COMPILE_OPTIONS "-mavx2"
            COMPILE_DEFINITIONS "INFERRT_DINO_SIMD_AVX2=1")
endif()

add_plugin_library(features
    PRIVATE_INCS
        ${CMAKE_CURRENT_SOURCE_DIR}/../internal

    PRIVATE_LIBS
        inferrt_vision
        $<BUILD_INTERFACE:inferrt_json_internal>
        inferrt_cvcuda
        CUDA::cublas
        TensorRT::TensorRT

    PUBLIC_LIBS
        opencv_core opencv_imgcodecs opencv_imgproc
        CUDA::cudart

        inferrt_core
        inferrt_util
        inferrt_model
        inferrt_ops
)
