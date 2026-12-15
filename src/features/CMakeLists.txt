if(NOT INFERRT_BUILD_TENSORRT)
    add_plugin_library(features
        SOURCES FeatureConfig.cpp ImageFeatureEncoder.cpp RoiFeatureEncoder.cpp priv/ImageFeatureExtractor.cpp
                ImageCluster.cpp RoiCluster.cpp priv/ImageClusterImpl.cpp priv/RoiClusterImpl.cpp
        PUBLIC_HEADERS FeatureConfig.hpp ImageFeatureEncoder.hpp RoiFeatureEncoder.hpp RoiFeature.h RoiFeature.hpp
                       ImageCluster.h ImageCluster.hpp RoiCluster.h RoiCluster.hpp
        PRIVATE_INCS ${CMAKE_CURRENT_SOURCE_DIR}/../internal
        PRIVATE_LIBS inferrt_vision
        PUBLIC_LIBS opencv_core opencv_imgcodecs opencv_imgproc inferrt_core inferrt_util inferrt_model inferrt_ops)
    return()
endif()

if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|i[3-6]86|x86)$")
    if(MSVC)
        set_source_files_properties(priv/dino/DinoSimilarityAvx2.cpp
            PROPERTIES
                COMPILE_OPTIONS "/arch:AVX2"
                COMPILE_DEFINITIONS "INFERRT_DINO_SIMD_AVX2=1")
        set_source_files_properties(priv/patch/StageFrameAvx2.cpp
            PROPERTIES
                COMPILE_OPTIONS "/arch:AVX2"
                COMPILE_DEFINITIONS "INFERRT_PATCH_SIMD_AVX2=1")
    else()
        set_source_files_properties(priv/dino/DinoSimilarityAvx2.cpp
            PROPERTIES
                COMPILE_OPTIONS "-mavx2;-mfma"
                COMPILE_DEFINITIONS "INFERRT_DINO_SIMD_AVX2=1")
        set_source_files_properties(priv/patch/StageFrameAvx2.cpp
            PROPERTIES
                COMPILE_OPTIONS "-mavx2"
                COMPILE_DEFINITIONS "INFERRT_PATCH_SIMD_AVX2=1")
    endif()
endif()

set(_INFERRT_FEATURES_PRIVATE_LIBS
    inferrt_index_internal
    inferrt_vision
    $<BUILD_INTERFACE:inferrt_json_internal>
    inferrt_cvcuda
    CUDA::cublas
    CUDA::cublasLt
    TensorRT::TensorRT
)

if(INFERRT_ENABLE_ROI_FP8)
    add_library(inferrt_roi_fp8_blocks STATIC
        priv/patch/Fp8Block.cu
        priv/patch/Fp8Plugin.cpp
    )
    inferrt_apply_compile_options(inferrt_roi_fp8_blocks)
    set_target_properties(inferrt_roi_fp8_blocks PROPERTIES
        CUDA_ARCHITECTURES "${INFERRT_ROI_FP8_CUDA_ARCHITECTURES}"
        CUDA_SEPARABLE_COMPILATION OFF
    )
    target_compile_options(inferrt_roi_fp8_blocks PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
    )
    if(MSVC)
        target_compile_options(inferrt_roi_fp8_blocks PRIVATE
            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:__cplusplus>
        )
    endif()
    target_link_libraries(inferrt_roi_fp8_blocks PRIVATE
        inferrt_cutlass_internal
        TensorRT::TensorRT
        CUDA::cudart
        inferrt_core
    )
    list(APPEND _INFERRT_FEATURES_PRIVATE_LIBS $<BUILD_INTERFACE:inferrt_roi_fp8_blocks>)
endif()

add_plugin_library(features
    EXCLUDE_SOURCES
        priv/patch/Fp8Block.cu
        priv/patch/Fp8Plugin.cpp
        priv/patch/Fp8Stub.cpp
    PRIVATE_INCS
        ${CMAKE_CURRENT_SOURCE_DIR}/../internal

    PRIVATE_LIBS
        ${_INFERRT_FEATURES_PRIVATE_LIBS}

    PUBLIC_LIBS
        opencv_core opencv_imgcodecs opencv_imgproc
        CUDA::cudart

        inferrt_core
        inferrt_util
        inferrt_model
        inferrt_ops
)

if(INFERRT_ENABLE_ROI_FP8)
    target_compile_definitions(inferrt_features PRIVATE INFERRT_ENABLE_ROI_FP8=1)
else()
    target_sources(inferrt_features PRIVATE priv/patch/Fp8Stub.cpp)
    target_compile_definitions(inferrt_features PRIVATE INFERRT_ENABLE_ROI_FP8=0)
endif()
