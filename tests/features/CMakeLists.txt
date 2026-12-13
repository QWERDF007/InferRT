if(NOT TARGET ${PROJECT_NAME_LOWER}_features)
    message(STATUS "features module not available, skipping features tests")
    return()
endif()

if(MSVC)
    set_source_files_properties(${CMAKE_SOURCE_DIR}/src/features/priv/patch/StageFrameAvx2.cpp
        PROPERTIES
            COMPILE_OPTIONS "/arch:AVX2"
            COMPILE_DEFINITIONS "INFERRT_PATCH_SIMD_AVX2=1")
else()
    set_source_files_properties(${CMAKE_SOURCE_DIR}/src/features/priv/patch/StageFrameAvx2.cpp
        PROPERTIES
            COMPILE_OPTIONS "-mavx2"
            COMPILE_DEFINITIONS "INFERRT_PATCH_SIMD_AVX2=1")
endif()

add_inferrt_test(features
    PRIVATE_LIBS
        GTest::gtest_main
        GTest::gmock
        inferrt_core
        inferrt_features
        inferrt_index_internal
        inferrt_model
        TensorRT::TensorRT
        CUDA::cublas
        CUDA::cublasLt
        opencv_imgproc
        $<BUILD_INTERFACE:inferrt_json_internal>
)

target_include_directories(${PROJECT_NAME_LOWER}_test_features
    PRIVATE
        ${CMAKE_SOURCE_DIR}/src/features/priv
)

target_sources(${PROJECT_NAME_LOWER}_test_features
    PRIVATE
        ${CMAKE_SOURCE_DIR}/src/features/priv/dino/DinoFeatureCache.cpp
        ${CMAKE_SOURCE_DIR}/src/features/priv/dino/DinoIngest.cpp
        ${CMAKE_SOURCE_DIR}/src/features/priv/dino/DinoIndexStore.cpp
        ${CMAKE_SOURCE_DIR}/src/features/priv/dino/DinoStorageFormat.cpp
        ${CMAKE_SOURCE_DIR}/src/features/priv/dino/DinoSearchCache.cpp
        ${CMAKE_SOURCE_DIR}/src/features/priv/patch/Crop.cu
        ${CMAKE_SOURCE_DIR}/src/features/priv/patch/HalfEncoder.cu
        ${CMAKE_SOURCE_DIR}/src/features/priv/patch/PatchSearch.cu
        ${CMAKE_SOURCE_DIR}/src/features/priv/patch/StageFrame.cpp
        ${CMAKE_SOURCE_DIR}/src/features/priv/patch/StageFrameAvx2.cpp
)

if(INFERRT_ENABLE_ROI_FP8)
    target_compile_definitions(${PROJECT_NAME_LOWER}_test_features PRIVATE INFERRT_ENABLE_ROI_FP8=1)
else()
    target_compile_definitions(${PROJECT_NAME_LOWER}_test_features PRIVATE INFERRT_ENABLE_ROI_FP8=0)
endif()
