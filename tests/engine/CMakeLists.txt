set(_engine_test_libs
    inferrt_vision
    GTest::gtest_main
    GTest::gmock
    inferrt_core
    inferrt_engine
)
set(_engine_test_excludes)
if(INFERRT_BUILD_TENSORRT AND INFERRT_ENABLE_CUDA)
    list(APPEND _engine_test_libs TensorRT::TensorRT)
else()
    list(APPEND _engine_test_excludes
        TestEngine.cpp
        TestEngineGpu.cpp
        TestEngineRuntimeFactory.cpp
        TestEngineSampleConfig.cpp
    )
endif()

add_inferrt_test(engine
    EXCLUDE_SOURCES
        ${_engine_test_excludes}
    PRIVATE_LIBS
        ${_engine_test_libs}
)
target_compile_definitions(inferrt_test_engine PRIVATE
    INFERRT_ENABLE_CUDA=$<BOOL:${INFERRT_ENABLE_CUDA}>
    INFERRT_BUILD_TENSORRT=$<BOOL:${INFERRT_BUILD_TENSORRT}>
)
