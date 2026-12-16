set(_task_test_libs
    GTest::gtest_main
    inferrt_core
    inferrt_model
    inferrt_engine
    inferrt_features
    inferrt_task
)
if(TARGET inferrt_search)
    list(APPEND _task_test_libs inferrt_search)
endif()

add_inferrt_test(task
    PRIVATE_LIBS
        ${_task_test_libs}
)
target_compile_definitions(inferrt_test_task PRIVATE
    INFERRT_ENABLE_CUDA=$<BOOL:${INFERRT_ENABLE_CUDA}>
    INFERRT_BUILD_TENSORRT=$<BOOL:${INFERRT_BUILD_TENSORRT}>
    INFERRT_BUILD_ONNX=$<BOOL:${INFERRT_BUILD_ONNX}>
    INFERRT_BUILD_SEARCH=$<BOOL:${INFERRT_BUILD_SEARCH}>
)
target_include_directories(inferrt_test_task PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../src/task)
