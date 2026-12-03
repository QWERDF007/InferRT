add_inferrt_test(util
    PRIVATE_LIBS
        GTest::gtest_main
        GTest::gmock
        inferrt_core
        inferrt_util
)

if(INFERRT_ENABLE_CUDA)
    target_link_libraries(inferrt_test_util PRIVATE CUDA::cudart)
    target_compile_definitions(inferrt_test_util PRIVATE INFERRT_UTIL_TEST_HAS_CUDA)
endif()
