add_inferrt_test(vision PRIVATE_LIBS GTest::gtest_main inferrt_vision $<BUILD_INTERFACE:inferrt_json_internal>)
target_include_directories(inferrt_test_vision PRIVATE ${PROJECT_SOURCE_DIR}/src/vision/priv)
