add_inferrt_test(search
    PRIVATE_LIBS GTest::gtest_main inferrt_search $<BUILD_INTERFACE:inferrt_faiss_internal>
)
target_include_directories(inferrt_test_search PRIVATE ${CMAKE_SOURCE_DIR}/src/search/priv)
