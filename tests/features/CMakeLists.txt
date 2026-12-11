if(NOT TARGET ${PROJECT_NAME_LOWER}_features)
    message(STATUS "features module not available, skipping features tests")
    return()
endif()

add_inferrt_test(features
    PRIVATE_LIBS
        GTest::gtest_main
        GTest::gmock
        inferrt_core
        inferrt_features
        inferrt_model
        TensorRT::TensorRT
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
)
