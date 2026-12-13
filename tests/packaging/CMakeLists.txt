if(TARGET inferrt_index_internal)
    add_executable(inferrt_generation_probe GenerationRecovery.cpp)
    inferrt_apply_compile_options(inferrt_generation_probe)
    target_link_libraries(inferrt_generation_probe PRIVATE inferrt_index_internal inferrt_core)
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        target_sources(inferrt_generation_probe PRIVATE GenerationSync.cpp)
        target_link_options(inferrt_generation_probe PRIVATE "LINKER:--wrap=fsync")
        target_compile_definitions(inferrt_generation_probe PRIVATE INFERRT_TEST_SYNC)
    endif()
    add_test(NAME inferrt_test_generation_recovery
        COMMAND "${CMAKE_COMMAND}" "-DPROBE=$<TARGET_FILE:inferrt_generation_probe>"
                "-DSYNC_TEST=$<PLATFORM_ID:Linux>"
                -P "${CMAKE_CURRENT_SOURCE_DIR}/generation_recovery.cmake")
    set_tests_properties(inferrt_test_generation_recovery PROPERTIES LABELS integration TIMEOUT 90)
    inferrt_apply_test_environment(inferrt_test_generation_recovery)
endif()

if(TARGET inferrt_model AND NOT INFERRT_BUILD_TENSORRT)
    add_executable(inferrt_test_graph component_consumer/graph.cpp)
    inferrt_apply_compile_options(inferrt_test_graph)
    target_link_libraries(inferrt_test_graph PRIVATE InferRT::model)
    add_test(NAME inferrt_test_graph COMMAND inferrt_test_graph)
    inferrt_apply_test_environment(inferrt_test_graph)
    if(TARGET inferrt_features)
        add_executable(inferrt_test_cpu_features component_consumer/cpu_search.cpp)
        inferrt_apply_compile_options(inferrt_test_cpu_features)
        target_link_libraries(inferrt_test_cpu_features PRIVATE InferRT::features)
        if(TARGET inferrt_search)
            target_link_libraries(inferrt_test_cpu_features PRIVATE InferRT::search)
            target_compile_definitions(inferrt_test_cpu_features PRIVATE INFERRT_COMPONENT_search)
            add_test(NAME inferrt_search_recovery
                COMMAND "${CMAKE_COMMAND}" "-DPROBE=$<TARGET_FILE:inferrt_test_cpu_features>"
                        -P "${CMAKE_CURRENT_SOURCE_DIR}/search_recovery.cmake")
            set_tests_properties(inferrt_search_recovery PROPERTIES LABELS integration TIMEOUT 90)
            inferrt_apply_test_environment(inferrt_search_recovery)
        endif()
        add_test(NAME inferrt_test_cpu_features COMMAND inferrt_test_cpu_features)
        inferrt_apply_test_environment(inferrt_test_cpu_features)
    endif()
endif()

set(_inferrt_relocation_args
    "-DINFERRT_SOURCE_DIR=${CMAKE_SOURCE_DIR}"
    "-DINFERRT_BUILD_DIR=${CMAKE_BINARY_DIR}"
    "-DINFERRT_TEST_ROOT=${CMAKE_CURRENT_BINARY_DIR}/relocation"
    "-DINFERRT_BUILD_SEARCH=${INFERRT_BUILD_SEARCH}"
    "-DINFERRT_BUILD_ONNX=${INFERRT_BUILD_ONNX}"
    "-DINFERRT_BUILD_OPENVINO=${INFERRT_BUILD_OPENVINO}"
    "-DINFERRT_ENABLE_OPENCV=${INFERRT_ENABLE_OPENCV}"
    "-DINFERRT_ENABLE_CUDA=${${PROJECT_NAME_UPPER}_ENABLE_CUDA}"
    "-DINFERRT_BUILD_TENSORRT=${${PROJECT_NAME_UPPER}_BUILD_TENSORRT}"
)

# Full installs resolve their external dependencies again from the consumer
# process. Forward explicitly selected roots so the test exercises the same
# dependency graph as the build rather than relying on a stale cache.
foreach(_inferrt_dependency_var IN ITEMS
        CUDAToolkit_ROOT
        TRT_ROOT
        TensorRT_ROOT
        ONNXRUNTIME_ROOT
        ONNXRuntime_ROOT
        INFERRT_OPENVINO_ROOT
        OpenVINO_DIR
        Faiss_HOME
        Faiss_ROOT
        MKL_ROOT
        OpenCV_DIR)
    if(DEFINED ${_inferrt_dependency_var} AND NOT "${${_inferrt_dependency_var}}" STREQUAL "")
        list(APPEND _inferrt_relocation_args
             "-D${_inferrt_dependency_var}=${${_inferrt_dependency_var}}")
    endif()
endforeach()

add_test(
    NAME inferrt_package_relocation
    COMMAND "${CMAKE_COMMAND}" ${_inferrt_relocation_args}
        -P "${CMAKE_CURRENT_SOURCE_DIR}/verify_relocation.cmake"
)
set_tests_properties(inferrt_package_relocation PROPERTIES LABELS "packaging;integration")
