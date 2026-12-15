find_package(Python COMPONENTS Interpreter REQUIRED)

set(INFERRT_PYTHON_TEST_DIR "${CMAKE_SOURCE_DIR}/tests/python")

if(NOT TARGET inferrt_model_py)
    if(TARGET inferrt_image_py)
        add_test(NAME inferrt_python_cpu_classifier
            COMMAND ${Python_EXECUTABLE} -m pytest "${INFERRT_PYTHON_TEST_DIR}/test_classifier.py"
                --inferrt-build-dir=${CMAKE_BINARY_DIR} -k external_graph --inferrt-strict-skips -q)
        inferrt_apply_test_environment(inferrt_python_cpu_classifier)
    endif()
    if(TARGET inferrt_vision_py)
        add_test(NAME inferrt_python_vision
            COMMAND ${Python_EXECUTABLE} -m pytest "${INFERRT_PYTHON_TEST_DIR}/test_native_vision.py" -q)
        set_tests_properties(inferrt_python_vision PROPERTIES ENVIRONMENT "PYTHONPATH=$<TARGET_FILE_DIR:inferrt_vision_py>")
        inferrt_apply_test_environment(inferrt_python_vision)
    endif()
    return()
endif()

add_test(
    NAME ${PROJECT_NAME_LOWER}_python_api
    COMMAND ${Python_EXECUTABLE} -m pytest "${INFERRT_PYTHON_TEST_DIR}" -v --tb=short
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
)

set_tests_properties(${PROJECT_NAME_LOWER}_python_api PROPERTIES
    ENVIRONMENT "INFERRT_BUILD_DIR=${CMAKE_BINARY_DIR};PYTHONPATH=$<TARGET_FILE_DIR:inferrt_model_py>"
    LABELS "python;integration"
)

inferrt_apply_test_environment(${PROJECT_NAME_LOWER}_python_api)
