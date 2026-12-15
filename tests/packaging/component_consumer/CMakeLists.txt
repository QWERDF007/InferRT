cmake_minimum_required(VERSION 3.20)

if(INFERRT_PLAIN_FEATURES)
    set(_consumer_component features)
elseif(NOT DEFINED INFERRT_COMPONENT OR INFERRT_COMPONENT STREQUAL "")
    message(FATAL_ERROR "INFERRT_COMPONENT must be provided")
else()
    set(_consumer_component "${INFERRT_COMPONENT}")
endif()

project(InferRTComponentConsumer LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(_consumer_component MATCHES "^(core|util|ops|vision)$")
    set(CMAKE_DISABLE_FIND_PACKAGE_CUDAToolkit TRUE)
    set(CMAKE_DISABLE_FIND_PACKAGE_TensorRT TRUE)
    set(CMAKE_DISABLE_FIND_PACKAGE_Faiss TRUE)
endif()
if(_consumer_component MATCHES "^(core|util|ops)$")
    set(CMAKE_DISABLE_FIND_PACKAGE_OpenCV TRUE)
endif()

if(INFERRT_PLAIN_FEATURES)
    find_package(InferRT CONFIG REQUIRED COMPONENTS features)
else()
    find_package(InferRT CONFIG REQUIRED COMPONENTS "${_consumer_component}")
endif()

if(INFERRT_BUILD_TENSORRT AND _consumer_component MATCHES "^(engine|features|search|task)$" AND NOT TARGET InferRT::cvcuda)
    message(FATAL_ERROR "${_consumer_component} must bring in the cvcuda component")
endif()

if(_consumer_component STREQUAL "model" AND TARGET InferRT::vision)
    message(FATAL_ERROR "A model-only consumer should not import the private vision target")
endif()

if(NOT INFERRT_BUILD_TENSORRT AND _consumer_component MATCHES "^(model|engine|features|search|task)$")
    if(TARGET InferRT::cvcuda)
        message(FATAL_ERROR "External graph consumers should not import cvcuda")
    endif()
    if(_consumer_component STREQUAL model)
        add_executable(inferrt_component_consumer graph.cpp)
    elseif(_consumer_component MATCHES "^(engine|task)$")
        add_executable(inferrt_component_consumer main.cpp)
    else()
        add_executable(inferrt_component_consumer cpu_search.cpp)
    endif()
    target_compile_definitions(inferrt_component_consumer PRIVATE
        INFERRT_ENABLE_CUDA=$<BOOL:${INFERRT_ENABLE_CUDA}>
        INFERRT_BUILD_ONNX=$<BOOL:${INFERRT_BUILD_ONNX}>
        INFERRT_BUILD_OPENVINO=$<BOOL:${INFERRT_BUILD_OPENVINO}>
        INFERRT_BUILD_SEARCH=$<BOOL:${INFERRT_BUILD_SEARCH}>)
else()
    add_executable(inferrt_component_consumer main.cpp)
    target_compile_definitions(inferrt_component_consumer PRIVATE
        INFERRT_BUILD_SEARCH=$<BOOL:${INFERRT_BUILD_SEARCH}>)
endif()
target_link_libraries(inferrt_component_consumer PRIVATE InferRT::${_consumer_component})
string(MAKE_C_IDENTIFIER "${_consumer_component}" _component_id)
target_compile_definitions(inferrt_component_consumer PRIVATE
    INFERRT_COMPONENT_NAME="${_consumer_component}"
    INFERRT_COMPONENT_${_component_id})
