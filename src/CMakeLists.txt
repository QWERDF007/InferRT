add_library(inferrt_json_internal INTERFACE)
target_include_directories(inferrt_json_internal INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../3rdparty/rapidjson/include>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/internal>
)

add_subdirectory(core)
add_subdirectory(util)
add_subdirectory(ops)
if(INFERRT_ENABLE_OPENCV)
    add_subdirectory(vision)
endif()
if(${PROJECT_NAME_UPPER}_ENABLE_CUDA)
    add_subdirectory(cvcuda)
endif()
if(${PROJECT_NAME_UPPER}_ENABLE_CUDA AND ${PROJECT_NAME_UPPER}_BUILD_TENSORRT)
    add_subdirectory(model)
    add_subdirectory(engine)
    add_subdirectory(features)
    if(INFERRT_BUILD_SEARCH)
        add_subdirectory(search)
    endif()
endif()
if(${PROJECT_NAME_UPPER}_BUILD_PYTHON AND ${PROJECT_NAME_UPPER}_ENABLE_CUDA
   AND ${PROJECT_NAME_UPPER}_BUILD_TENSORRT)
    add_subdirectory(python)
endif()
