include("${CMAKE_CURRENT_LIST_DIR}/ConfigDependencyDefaults.cmake")

inferrt_dependency_resolve_path(
    _inferrt_cutlass_root _inferrt_cutlass_origin cutlass
    VARIABLES INFERRT_CUTLASS_ROOT CUTLASS_ROOT CUTLASS_DIR
    ENVIRONMENT_VARIABLES CUTLASS_ROOT CUTLASS_DIR
    PREFIX_PATHS "${CMAKE_SOURCE_DIR}/3rdparty/cutlass"
    REQUIRED_FILES include/cutlass/version.h
)

if(_inferrt_cutlass_root)
    inferrt_dependency_cache_set(
        INFERRT_CUTLASS_ROOT "${_inferrt_cutlass_root}" PATH
        "CUTLASS header-only root directory"
        INFERRT_DEPENDENCY_INFERRT_CUTLASS_ROOT "${_inferrt_cutlass_origin}")
else()
    if(NOT DEFINED INFERRT_CUTLASS_ROOT)
        set(INFERRT_CUTLASS_ROOT "" CACHE PATH "CUTLASS header-only root directory")
    endif()
endif()

set(_inferrt_roi_fp8_enabled OFF)
if(${PROJECT_NAME_UPPER}_ENABLE_CUDA
   AND ${PROJECT_NAME_UPPER}_BUILD_TENSORRT
   AND CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "12.8"
   AND INFERRT_CUTLASS_ROOT
   AND EXISTS "${INFERRT_CUTLASS_ROOT}/include/cutlass/version.h")
    set(_inferrt_roi_fp8_enabled ON)
endif()

inferrt_dependency_set_internal(
    INFERRT_ENABLE_ROI_FP8
    "${_inferrt_roi_fp8_enabled}"
    "Enable SM89+ CUTLASS ROI FP8 fused kernels"
)

if(INFERRT_ENABLE_ROI_FP8)
    if(NOT TARGET inferrt_cutlass_internal)
        add_library(inferrt_cutlass_internal INTERFACE)
        target_include_directories(inferrt_cutlass_internal SYSTEM INTERFACE
            "$<BUILD_INTERFACE:${INFERRT_CUTLASS_ROOT}/include>"
        )
    endif()

    set(_inferrt_fp8_arches)
    foreach(_arch IN LISTS CMAKE_CUDA_ARCHITECTURES)
        string(REGEX MATCH "^([0-9]+)" _arch_num "${_arch}")
        if(_arch_num AND _arch_num GREATER_EQUAL 89)
            list(APPEND _inferrt_fp8_arches "${_arch}")
        endif()
    endforeach()
    if(NOT _inferrt_fp8_arches)
        set(_inferrt_fp8_arches "89-real")
    endif()
    inferrt_dependency_set_internal(
        INFERRT_ROI_FP8_CUDA_ARCHITECTURES
        "${_inferrt_fp8_arches}"
        "CUDA architectures for SM89+ ROI FP8 fused kernels"
    )
    message(STATUS "ROI FP8 fused kernels enabled (CUTLASS: ${INFERRT_CUTLASS_ROOT}, arches: ${INFERRT_ROI_FP8_CUDA_ARCHITECTURES})")
else()
    message(STATUS "ROI FP8 fused kernels disabled (requires CUDA >= 12.8 and CUTLASS; found CUDA ${CMAKE_CUDA_COMPILER_VERSION}, CUTLASS='${INFERRT_CUTLASS_ROOT}')")
endif()

unset(_inferrt_cutlass_root)
unset(_inferrt_cutlass_origin)
unset(_inferrt_roi_fp8_enabled)
unset(_inferrt_fp8_arches)
unset(_arch)
unset(_arch_num)
