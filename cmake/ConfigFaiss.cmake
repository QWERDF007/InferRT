include("${CMAKE_CURRENT_LIST_DIR}/ConfigDependencyDefaults.cmake")

set(Faiss_VERSION "1.7.4" CACHE STRING "Faiss version")

# Only build targets consume Faiss; the installed SDK owns its runtime dependency.
add_library(inferrt_faiss_internal INTERFACE)
find_package(Faiss CONFIG QUIET)
find_package(faiss CONFIG QUIET)
foreach(_faiss_target IN ITEMS Faiss::faiss faiss::faiss faiss)
    if(TARGET ${_faiss_target})
        target_link_libraries(inferrt_faiss_internal INTERFACE ${_faiss_target})
        set(Faiss_LIBS ${_faiss_target})
        set(Faiss_FOUND TRUE)
        return()
    endif()
endforeach()

inferrt_dependency_resolve_path(
    _faiss_resolved_root _faiss_resolved_origin faiss
    VARIABLES Faiss_HOME Faiss_ROOT
    ENVIRONMENT_VARIABLES Faiss_HOME Faiss_ROOT FAISS_ROOT
    PREFIX_PATHS ${CMAKE_PREFIX_PATH}
    REQUIRED_FILES include/faiss/Index.h
)
if(_faiss_resolved_root)
    inferrt_dependency_cache_set(
        Faiss_HOME "${_faiss_resolved_root}" PATH
        "Faiss installation directory"
        INFERRT_DEPENDENCY_FAISS_HOME "${_faiss_resolved_origin}")
endif()

if(DEFINED Faiss_HOME)
    set(Faiss_LIBRARY_DIR "${Faiss_HOME}/lib")
    set(Faiss_INCLUDE_DIRS "${Faiss_HOME}/include")
endif()

inferrt_dependency_resolve_path(
    _inferrt_mkl_root _inferrt_mkl_origin faiss-mkl-runtime
    VARIABLES MKL_ROOT MKLROOT
    ENVIRONMENT_VARIABLES MKL_ROOT MKLROOT
)
if(_inferrt_mkl_root)
    inferrt_dependency_cache_set(
        MKL_ROOT "${_inferrt_mkl_root}" PATH
        "Intel MKL installation root"
        INFERRT_DEPENDENCY_MKL_ROOT "${_inferrt_mkl_origin}")
endif()

if(DEFINED MKL_ROOT)
    set(MKL_LIBRARY_DIR "${MKL_ROOT}/lib")
endif()

unset(_inferrt_mkl_root)
unset(_inferrt_mkl_origin)
unset(_faiss_resolved_root)
unset(_faiss_resolved_origin)

find_library(Faiss_LIB_RELEASE faiss HINTS ${Faiss_LIBRARY_DIR} PATH_SUFFIXES lib lib64)
find_library(Faiss_LIB_DEBUG faissd HINTS ${Faiss_LIBRARY_DIR} PATH_SUFFIXES lib lib64)

set(Faiss_DEPENDENCY_LIBS)
if (UNIX AND DEFINED MKL_LIBRARY_DIR)
    find_library(MKL_INTEL_LP64_LIB mkl_intel_lp64 HINTS ${MKL_LIBRARY_DIR})
    find_library(MKL_GNU_THREAD_LIB mkl_gnu_thread HINTS ${MKL_LIBRARY_DIR})
    find_library(MKL_CORE_LIB mkl_core HINTS ${MKL_LIBRARY_DIR})

    foreach(_Faiss_DEPENDENCY_LIB IN ITEMS MKL_INTEL_LP64_LIB MKL_GNU_THREAD_LIB MKL_CORE_LIB)
        if(${_Faiss_DEPENDENCY_LIB})
            list(APPEND Faiss_DEPENDENCY_LIBS ${${_Faiss_DEPENDENCY_LIB}})
        endif()
    endforeach()
endif()

set(Faiss_LIBS)
if(Faiss_LIB_RELEASE AND Faiss_LIB_DEBUG)
    list(APPEND Faiss_LIBS debug ${Faiss_LIB_DEBUG} optimized ${Faiss_LIB_RELEASE} ${Faiss_DEPENDENCY_LIBS})
elseif(Faiss_LIB_RELEASE)
    list(APPEND Faiss_LIBS ${Faiss_LIB_RELEASE} ${Faiss_DEPENDENCY_LIBS})
elseif(Faiss_LIB_DEBUG)
    list(APPEND Faiss_LIBS ${Faiss_LIB_DEBUG} ${Faiss_DEPENDENCY_LIBS})
endif()

if(NOT Faiss_LIBS OR NOT Faiss_INCLUDE_DIRS)
    message(FATAL_ERROR
            "Faiss is required by InferRT::search but was not found. "
            "Install Faiss and add its prefix to CMAKE_PREFIX_PATH, or set Faiss_HOME.")
endif()
target_include_directories(inferrt_faiss_internal SYSTEM INTERFACE "${Faiss_INCLUDE_DIRS}")
target_link_libraries(inferrt_faiss_internal INTERFACE ${Faiss_LIBS})
set(Faiss_FOUND TRUE)
