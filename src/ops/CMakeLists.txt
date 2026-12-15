if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|i[3-6]86|x86)$")
    if(MSVC)
        set_source_files_properties(priv/ClusteringDistanceAvx2.cpp
            PROPERTIES
                COMPILE_OPTIONS "/arch:AVX2"
                COMPILE_DEFINITIONS "INFERRT_OPS_SIMD_AVX2=1")
    else()
        set_source_files_properties(priv/ClusteringDistanceAvx2.cpp
            PROPERTIES
                COMPILE_OPTIONS "-mavx2;-ffp-contract=off"
                COMPILE_DEFINITIONS "INFERRT_OPS_SIMD_AVX2=1")
    endif()
endif()

add_plugin_library(ops
    PRIVATE_LIBS
        cpuinfo
    PUBLIC_LIBS
        inferrt_core
)
