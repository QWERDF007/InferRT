if(MSVC)
    set_source_files_properties(priv/GradientKernelAvx2.cpp
        PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
    set_source_files_properties(priv/GradientKernelAvx512.cpp
        PROPERTIES
            COMPILE_OPTIONS "/arch:AVX512")
else()
    set_source_files_properties(priv/GradientKernelAvx2.cpp
        PROPERTIES COMPILE_OPTIONS "-mavx2")
    set_source_files_properties(priv/GradientKernelAvx512.cpp
        PROPERTIES
            COMPILE_OPTIONS "-mavx512f;-mavx512bw")
endif()

add_plugin_library(vision
    PRIVATE_LIBS $<BUILD_INTERFACE:inferrt_json_internal>
    PUBLIC_LIBS inferrt_core opencv_core opencv_imgcodecs opencv_imgproc
)

install(FILES include/inferrt/vision.hpp DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/inferrt)
