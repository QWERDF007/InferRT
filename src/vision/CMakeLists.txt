if(MSVC)
    set_source_files_properties(priv/ShapeTemplateMatcherFastImpl.cpp
        PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
    set_source_files_properties(priv/ShapeTemplateMatcherAvx512Impl.cpp
        PROPERTIES
            COMPILE_OPTIONS "/arch:AVX512"
            COMPILE_DEFINITIONS "INFERRT_SHAPE_TEMPLATE_AVX512_ENABLED=1")
else()
    set_source_files_properties(priv/ShapeTemplateMatcherFastImpl.cpp
        PROPERTIES COMPILE_OPTIONS "-mavx2")
    set_source_files_properties(priv/ShapeTemplateMatcherAvx512Impl.cpp
        PROPERTIES
            COMPILE_OPTIONS "-mavx512f;-mavx512bw"
            COMPILE_DEFINITIONS "INFERRT_SHAPE_TEMPLATE_AVX512_ENABLED=1")
endif()

add_plugin_library(vision
    PRIVATE_LIBS $<BUILD_INTERFACE:inferrt_json_internal>
    PUBLIC_LIBS inferrt_core opencv_core opencv_imgcodecs opencv_imgproc
)
