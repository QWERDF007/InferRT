add_plugin_library(util
    PRIVATE_LIBS cpuinfo $<BUILD_INTERFACE:inferrt_json_internal> ${CMAKE_DL_LIBS}
    PUBLIC_LIBS inferrt_core
)

target_compile_definitions(inferrt_util PUBLIC $<$<CONFIG:Debug>:IRT_EXPOSE_CODE=1>)
