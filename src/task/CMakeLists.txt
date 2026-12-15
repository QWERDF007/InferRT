set(_task_sources FeatureStream.cpp)
set(_task_headers FeatureStream.hpp)
set(_task_public inferrt_core inferrt_util inferrt_model inferrt_engine inferrt_features)

if(TARGET inferrt_search)
    list(APPEND _task_sources Task.cpp TaskStream.cpp)
    list(APPEND _task_headers Task.hpp TaskStream.hpp)
    list(APPEND _task_public inferrt_search)
endif()

add_plugin_library(task
    SOURCES
        ${_task_sources}
    PUBLIC_HEADERS
        ${_task_headers}
    PUBLIC_LIBS
        ${_task_public}
)
