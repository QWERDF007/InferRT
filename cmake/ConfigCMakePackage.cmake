include(CMakePackageConfigHelpers)

if(NOT DEFINED INFERRT_INSTALL_CMAKEDIR)
    set(INFERRT_INSTALL_CMAKEDIR "lib/cmake/${PROJECT_NAME}" CACHE STRING "InferRT CMake package install directory")
endif()

get_property(_INFERRT_PACKAGE_COMPONENTS GLOBAL PROPERTY INFERRT_PACKAGE_COMPONENTS)
set(_inventory "{}")
foreach(_inferrt_component IN LISTS _INFERRT_PACKAGE_COMPONENTS)
    # A null entry denotes the whole public header tree of this component.
    get_target_property(_subset inferrt_${_inferrt_component} INFERRT_HEADER_SUBSET)
    if(_subset)
        list(JOIN _subset "\",\"" _names)
        string(JSON _inventory SET "${_inventory}" "${_inferrt_component}" "[\"${_names}\"]")
    else()
        string(JSON _inventory SET "${_inventory}" "${_inferrt_component}" null)
    endif()
    install(EXPORT "${PROJECT_NAME}_${_inferrt_component}Targets"
        FILE "${PROJECT_NAME}_${_inferrt_component}Targets.cmake"
        NAMESPACE ${PROJECT_NAME}::
        DESTINATION "${INFERRT_INSTALL_CMAKEDIR}"
    )
endforeach()

file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/components.json" "${_inventory}\n")
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/components.json" DESTINATION "${CMAKE_INSTALL_DATADIR}/InferRT")

configure_package_config_file(
    "${CMAKE_CURRENT_LIST_DIR}/${PROJECT_NAME}Config.cmake.in"
    "${CMAKE_CURRENT_BINARY_DIR}/${PROJECT_NAME}Config.cmake"
    INSTALL_DESTINATION "${INFERRT_INSTALL_CMAKEDIR}"
)

write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/${PROJECT_NAME}ConfigVersion.cmake"
    VERSION "${PROJECT_VERSION}"
    COMPATIBILITY SameMajorVersion
)

set(_INFERRT_PACKAGE_CONFIG_FILES
    "${CMAKE_CURRENT_BINARY_DIR}/${PROJECT_NAME}Config.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/${PROJECT_NAME}ConfigVersion.cmake"
)

install(FILES ${_INFERRT_PACKAGE_CONFIG_FILES} DESTINATION "${INFERRT_INSTALL_CMAKEDIR}")

unset(_inferrt_component)
unset(_INFERRT_PACKAGE_COMPONENTS)
