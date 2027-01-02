cmake_minimum_required(VERSION 3.16)
project(threebody LANGUAGES C CXX)

include(CTest)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# Vendored, trimmed to what the build uses plus licenses: GLFW 3.6, Dear ImGui 1.93.2 WIP
# (glfw + opengl3 backends), ImPlot 1.2 WIP, stb_image 2.34, stb_image_write 1.19, stb_truetype 1.28,
# glad (GL 3.3 core).

# GLFW from the vendored sources; only the library, X11 only on Linux.
set(GLFW_BUILD_DOCS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(GLFW_INSTALL OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_WAYLAND OFF CACHE BOOL "" FORCE)
add_subdirectory(glfw EXCLUDE_FROM_ALL)

add_executable(threebody
    three_body_3d.cpp
    stb_impl.cpp
    glad/src/gl.c
    imgui/imgui.cpp
    imgui/imgui_draw.cpp
    imgui/imgui_tables.cpp
    imgui/imgui_widgets.cpp
    imgui/backends/imgui_impl_glfw.cpp
    imgui/backends/imgui_impl_opengl3.cpp
    implot/implot.cpp
    implot/implot_items.cpp
)
target_include_directories(threebody PRIVATE
    ${PROJECT_SOURCE_DIR} glad/include imgui imgui/backends implot stb)
target_link_libraries(threebody PRIVATE glfw)
# Shaders and fonts are read from the source tree, so the binary runs from anywhere.
# GL comes from glad and ImGui's own loader, so GLFW must not pull in the system GL headers.
target_compile_definitions(threebody PRIVATE APP_ROOT="${PROJECT_SOURCE_DIR}" GLFW_INCLUDE_NONE)

# The executable lands in build/bin on every platform and generator.
set_target_properties(threebody PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
foreach(config ${CMAKE_CONFIGURATION_TYPES})
    string(TOUPPER ${config} config)
    set_target_properties(threebody PROPERTIES RUNTIME_OUTPUT_DIRECTORY_${config} ${CMAKE_BINARY_DIR}/bin)
endforeach()

if(BUILD_TESTING)
    add_executable(collision_tests tests/collision_tests.cpp)
    target_include_directories(collision_tests PRIVATE ${PROJECT_SOURCE_DIR})
    add_test(NAME collision_tests COMMAND collision_tests)

    add_executable(hydrodynamics_tests tests/hydrodynamics_tests.cpp)
    target_include_directories(hydrodynamics_tests PRIVATE ${PROJECT_SOURCE_DIR})
    add_test(NAME hydrodynamics_tests COMMAND hydrodynamics_tests)

    add_executable(lighting_tests tests/lighting_tests.cpp)
    target_include_directories(lighting_tests PRIVATE ${PROJECT_SOURCE_DIR})
    add_test(NAME lighting_tests COMMAND lighting_tests)
endif()

# OpenMP parallelises the O(N^2) loops when the compiler has it; the program runs without.
if(MSVC)
    target_compile_options(threebody PRIVATE /utf-8 /W3)
    include(CheckCXXCompilerFlag)
    check_cxx_compiler_flag(/openmp:llvm HAS_OPENMP_LLVM)
    if(HAS_OPENMP_LLVM)
        target_compile_options(threebody PRIVATE /openmp:llvm)
    endif()
    set_property(DIRECTORY PROPERTY VS_STARTUP_PROJECT threebody)
else()
    target_compile_options(threebody PRIVATE -Wall -Wno-unknown-pragmas)
    # -Wextra only for our own code; the vendored sources stay as shipped.
    set_source_files_properties(three_body_3d.cpp PROPERTIES COMPILE_OPTIONS -Wextra)
    find_package(OpenMP COMPONENTS CXX)
    if(OpenMP_CXX_FOUND)
        target_link_libraries(threebody PRIVATE OpenMP::OpenMP_CXX)
    endif()
endif()
