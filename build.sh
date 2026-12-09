#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

g++ -std=c++17 -O2 -fopenmp \
    three_body_3d.cpp \
    stb_impl.cpp \
    imgui/imgui.cpp \
    imgui/imgui_draw.cpp \
    imgui/imgui_tables.cpp \
    imgui/imgui_widgets.cpp \
    imgui/backends/imgui_impl_glfw.cpp \
    imgui/backends/imgui_impl_opengl3.cpp \
    implot/implot.cpp \
    implot/implot_items.cpp \
    -I. -Iimgui -Iimgui/backends -Iimplot -Istb \
    $(pkg-config --cflags --libs glfw3 glew) \
    -lGL -o threebody

echo "Build successful!"

