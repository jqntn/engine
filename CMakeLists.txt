cmake_minimum_required(VERSION 4.2)

project(engine LANGUAGES CXX)

set(CMAKE_CXX_SCAN_FOR_MODULES OFF)

add_executable(engine src/main.cpp)
target_compile_features(engine PRIVATE cxx_std_20)
