cmake_minimum_required(VERSION 4.1)

project(engine LANGUAGES C CXX)

option(NVPRO2_ENABLE_nvgl "" OFF)
option(NVPRO2_ENABLE_nvgpu_monitor "" OFF)

set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")

include(FetchContent)
FetchContent_Declare(nvpro_core2
  URL https://github.com/nvpro-samples/nvpro_core2/archive/ae972e7d7d18aa6bfa1955ba2b72266f0147edbe.tar.gz
  URL_HASH SHA256=eac0d687e3305348c3dba23c8dec79b9a66624ed0be7c2c5837f0bf5e07b051e
  SOURCE_SUBDIR cmake
)
FetchContent_MakeAvailable(nvpro_core2)
set(NVPRO_CORE2_OUTPUT_DIR ${CMAKE_BINARY_DIR})
set(NVPRO_CORE2_DOWNLOAD_DIR ${CMAKE_BINARY_DIR}/_downloaded_resources)
include(${nvpro_core2_SOURCE_DIR}/cmake/Setup.cmake)

set(SOURCE_FILES
  src/main.cpp
)

add_executable(engine ${SOURCE_FILES})
set_property(DIRECTORY PROPERTY VS_STARTUP_PROJECT engine)
target_link_libraries(engine PRIVATE nvpro2::nvapp)
add_project_definitions(engine)
copy_to_runtime_and_install(engine AUTO)
