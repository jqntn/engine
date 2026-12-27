cmake_minimum_required(VERSION 4.1)

project(engine LANGUAGES C CXX)

option(NVPRO2_ENABLE_nvgl "" OFF)
option(NVPRO2_ENABLE_nvgpu_monitor "" OFF)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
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

add_subdirectory(third_party/vk_raytracing_tutorial_KHR/common)

set(SOURCE_FILES
  src/main.cpp
)

set(SHADER_FILES
  ${CMAKE_SOURCE_DIR}/shaders/ray_query.slang
  ${NVSHADERS_DIR}/nvshaders/sky_simple.slang
  ${NVSHADERS_DIR}/nvshaders/tonemapper.slang
)

compile_slang("${SHADER_FILES}" "${CMAKE_BINARY_DIR}/_autogen"
  HEADERS_VAR SHADER_HEADERS
  OPTIMIZATION_LEVEL 0
  DEBUG_LEVEL 2
  CAPABILITIES spvGroupNonUniformBallot spvGroupNonUniformArithmetic spvGroupNonUniform spvRayQueryKHR nonuniformqualifier
  EXTRA_FLAGS "-I${NVSHADERS_DIR}" "-I${CMAKE_SOURCE_DIR}"
)

add_executable(engine ${SOURCE_FILES} ${SHADER_FILES} ${SHADER_HEADERS})
set_target_properties(engine PROPERTIES OUTPUT_NAME pathtracer)
set_property(DIRECTORY PROPERTY VS_STARTUP_PROJECT engine)
target_include_directories(engine PRIVATE ${CMAKE_SOURCE_DIR}/third_party/vk_raytracing_tutorial_KHR ${CMAKE_BINARY_DIR})
target_link_libraries(engine PRIVATE
  nvpro2::nvapp
  nvpro2::nvgui
  nvpro2::nvslang
  nvpro2::nvutils
  nvpro2::nvvk
  nvpro2::nvvkgltf
  nvpro2::nvshaders_host
  nvpro2::nvaftermath
  vk_raytracing_tutorial_common
  stb
)
add_project_definitions(engine)
copy_to_runtime_and_install(engine
  FILES ${Slang_GLSLANG}
  DIRECTORIES ${CMAKE_SOURCE_DIR}/resources ${NVSHADERS_DIR}/nvshaders
  LOCAL_DIRS ${CMAKE_SOURCE_DIR}/shaders
  AUTO
)
install(DIRECTORY third_party/vk_raytracing_tutorial_KHR/common/shaders DESTINATION third_party/vk_raytracing_tutorial_KHR/common)
install(FILES third_party/vk_raytracing_tutorial_KHR/common/io_gltf.h DESTINATION third_party/vk_raytracing_tutorial_KHR/common)

install(FILES LICENSE LICENSE-Apache-2.0 DESTINATION .)
install(DIRECTORY ${nvpro_core2_SOURCE_DIR}/PACKAGE-LICENSES DESTINATION .)
install(FILES ${Slang_ROOT}/LICENSE DESTINATION PACKAGE-LICENSES RENAME Slang-LICENSE)
install(FILES ${nvpro_core2_SOURCE_DIR}/third_party/NVTX/LICENSE.txt DESTINATION PACKAGE-LICENSES RENAME NVTX-LICENSE.txt)
