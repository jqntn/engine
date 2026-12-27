# engine

Requires Visual Studio 2026 with the "Desktop development with C++" workload and the Vulkan SDK 1.4.341+.

```sh
winget install KhronosGroup.VulkanSDK
```

Then, in a new x64 Native Tools Command Prompt for VS:

```sh
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

To package a standalone copy in `build/_install`:

```sh
cmake --install build
```

## References

- [16_ray_query](https://github.com/nvpro-samples/vk_raytracing_tutorial_KHR/tree/v2/raytrace_tutorial/16_ray_query): starting point of the engine
- [gltf_raytrace](https://github.com/nvpro-samples/vk_mini_samples/tree/main/samples/gltf_raytrace): textures
- [vk_gltf_renderer](https://github.com/nvpro-samples/vk_gltf_renderer): ray offset and tangents
- [nvpro_core2](https://github.com/nvpro-samples/nvpro_core2): framework, glTF loading and materials
- [RTXPT](https://github.com/NVIDIA-RTX/RTXPT): path tracing reference
