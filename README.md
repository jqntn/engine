# engine

![Screenshot](docs/screenshot.jpg)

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

- [nvpro_core2](https://github.com/nvpro-samples/nvpro_core2)
- [16_ray_query](https://github.com/nvpro-samples/vk_raytracing_tutorial_KHR/tree/v2/raytrace_tutorial/16_ray_query)
- [gltf_raytrace](https://github.com/nvpro-samples/vk_mini_samples/tree/main/samples/gltf_raytrace)
- [vk_gltf_renderer](https://github.com/nvpro-samples/vk_gltf_renderer)
- [RTXPT](https://github.com/NVIDIA-RTX/RTXPT)
