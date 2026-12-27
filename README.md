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

## Upstream

Started from [16_ray_query](https://github.com/nvpro-samples/vk_raytracing_tutorial_KHR/tree/952a1a8e8b85f25781db7014d4d2bda124435e79/raytrace_tutorial/16_ray_query) in NVIDIA's `vk_raytracing_tutorial_KHR` at commit `952a1a8`:

| Here | Upstream |
|---|---|
| `common/` (keep unmodified) | `common/` |
| `shaders/` | `raytrace_tutorial/16_ray_query/shaders/` |
| `src/main.cpp` | `raytrace_tutorial/16_ray_query/16_ray_query.cpp` |
| `resources/` | `resources/` |

To update, replace `common/` with the newer version, port the changes you want to the other files, and update the commit above:

```sh
git clone -b v2 https://github.com/nvpro-samples/vk_raytracing_tutorial_KHR.git
git -C vk_raytracing_tutorial_KHR diff 952a1a8 -- common raytrace_tutorial/16_ray_query resources
```

These files are licensed under [Apache 2.0](LICENSE-Apache-2.0).

`resources/meet_mat.glb` is based on ["Meet MAT"](https://sketchfab.com/3d-models/meet-mat-6d467069570e48c99a5fd5e6db53561b) by [Adobe substance 3D](https://sketchfab.com/substance3D), licensed under [CC-BY-NC-4.0](http://creativecommons.org/licenses/by-nc/4.0/) (no commercial use).
