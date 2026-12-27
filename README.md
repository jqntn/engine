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
