# engine

Requires Visual Studio 2026 with the "Desktop development with C++" workload and the Vulkan SDK 1.4.341+. Everything else is fetched and built by CMake.

```sh
winget install KhronosGroup.VulkanSDK
```

Then, in a new x64 Native Tools Command Prompt for VS:

```sh
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
```
