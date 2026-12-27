/*
 * Copyright (c) 2023-2026, NVIDIA CORPORATION.  All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Modified from 16_ray_query.cpp (https://github.com/nvpro-samples/vk_raytracing_tutorial_KHR)
 */

// #define USE_NSIGHT_AFTERMATH

#define TINYGLTF_IMPLEMENTATION
#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_WRITE_IMPLEMENTATION
#define VMA_DYNAMIC_VULKAN_FUNCTIONS 1
#define VMA_IMPLEMENTATION
#define VMA_LEAK_LOG_FORMAT(format, ...)                                                                               \
  {                                                                                                                    \
    printf((format), __VA_ARGS__);                                                                                     \
    printf("\n");                                                                                                      \
  }

#include "shaders/shaderio.h"

#include "_autogen/sky_simple.slang.h"
#include "_autogen/tonemapper.slang.h"
#include "_autogen/ray_query.slang.h"

#include "third_party/vk_raytracing_tutorial_KHR/common/rt_base.hpp"
#undef TINYGLTF_IMPLEMENTATION

#include <GLFW/glfw3.h>
#include <nvapp/elem_logger.hpp>
#include <nvapp/elem_profiler.hpp>
#include <nvvk/profiler_vk.hpp>
#include <nvvkgltf/scene.hpp>
#include <nvvkgltf/scene_rtx.hpp>
#include <nvvkgltf/scene_vk.hpp>

class Rt16RayQuery : public RtBase
{
public:
  Rt16RayQuery(nvutils::ProfilerManager* profilerManager, const std::filesystem::path& modelFilename)
      : m_modelFilename(modelFilename)
      , m_profilerManager(profilerManager)
  {
    m_slangCapabilities = {"spvRayQueryKHR", "nonuniformqualifier"};
  }
  ~Rt16RayQuery() override = default;

  void onAttach(nvapp::Application* app) override
  {
    RtBase::onAttach(app);
    m_profilerTimeline = m_profilerManager->createTimeline({"graphics"});
    m_profilerGpuTimer.init(m_profilerTimeline, app->getDevice(), app->getPhysicalDevice(), app->getQueue(0).familyIndex, true);
  }

  void onDetach() override
  {
    RtBase::onDetach();
    m_profilerGpuTimer.deinit();
    m_profilerManager->destroyTimeline(m_profilerTimeline);
  }

  void onPreRender() override { m_profilerTimeline->frameAdvance(); }

  void postProcess(VkCommandBuffer cmd) override
  {
    auto timerSection = m_profilerGpuTimer.cmdFrameSection(cmd, "Tonemap");
    RtBase::postProcess(cmd);
  }

  void onUIRender() override
  {
    namespace PE = nvgui::PropertyEditor;
    bool changed = false;
    if(ImGui::Begin("Settings"))
    {
      ImGui::TextDisabled("%d FPS / %.3fms", static_cast<int>(ImGui::GetIO().Framerate), 1000.F / ImGui::GetIO().Framerate);
      const VkExtent2D& viewportSize = m_app->getViewportSize();
      ImGui::Text("Viewport Size: %d x %d", viewportSize.width, viewportSize.height);
      ImGui::SeparatorText("16 Ray Query");
      if(PE::begin())
      {
        PE::DragInt("Max Frames", (int*)&m_maxFrames, 1, 1, 1000);
        ImGui::TextDisabled("Max Frames: %d", m_pushValues.frame);
        changed = PE::SliderInt("Max Depth", (int*)&m_pushValues.maxDepth, 1, 10);
        changed |= PE::SliderInt("Samples", &m_pushValues.maxSamples, 1, 10);
        PE::end();
      }
    }
    ImGui::End();
    changed |= RtBase::renderUI();
    if(changed)
    {
      resetFrame();
    }
  }

  void sampleDestroy() override
  {
    m_sceneRtx.deinit();
    m_sceneVk.deinit();
  }

  static void addMesh(tinygltf::Model& model, const nvutils::PrimitiveMesh& mesh, const glm::mat4& transform, int material)
  {
    const auto vertices  = std::as_bytes(std::span(mesh.vertices));
    const auto triangles = std::as_bytes(std::span(mesh.triangles));

    tinygltf::Buffer& buffer = model.buffers.emplace_back();
    buffer.data.resize(vertices.size() + triangles.size());
    memcpy(buffer.data.data(), vertices.data(), vertices.size());
    memcpy(buffer.data.data() + vertices.size(), triangles.data(), triangles.size());

    auto addAccessor = [&](size_t offset, size_t end, size_t stride, size_t count, int componentType, int type) {
      tinygltf::BufferView& view = model.bufferViews.emplace_back();
      view.buffer                = static_cast<int>(model.buffers.size()) - 1;
      view.byteOffset            = offset;
      view.byteLength            = end - offset;
      view.byteStride            = stride;

      tinygltf::Accessor& accessor = model.accessors.emplace_back();
      accessor.bufferView          = static_cast<int>(model.bufferViews.size()) - 1;
      accessor.componentType       = componentType;
      accessor.count               = count;
      accessor.type                = type;
      return static_cast<int>(model.accessors.size()) - 1;
    };
    auto addAttribute = [&](size_t offset, int type) {
      return addAccessor(offset, vertices.size(), sizeof(nvutils::PrimitiveVertex), mesh.vertices.size(),
                         TINYGLTF_COMPONENT_TYPE_FLOAT, type);
    };

    tinygltf::Primitive primitive;
    primitive.mode                     = TINYGLTF_MODE_TRIANGLES;
    primitive.material                 = material;
    primitive.attributes["POSITION"]   = addAttribute(offsetof(nvutils::PrimitiveVertex, pos), TINYGLTF_TYPE_VEC3);
    primitive.attributes["NORMAL"]     = addAttribute(offsetof(nvutils::PrimitiveVertex, nrm), TINYGLTF_TYPE_VEC3);
    primitive.attributes["TEXCOORD_0"] = addAttribute(offsetof(nvutils::PrimitiveVertex, tex), TINYGLTF_TYPE_VEC2);
    primitive.indices                  = addAccessor(vertices.size(), buffer.data.size(), 0, mesh.triangles.size() * 3,
                                                     TINYGLTF_COMPONENT_TYPE_UNSIGNED_INT, TINYGLTF_TYPE_SCALAR);
    model.meshes.emplace_back().primitives.push_back(primitive);

    tinygltf::Node& node = model.nodes.emplace_back();
    node.mesh            = static_cast<int>(model.meshes.size()) - 1;
    node.matrix.assign(glm::value_ptr(transform), glm::value_ptr(transform) + 16);
    model.scenes[std::max(model.defaultScene, 0)].nodes.push_back(static_cast<int>(model.nodes.size()) - 1);
  }

  static void setMaterial(tinygltf::Material& material, const std::vector<double>& baseColor, double metallic, double roughness)
  {
    tinygltf::PbrMetallicRoughness& pbr = material.pbrMetallicRoughness;
    pbr.baseColorFactor                 = baseColor;
    pbr.metallicFactor                  = metallic;
    pbr.roughnessFactor                 = roughness;
  }

  static void sortLights(tinygltf::Model& model)
  {
    std::vector<tinygltf::Light> lights;
    for(int sceneNode : model.scenes[std::max(model.defaultScene, 0)].nodes)
    {
      tinygltf::utils::traverseSceneGraph(model, sceneNode, glm::mat4(1), nullptr, [&](int nodeID, const glm::mat4&) {
        lights.push_back(model.lights[model.nodes[nodeID].light]);
        model.nodes[nodeID].light = static_cast<int>(lights.size()) - 1;
        return false;
      });
    }
    model.lights = std::move(lights);
  }

  void createScene() override
  {
    SCOPED_TIMER(__FUNCTION__);

    if(!m_scene.load(nvutils::findFile(m_modelFilename, nvsamples::getResourcesDirs())))
    {
      m_scene.getModel() = {};
      m_scene.getModel().scenes.emplace_back();
    }
    tinygltf::Model model = std::move(m_scene.getModel());

    const int floorMaterial  = static_cast<int>(model.materials.size());
    const int sphereMaterial = floorMaterial + 1;
    model.materials.resize(model.materials.size() + 2);
    setMaterial(model.materials[floorMaterial], {0.8, 0.8, 0.8, 1.0}, 0.5, 0.05);
    setMaterial(model.materials[sphereMaterial], {0.8, 0.2, 0.2, 1.0}, 0.05, 0.95);

    addMesh(model, nvutils::createCube(), glm::scale(glm::mat4(1), glm::vec3(10.0f, 0.01f, 10.0f)), floorMaterial);
    addMesh(model, nvutils::createSphereUv(10, 10),
            glm::scale(glm::translate(glm::mat4(1), glm::vec3(1.5f, 0.5f, 0.0f)), glm::vec3(0.1f, 0.1f, 0.1f)), sphereMaterial);

    sortLights(model);
    m_scene.takeModel(std::move(model));
    m_sceneVk.init(&m_allocator, &m_samplerPool);

    VkCommandBuffer cmd = m_app->createTempCmdBuffer();
    m_sceneVk.create(cmd, m_stagingUploader, m_scene, false);
    m_textureCount = m_sceneVk.nbTextures();
    m_stagingUploader.cmdUploadAppended(cmd);
    m_app->submitAndWaitTempCmdBuffer(cmd);

    NVVK_CHECK(m_allocator.createBuffer(m_sceneResource.bSceneInfo, sizeof(shaderio::GltfSceneInfo),
                                        VK_BUFFER_USAGE_2_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_2_TRANSFER_DST_BIT));
    NVVK_DBG_NAME(m_sceneResource.bSceneInfo.buffer);

    m_cameraManip->setCamera(
        {{-1.8179423, 1.0988777, 2.4955902}, {0.15707326, 0.9963042, 0.089965165}, {0, 1, 0}, {60}, {0.01, 100}});
    m_sceneResource.sceneInfo.useSky =
        m_scene.getRenderLights().empty() ? shaderio::SkyType::ePhysicalSky : shaderio::SkyType::eNoSky;

    m_sceneResource.sceneInfo.punctualLights[0].position  = {2.0f, 4.0f, 4.0f};
    m_sceneResource.sceneInfo.punctualLights[0].direction = {.7f, 1.0f, 1.0f};
    m_sceneResource.sceneInfo.punctualLights[0].color     = {1.0f, 1.0f, 1.0f};
    m_sceneResource.sceneInfo.punctualLights[0].intensity = 50.0f;
    m_sceneResource.sceneInfo.punctualLights[0].type      = shaderio::GltfLightType::eSpot;
    m_sceneResource.sceneInfo.backgroundColor             = {0.03f, 0.03f, 0.03f};
  }

  void createBottomLevelAS() override
  {
    SCOPED_TIMER(__FUNCTION__);

    m_sceneRtx.init(&m_allocator);
    m_sceneRtx.createBottomLevelAccelerationStructure(m_scene, m_sceneVk, VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR);

    bool finished = false;
    while(!finished)
    {
      VkCommandBuffer cmd = m_app->createTempCmdBuffer();
      finished            = m_sceneRtx.cmdBuildBottomLevelAccelerationStructure(cmd);
      m_app->submitAndWaitTempCmdBuffer(cmd);
    }
  }

  void createTopLevelAS() override
  {
    SCOPED_TIMER(__FUNCTION__);

    VkCommandBuffer cmd = m_app->createTempCmdBuffer();
    m_sceneRtx.cmdCreateBuildTopLevelAccelerationStructure(cmd, m_stagingUploader, m_scene);
    m_app->submitAndWaitTempCmdBuffer(cmd);
    m_sceneRtx.destroyScratchBuffers();
  }

  void updateTextures() override
  {
    nvvk::WriteSetContainer write{};
    write.append(m_descPack.makeWrite(shaderio::BindingPoints::eTextures, 0, 0, m_textureCount), m_sceneVk.textures().data());
    vkUpdateDescriptorSets(m_app->getDevice(), write.size(), write.data(), 0, nullptr);
  }

  void createRayTracingPipeline() override
  {
    destroyRayTracingPipeline();

    VkShaderModuleCreateInfo shaderCode = compileSlangShader("ray_query.slang", ray_query_slang);

    const VkPushConstantRange pushConstant{VK_SHADER_STAGE_ALL, 0, sizeof(shaderio::TutoPushConstant)};

    std::array<VkDescriptorSetLayout, 2> layouts = {{m_descPack.getLayout(), m_rtDescPack.getLayout()}};
    VkPipelineLayoutCreateInfo           pipelineLayoutCreateInfo{
        .sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount         = uint32_t(layouts.size()),
        .pSetLayouts            = layouts.data(),
        .pushConstantRangeCount = 1,
        .pPushConstantRanges    = &pushConstant,
    };
    vkCreatePipelineLayout(m_app->getDevice(), &pipelineLayoutCreateInfo, nullptr, &m_rtPipelineLayout);
    NVVK_DBG_NAME(m_rtPipelineLayout);

    VkPipelineShaderStageCreateInfo shaderStage{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
        .pNext = &shaderCode,
        .stage = VK_SHADER_STAGE_COMPUTE_BIT,
        .pName = "main",
    };

    VkComputePipelineCreateInfo cpCreateInfo{
        .sType  = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage  = shaderStage,
        .layout = m_rtPipelineLayout,
    };

    NVVK_CHECK(vkCreateComputePipelines(m_app->getDevice(), {}, 1, &cpCreateInfo, nullptr, &m_rtPipeline));
    NVVK_DBG_NAME(m_rtPipeline);
  }

  void raytraceScene(VkCommandBuffer cmd) override
  {
    NVVK_DBG_SCOPE(cmd);
    auto timerSection = m_profilerGpuTimer.cmdFrameSection(cmd, "Ray Query");

    updateFrame();
    if(m_pushValues.frame >= m_maxFrames)
      return;

    const VkBindDescriptorSetsInfo bindDescriptorSetsInfo{.sType      = VK_STRUCTURE_TYPE_BIND_DESCRIPTOR_SETS_INFO,
                                                          .stageFlags = VK_SHADER_STAGE_ALL,
                                                          .layout     = m_rtPipelineLayout,
                                                          .firstSet   = 0,
                                                          .descriptorSetCount = 1,
                                                          .pDescriptorSets    = m_descPack.getSetPtr()};
    vkCmdBindDescriptorSets2(cmd, &bindDescriptorSetsInfo);

    nvvk::WriteSetContainer write{};
    write.append(m_rtDescPack.makeWrite(shaderio::BindingPoints::eTlas), m_sceneRtx.tlasAccel());
    write.append(m_rtDescPack.makeWrite(shaderio::BindingPoints::eOutImage), m_gBuffers.getColorImageView(eImgRendered),
                 VK_IMAGE_LAYOUT_GENERAL);
    vkCmdPushDescriptorSetKHR(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_rtPipelineLayout, 1, write.size(), write.data());

    m_pushValues.sceneInfoAddress          = (shaderio::GltfSceneInfo*)m_sceneResource.bSceneInfo.address;
    m_pushValues.metallicRoughnessOverride = m_metallicRoughnessOverride;
    m_pushValues.gltfScene                 = (shaderio::GltfScene*)m_sceneVk.sceneDesc().address;

    const VkPushConstantsInfo pushInfo{.sType      = VK_STRUCTURE_TYPE_PUSH_CONSTANTS_INFO,
                                       .layout     = m_rtPipelineLayout,
                                       .stageFlags = VK_SHADER_STAGE_ALL,
                                       .size       = sizeof(shaderio::TutoPushConstant),
                                       .pValues    = &m_pushValues};
    vkCmdPushConstants2(cmd, &pushInfo);

    const VkExtent2D& size = m_app->getViewportSize();
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_rtPipeline);
    vkCmdDispatch(cmd, (size.width + (WORKGROUP_SIZE - 1)) / WORKGROUP_SIZE,
                  (size.height + (WORKGROUP_SIZE - 1)) / WORKGROUP_SIZE, 1);

    nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
  }

  void resetFrame() { m_pushValues.frame = -1; }

  void updateFrame()
  {
    static glm::dmat4 refCamMatrix;
    static double     refFov{m_cameraManip->getFov()};

    const auto& m   = m_cameraManip->getViewMatrix();
    const auto  fov = m_cameraManip->getFov();

    if(refCamMatrix != m || refFov != fov)
    {
      resetFrame();
      refCamMatrix = m;
      refFov       = fov;
    }
    m_pushValues.frame = std::min(++m_pushValues.frame, m_maxFrames);
  }

  void onResize(VkCommandBuffer cmd, const VkExtent2D& size) override
  {
    resetFrame();
    RtBase::onResize(cmd, size);
  }

private:
  uint32_t m_maxFrames = 200;

  std::filesystem::path m_modelFilename;

  nvvkgltf::Scene    m_scene;
  nvvkgltf::SceneVk  m_sceneVk;
  nvvkgltf::SceneRtx m_sceneRtx;

  nvutils::ProfilerManager*  m_profilerManager{};
  nvutils::ProfilerTimeline* m_profilerTimeline{};
  nvvk::ProfilerGpuTimer     m_profilerGpuTimer;
};

int main(int argc, char** argv)
{
  nvapp::ApplicationCreateInfo appInfo{};
  nvutils::ProfilerManager     profilerManager;

  auto elementLogger = std::make_shared<nvapp::ElementLogger>(true);
  nvutils::Logger::getInstance().setLogCallback([&](nvutils::Logger::LogLevel logLevel, const std::string& text) {
    elementLogger->addLog(logLevel, "%s", text.c_str());
  });

  nvutils::ParameterParser   cli(nvutils::getExecutablePath().stem().string());
  nvutils::ParameterRegistry reg;
  reg.add({"headless", "Run in headless mode"}, &appInfo.headless, true);

  std::filesystem::path modelFilename = "meet_mat.glb";
  reg.add({"model", "glTF model to load"}, {".gltf", ".glb"}, &modelFilename);

  VkPhysicalDeviceShaderObjectFeaturesEXT shaderObjectFeatures{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_OBJECT_FEATURES_EXT};

  VkPhysicalDeviceAccelerationStructureFeaturesKHR accelFeature{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR};
  VkPhysicalDeviceRayTracingPipelineFeaturesKHR rtPipelineFeature{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR};
  VkPhysicalDeviceRayQueryFeaturesKHR rayqueryFeature{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR};
  VkPhysicalDeviceComputeShaderDerivativesFeaturesKHR computeDerivativesFeature{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_FEATURES_KHR};

  nvvk::ContextInitInfo vkSetup{
      .instanceExtensions = {VK_EXT_DEBUG_UTILS_EXTENSION_NAME},
      .deviceExtensions =
          {
              {VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME},
              {VK_EXT_SHADER_OBJECT_EXTENSION_NAME, &shaderObjectFeatures},
              {VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME, &accelFeature},
              {VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME, &rtPipelineFeature},
              {VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME},
              {VK_KHR_RAY_QUERY_EXTENSION_NAME, &rayqueryFeature},
              {VK_KHR_COMPUTE_SHADER_DERIVATIVES_EXTENSION_NAME, &computeDerivativesFeature},
          },
  };

  reg.add({"validation"}, &vkSetup.enableValidationLayers);
  reg.add({"verbose"}, &vkSetup.verbose);
  reg.add({"forcedevice"}, &vkSetup.forceGPU);
  cli.add(reg);
  cli.parse(argc, argv, true, std::filesystem::current_path());

  if(!appInfo.headless)
  {
    nvvk::addSurfaceExtensions(vkSetup.instanceExtensions, &vkSetup.deviceExtensions);
  }

  auto vkContext = RtBase::createVulkanContext(vkSetup);
  if(!vkContext)
  {
    return 1;
  }

  appInfo.name           = "engine";
  appInfo.windowSize     = {1280, 720};
  appInfo.instance       = vkContext->getInstance();
  appInfo.device         = vkContext->getDevice();
  appInfo.physicalDevice = vkContext->getPhysicalDevice();
  appInfo.queues         = vkContext->getQueueInfos();
  appInfo.dockSetup      = [](ImGuiID viewportID) {
    ImGuiID settingID = ImGui::DockBuilderSplitNode(viewportID, ImGuiDir_Right, 0.25F, nullptr, &viewportID);
    ImGui::DockBuilderDockWindow("Settings", settingID);

    ImGuiID loggerID = ImGui::DockBuilderSplitNode(viewportID, ImGuiDir_Down, 0.35F, nullptr, &viewportID);
    ImGui::DockBuilderDockWindow("Log", loggerID);
    ImGuiID profilerID = ImGui::DockBuilderSplitNode(loggerID, ImGuiDir_Right, 0.4F, nullptr, &loggerID);
    ImGui::DockBuilderDockWindow("Profiler", profilerID);
  };

  if(!appInfo.headless)
  {
    glfwInit();
    glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
  }

  nvapp::Application application;
  application.init(appInfo);

  if(!appInfo.headless)
  {
    glfwMaximizeWindow(application.getWindowHandle());
    glfwShowWindow(application.getWindowHandle());
  }

  auto tutorial    = std::make_shared<Rt16RayQuery>(&profilerManager, modelFilename);
  auto elemCamera  = std::make_shared<nvapp::ElementCamera>();
  auto windowTitle = std::make_shared<nvapp::ElementDefaultWindowTitle>();
  auto windowMenu  = std::make_shared<nvapp::ElementDefaultMenu>();
  auto camManip    = tutorial->getCameraManipulator();
  elemCamera->setCameraManipulator(camManip);

  application.addElement(windowMenu);
  application.addElement(windowTitle);
  application.addElement(elemCamera);
  application.addElement(tutorial);
  application.addElement(std::make_shared<nvapp::ElementProfiler>(&profilerManager));
  application.addElement(elementLogger);

  application.run();
  application.deinit();
  vkContext->deinit();

  return 0;
}
