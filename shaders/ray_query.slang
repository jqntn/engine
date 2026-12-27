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
 */

// Adapted from https://github.com/nvpro-samples/vk_raytracing_tutorial_KHR/blob/952a1a8/raytrace_tutorial/16_ray_query/shaders/ray_query.slang

// Monte Carlo Path Tracer using Vulkan Ray Query Extension
//
// This shader implements a physically-based Monte Carlo path tracer using the Vulkan
// ray query extension. Unlike traditional ray tracing pipelines that use dedicated
// ray generation, closest hit, and miss shaders, this implementation uses inline
// ray tracing within a compute shader for greater flexibility and control.
//
// Key Features:
// - Unidirectional path tracing with importance sampling
// - Full glTF BSDF (nvshaders/bsdf_functions.h.slang)
// - Next Event Estimation (NEE) with Multiple Importance Sampling (MIS)
// - Multiple light types (directional, point, spot) with proper attenuation
// - Procedural sky system with sun/atmosphere simulation
// - Russian roulette path termination for unbiased rendering
// - Temporal accumulation for progressive refinement
// - Firefly clamping to reduce noise artifacts
//
// Path Tracing Loop (same structure as vk_gltf_renderer/gltf_pathtrace.slang):
//   1. Trace ray -> hit surface or environment
//   2. NEE: evaluate BSDF toward light, accumulate contribution (shadow test later)
//   3. BSDF sample: pick next bounce direction, update throughput
//   4. Shadow ray: add direct light only if unoccluded
//   5. Russian roulette: probabilistically terminate long paths
//
// Performance Optimizations:
// - Inline ray queries avoid shader binding table overhead
// - Early path termination using Russian roulette (after RR_MIN_DEPTH bounces)
// - Shadow rays use RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH
// - Efficient random number generation using xxhash
//
// Mathematical Foundation:
// This implementation follows the rendering equation:
// L_o(p,ω_o) = L_e(p,ω_o) + ∫ f_r(p,ω_i,ω_o) L_i(p,ω_i) (n·ω_i) dω_i
//
// Where Monte Carlo integration is used to approximate the integral over
// the hemisphere of incoming light directions.

// Tutorial headers (scene, geometry)
#include "third_party/vk_raytracing_tutorial_KHR/common/shaders/ray_common.h.slang"  // generatePrimaryRay (pulls INFINITE via nvshaders/constants)
#include "third_party/vk_raytracing_tutorial_KHR/common/shaders/gltf_accessor.h.slang"

// nvpro_core2 utilities kept minimal on purpose
#include "nvshaders/bsdf_functions.h.slang"  // bsdfEvaluateAll, bsdfSample
#include "nvshaders/gltf_vertex_access.h.slang"
#include "nvshaders/light_contrib.h.slang"  // singleLightContribution
#include "nvshaders/pbr_material_eval.h.slang"
#include "nvshaders/random.h.slang"         // rand(), xxhash32
#include "nvshaders/sky_functions.h.slang"  // evalSimpleSky, evalPhysicalSky, samplePhysicalSky, samplePhysicalSkyPDF

#include "ray_offset.h.slang"
#include "shaderio.h"

// clang-format off
// Push constants containing scene information, camera data, and material overrides
 [[vk::push_constant]]                           ConstantBuffer<TutoPushConstant> pushConst;
// Texture array for material textures (albedo, normal maps, etc.)
 [[vk::binding(BindingPoints::eTextures, 0)]]    Sampler2D textures[];
// Top-level acceleration structure containing the scene geometry hierarchy
 [[vk::binding(BindingPoints::eTlas, 1)]]        RaytracingAccelerationStructure topLevelAS;
// Output image where the final rendered result will be stored
 [[vk::binding(BindingPoints::eOutImage, 1)]]    RWTexture2D<float4> outImage;
// clang-format on


// Maximum luminance per path sample; higher values reduce fireflies but may bias bright highlights
#define FIREFLY_CLAMP_THRESHOLD 10.0f

//-----------------------------------------------------------------------
// PATH TRACING TUNING CONSTANTS
//-----------------------------------------------------------------------
// Russian roulette is only applied after RR_MIN_DEPTH surface bounces so that
// short paths (direct view + one bounce) are never randomly killed.
static const int   RR_MIN_DEPTH   = 3;       // Minimum bounces before Russian roulette
static const float RR_PCONT_FLOOR = 0.001f;  // Added to max(throughput) for continuation probability
static const float RR_PCONT_CAP   = 0.95f;   // Cap on continuation probability

//-----------------------------------------------------------------------
// DIRECT LIGHT SAMPLE - Input to Next Event Estimation (NEE)
//-----------------------------------------------------------------------
// Bundles everything needed to connect a surface hit to a punctual light source.
// This mirrors vk_gltf_renderer/pathtrace_functions.h.slang::DirectLight.
//
// - direction:        unit vector from the shading point toward the light (ω_i)
// - radianceOverPdf:  light radiance L_i already divided by the light-sampling PDF
//                     (for a directional/sun light, this is simply color * intensity)
// - distance:         ray parameter to the light (INFINITE for directional lights)
struct DirectLight
{
  float3 direction;        // Direction from surface point to the light
  float3 radianceOverPdf;  // Radiance over PDF (Li / pdf_light)
  float  distance;         // Distance to the light (INFINITE for directional)
  float  pdf;
};

//-----------------------------------------------------------------------
// MATERIAL SETUP - Build PbrMaterial from glTF factors and textures
//-----------------------------------------------------------------------
// Uses the full glTF BSDF in bsdf_functions.h.slang.
PbrMaterial pbrMaterialFromGltf(GltfShadeMaterial material, HitState hit, bool isInside, float metallicOverride, float roughnessOverride)
{
  // Adapted from https://github.com/nvpro-samples/vk_mini_samples/blob/c78df0c/samples/gltf_raytrace/shaders/gltf_pathtrace.slang#L391-L392
  MeshState   mesh   = MeshState(hit.nrm, hit.tangent, hit.bitangent, hit.geonrm, hit.uv, isInside);
  PbrMaterial pbrMat = evaluateMaterial(material, mesh, textures, pushConst.gltfScene.textureInfos);
  // Apply material overrides from push constants (for debugging/experimentation)
  if(metallicOverride >= 0.0)
    pbrMat.metallic = metallicOverride;
  if(roughnessOverride >= 0.0)
  {
    // From https://github.com/nvpro-samples/nvpro_core2/blob/ae972e7/nvshaders/pbr_material_eval.h.slang#L243-L244
    float roughness  = max(roughnessOverride, MICROFACET_MIN_ROUGHNESS);
    pbrMat.roughness = float2(roughness * roughness);
  }
  return pbrMat;
}

// Adapted from https://github.com/nvpro-samples/nvpro_core2/blob/ae972e7/nvshaders/sky_functions.h.slang#L554-L617
SkySamplingResult sampleSky(SkyPhysicalParameters sky, float2 randVal)
{
  sky.sunDirection         = sky.sunDirection.xzy;
  sky.yIsUp                = 0;
  SkySamplingResult result = samplePhysicalSky(sky, randVal);
  result.direction         = result.direction.xzy;
  return result;
}

float sampleSkyPDF(SkyPhysicalParameters sky, float3 direction)
{
  sky.sunDirection = sky.sunDirection.xzy;
  float pdf        = samplePhysicalSkyPDF(sky, direction.xzy);
  return direction.y < 0.0F ? pdf - (1.0F - physicalSkySunProbability(sky)) * 0.5F * M_1_PI : pdf;
}

// Adapted from https://github.com/nvpro-samples/vk_gltf_renderer/blob/67dc673/shaders/pathtrace_functions.h.slang#L471-L480
float computeEnvHitMisWeight(float lastSamplePdf, float envPdf)
{
  if(lastSamplePdf == DIRAC)
    return 1.0f;

  return lastSamplePdf / (lastSamplePdf + envPdf);
}

//-----------------------------------------------------------------------
// LIGHT SAMPLING - Prepare direct light for NEE at a shading point
//-----------------------------------------------------------------------
// Uses nvshaders/light_contrib.h.slang::singleLightContribution() for attenuation
// and soft shadows, then packs the result into DirectLight.
void sampleDirectLight(GltfSceneInfo* sceneInfo, float3 worldPos, inout uint seed, out DirectLight directLight)
{
  // Adapted from https://github.com/nvpro-samples/vk_gltf_renderer/blob/67dc673/shaders/pathtrace_functions.h.slang#L409-L414
  if(sceneInfo.useSky == SkyType::ePhysicalSky)
  {
    SkySamplingResult skySample = sampleSky(sceneInfo.skyPhysicalParam, float2(rand(seed), rand(seed)));
    directLight.direction       = skySample.direction;
    directLight.radianceOverPdf = skySample.radiance / skySample.pdf;
    directLight.distance        = INFINITE;
    directLight.pdf             = skySample.pdf;
    return;
  }

  GltfPunctual punctual = sceneInfo.punctualLights[0];

  GltfLight light  = {};
  light.type       = LightType::eLightTypeDirectional;
  light.position   = punctual.position;
  light.direction  = -normalize(punctual.direction);  // GltfPunctual points toward the light, GltfLight away from it
  light.color      = punctual.color;
  light.intensity  = punctual.intensity;
  light.radius     = pushConst.lightRadius;
  light.outerAngle = punctual.coneAngle;
  if(punctual.type == GltfLightType::ePoint)
    light.type = LightType::eLightTypePoint;
  else if(punctual.type == GltfLightType::eSpot)
    light.type = LightType::eLightTypeSpot;
  else
    light.angularSizeOrInvRange = pushConst.lightAngularSize;

  // Pick one of the glTF lights if the scene has any
  float     selectionPdf = 1.0F;
  const int numPunctual  = pushConst.gltfScene.numLights;
  if(sceneInfo.useSky == SkyType::eNoSky && numPunctual > 0)
  {
    int lightIndex  = min(int(rand(seed) * numPunctual), numPunctual - 1);
    light           = pushConst.gltfScene.lights[lightIndex];
    light.direction = normalize(light.direction);
    selectionPdf    = 1.0F / numPunctual;
  }

  // Sky override: replace punctual light with sun parameters
  if(sceneInfo.useSky == SkyType::eSimpleSky)
  {
    light.type                  = LightType::eLightTypeDirectional;
    light.direction             = -normalize(sceneInfo.skySimpleParam.sunDirection);
    light.color                 = sceneInfo.skySimpleParam.sunColor;
    light.intensity             = sceneInfo.skySimpleParam.sunIntensity;
    light.angularSizeOrInvRange = sceneInfo.skySimpleParam.angularSizeOfLight;
  }

  // Adapted from https://github.com/nvpro-samples/vk_gltf_renderer/blob/7d31471/shaders/pathtrace_functions.h.slang#L838-L851
  LightContrib contrib  = singleLightContribution(light, worldPos, -light.direction, float2(rand(seed), rand(seed)));
  directLight.direction = -contrib.incidentVector;
  directLight.distance  = contrib.distance;
  directLight.radianceOverPdf = contrib.intensity / selectionPdf;
  directLight.pdf             = DIRAC;
}

// Hit state information - processed intersection data ready for shading
struct HitState
{
  float3 pos            = float3(0);  // World-space hit position
  float3 nrm            = float3(0);  // Shading normal (interpolated and transformed)
  float3 geonrm         = float3(0);  // Geometric normal (face normal, for back-face detection)
  float3 shadowPos      = float3(0);  // Shadow position
  float  offsetDistance = 0.0;
  float2 uv[2];
  float4 color     = float4(1);
  float3 tangent   = float3(0);
  float3 bitangent = float3(0);
};

// Ray payload structure - carries intersection data through ray queries
// Unlike traditional RT pipelines, ray queries return this data directly
struct HitPayload
{
  float    hitT          = INFINITE;  // Distance to intersection (INFINITE if no hit)
  int      instanceIndex = -1;        // Index of hit instance in the scene
  HitState hit           = {};        // Hit state information
};


//-----------------------------------------------------------------------
// GEOMETRY PROCESSING - Convert ray intersection to shading data
//-----------------------------------------------------------------------
// Return hit position, normal and geometric normal in world space
// This function transforms object-space intersection data to world-space shading data
HitState getHitState(const GltfRenderPrimitive mesh, float2 barycentricCoords, float4x3 worldToObject4x3, float4x3 objectToWorld4x3, int triID, float3 worldRayDirection)
{
  HitState hit;

  // Convert built-in barycentric coordinates to full barycentric coordinates
  // Built-in provides (u,v) where u+v+w=1, so w = 1-u-v
  const float3 barycentrics =
      float3(1.0 - barycentricCoords.x - barycentricCoords.y, barycentricCoords.x, barycentricCoords.y);


  // Get triangle vertex indices
  int3 indices = getTriangleIndices(mesh, triID);

  // Interpolate vertex positions and transform to world space
  float3 pos0   = getVertexPosition(mesh, indices.x);
  float3 pos1   = getVertexPosition(mesh, indices.y);
  float3 pos2   = getVertexPosition(mesh, indices.z);
  float3 posObj = interpolateBarycentric(pos0, pos1, pos2, barycentrics);
  hit.pos       = float3(mul(float4(posObj, 1.0), objectToWorld4x3));


  // Calculate geometric normal from triangle edges (face normal)
  // Adapted from https://github.com/nvpro-samples/vk_gltf_renderer/blob/7d31471/shaders/get_hit.h.slang#L101-L103
  float3 geonrmObj = normalize(cross(pos1 - pos0, pos2 - pos0));
  hit.geonrm       = normalize(mul(worldToObject4x3, geonrmObj).xyz);

  // Interpolate vertex normals and transform to world space
  // Note: normals are transformed using the inverse-transpose matrix
  // Adapted from https://github.com/nvpro-samples/vk_gltf_renderer/blob/7d31471/shaders/get_hit.h.slang#L128-L140
  float3 nrm0 = geonrmObj;
  float3 nrm1 = geonrmObj;
  float3 nrm2 = geonrmObj;
  if(hasVertexNormal(mesh))
  {
    nrm0 = getVertexNormal(mesh, indices.x);
    nrm1 = getVertexNormal(mesh, indices.y);
    nrm2 = getVertexNormal(mesh, indices.z);
  }
  float3 nrmObj = normalize(interpolateBarycentric(nrm0, nrm1, nrm2, barycentrics));
  hit.nrm       = normalize(mul(worldToObject4x3, nrmObj).xyz);

  // TexCoord
  // From https://github.com/nvpro-samples/vk_mini_samples/blob/c78df0c/samples/gltf_raytrace/shaders/gltf_pathtrace.slang#L155-L156
  hit.uv[0] = getInterpolatedVertexTexCoord0(mesh, indices, barycentrics);
  hit.uv[1] = getInterpolatedVertexTexCoord1(mesh, indices, barycentrics);

  // Color
  // From https://github.com/nvpro-samples/vk_mini_samples/blob/c78df0c/samples/gltf_raytrace/shaders/gltf_pathtrace.slang#L158-L159
  hit.color = getInterpolatedVertexColor(mesh, indices, barycentrics);

  // Tangent - Bitangent
  // Adapted from https://github.com/nvpro-samples/vk_mini_samples/blob/c78df0c/samples/gltf_raytrace/shaders/gltf_pathtrace.slang#L162-L177
  float4 tng[3];
  if(hasVertexTangent(mesh))
  {
    tng[0] = getVertexTangent(mesh, indices.x);
    tng[1] = getVertexTangent(mesh, indices.y);
    tng[2] = getVertexTangent(mesh, indices.z);
  }
  else
  {
    float4 t = makeFastTangent(nrmObj);
    tng[0]   = t;
    tng[1]   = t;
    tng[2]   = t;
  }
  float3 tangent = float3(mul(float4(mixBary(tng[0].xyz, tng[1].xyz, tng[2].xyz, barycentrics), 0.0), objectToWorld4x3));
  float bitangentSign = tng[0].w;

  // Hacking the shadow terminator
  // Adapted from https://github.com/nvpro-samples/vk_gltf_renderer/blob/7d31471/shaders/get_hit.h.slang#L142-L152
  const float sideFlip = dot(hit.geonrm, worldRayDirection) < 0.0f ? 1.0f : -1.0f;
  float3 shadowPos = pointOffset(posObj, pos0, pos1, pos2, nrm0 * sideFlip, nrm1 * sideFlip, nrm2 * sideFlip, barycentrics);
  hit.shadowPos = float3(mul(float4(shadowPos, 1.0), objectToWorld4x3));

  // Adapted from https://github.com/nvpro-samples/vk_gltf_renderer/blob/7d31471/shaders/get_hit.h.slang#L96-L126
  const float3 worldEdge1 = mul(float4(pos1 - pos0, 0.0), objectToWorld4x3);
  const float3 worldEdge2 = mul(float4(pos2 - pos0, 0.0), objectToWorld4x3);
  const float3 worldEdge3 = worldEdge2 - worldEdge1;
  const float3 objectError =
      roundingGamma(7) * (abs(barycentrics.x * pos0) + abs(barycentrics.y * pos1) + abs(barycentrics.z * pos2));
  const float4 normalWeight = mul(abs(objectToWorld4x3), abs(hit.geonrm));
  const float  pointError   = (1.0F + roundingGamma(3)) * dot(normalWeight.xyz, objectError)
                              + roundingGamma(3) * (dot(normalWeight.xyz, abs(posObj)) + normalWeight.w);
  const float  triangleSize =
      sqrt(max(dot(worldEdge1, worldEdge1), max(dot(worldEdge2, worldEdge2), dot(worldEdge3, worldEdge3))));
  hit.offsetDistance = pointError + RAY_TEST_ERROR_ULPS * FLOAT_UNIT_ROUNDOFF * triangleSize;

  // Ensure geometric normal faces towards the ray origin (front-facing)
  if(dot(hit.geonrm, worldRayDirection) > 0.0f)
    hit.geonrm = -hit.geonrm;  // Flip if back-facing

  // Ensure shading normal and geometric normal are on the same side
  // This prevents lighting artifacts on back-facing surfaces
  if(dot(hit.geonrm, hit.nrm) < 0)
  {
    hit.nrm = -hit.nrm;  // Flip shading normal to match geometric normal
    // Adapted from https://github.com/nvpro-samples/vk_mini_samples/blob/c78df0c/samples/gltf_raytrace/shaders/gltf_pathtrace.slang#L192-L193
    tangent       = -tangent;
    bitangentSign = -bitangentSign;
  }

  // For low-tessellated geometry, prevent internal reflection artifacts
  float3 r = reflect(normalize(worldRayDirection), hit.nrm);
  if(dot(r, hit.geonrm) < 0)
    hit.nrm = hit.geonrm;

  // Adapted from https://github.com/nvpro-samples/vk_gltf_renderer/blob/7d31471/shaders/get_hit.h.slang#L192-L200
  const float3 tangentOrtho = tangent - hit.nrm * dot(hit.nrm, tangent);
  const float  orthoLength2 = dot(tangentOrtho, tangentOrtho);
  hit.tangent =
      orthoLength2 > 1e-6 * dot(tangent, tangent) ? tangentOrtho * rsqrt(orthoLength2) : makeFastTangent(hit.nrm).xyz;
  hit.bitangent = cross(hit.nrm, hit.tangent) * bitangentSign;

  return hit;
}

//----------------------------------------------------------
// Testing if the hit is opaque or alpha-transparent
// Return 1.0 if it is opaque
//----------------------------------------------------------
// Adapted from https://github.com/nvpro-samples/vk_gltf_renderer/blob/7d31471/shaders/pathtrace_functions.h.slang#L280-L343
float getOpacity(GltfRenderNode renderNode, GltfRenderPrimitive renderPrim, int triangleID, float3 barycentrics)
{
  uint               matIndex  = max(0, renderNode.materialID);
  GltfShadeMaterial* materials = pushConst.gltfScene->materials;
  GltfShadeMaterial  mat       = materials[matIndex];
  GltfTextureInfo*   texInfos  = pushConst.gltfScene->textureInfos;

  if(mat.alphaMode == AlphaMode::eAlphaModeOpaque)
    return 1.0;

  uint3 triangleIndex = getTriangleIndices(renderPrim, triangleID);

  float baseColorAlpha = 1;
  if(mat.usePbrSpecularGlossiness != 0)
  {
    baseColorAlpha = mat.pbrDiffuseFactor.a;
    if(isTexturePresent(mat.pbrDiffuseTexture))
    {
      GltfTextureInfo texInfo = texInfos[mat.pbrDiffuseTexture];
      float2          uv = getInterpolatedVertexTexCoord(renderPrim, texInfo.texCoord, triangleIndex, barycentrics);
      uv                 = mul(float3(uv, 1), texInfo.uvTransform).xy;
      baseColorAlpha *= textures[NonUniformResourceIndex(texInfo.index)].SampleLevel(uv, 0.0f).a;
    }
  }
  else
  {
    baseColorAlpha = mat.pbrBaseColorFactor.a;
    if(isTexturePresent(mat.pbrBaseColorTexture))
    {
      GltfTextureInfo texInfo = texInfos[mat.pbrBaseColorTexture];
      float2          uv = getInterpolatedVertexTexCoord(renderPrim, texInfo.texCoord, triangleIndex, barycentrics);
      uv                 = mul(float3(uv, 1), texInfo.uvTransform).xy;

      baseColorAlpha *= textures[NonUniformResourceIndex(texInfo.index)].SampleLevel(uv, 0.0f).a;
    }
  }

  baseColorAlpha *= getInterpolatedVertexColor(renderPrim, triangleIndex, barycentrics).a;

  if(mat.alphaMode == AlphaMode::eAlphaModeMask)
  {
    return baseColorAlpha >= mat.alphaCutoff ? 1.0 : 0.0;
  }

  return baseColorAlpha;
}

//-----------------------------------------------------------------------
// RAY TRACING - Inline ray query implementation
//-----------------------------------------------------------------------
// Shoot a ray and return the information of the closest hit
// Uses Vulkan ray query extension for inline ray tracing within compute shader
void traceRay(RayDesc ray, inout HitPayload payload, inout uint seed)
{
  // Initialize inline ray query
  RayQuery<RAY_FLAG_NONE> q;
  // Culling flag from https://github.com/nvpro-samples/vk_gltf_renderer/blob/7d31471/shaders/raytracer_interface.h.slang#L87
  q.TraceRayInline(topLevelAS, RAY_FLAG_CULL_BACK_FACING_TRIANGLES, 0xFF, ray);

  // Process all potential intersections along the ray
  while(q.Proceed())
  {
    // Adapted from https://github.com/nvpro-samples/vk_gltf_renderer/blob/7d31471/shaders/raytracer_interface.h.slang#L91-L118
    int    instanceID   = q.CandidateInstanceIndex();
    int    renderPrimID = q.CandidateInstanceID();
    int    triangleID   = q.CandidatePrimitiveIndex();
    float2 bary         = q.CandidateTriangleBarycentrics();

    // Barycentric coordinate on the triangle
    const float3 barycentrics = float3(1.0 - bary.x - bary.y, bary.x, bary.y);

    GltfRenderNode      renderNode = pushConst.gltfScene->renderNodes[instanceID];
    GltfRenderPrimitive renderPrim = pushConst.gltfScene->renderPrimitives[renderPrimID];

    float opacity = getOpacity(renderNode, renderPrim, triangleID, barycentrics);

    // do alpha blending the stochastically way
    if(rand(seed) <= opacity)
      q.CommitNonOpaqueTriangleHit();
  }

  // Check if ray hit any geometry
  if(q.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
  {
    // Extract intersection data from the committed hit
    float2   barycentricCoords = q.CommittedTriangleBarycentrics();  // (u,v) coordinates on triangle
    int      meshID            = q.CommittedInstanceID();            // Instance custom index
    int      triID             = q.CommittedPrimitiveIndex();        // Triangle index within mesh
    float4x3 worldToObject     = q.CommittedWorldToObject4x3();      // Transform matrix
    float4x3 objectToWorld     = q.CommittedObjectToWorld4x3();      // Inverse transform matrix
    float    hitT              = q.CommittedRayT();                  // Distance along ray
    int      instanceIndex     = q.CommittedInstanceIndex();         // Instance index in scene

    // Retrieve scene data structures for the hit geometry
    GltfRenderPrimitive mesh = pushConst.gltfScene.renderPrimitives[meshID];  // Mesh geometry

    // Convert built-in barycentric coordinates to full barycentric coordinates
    const float3 barycentrics =
        float3(1.0 - barycentricCoords.x - barycentricCoords.y, barycentricCoords.x, barycentricCoords.y);

    // Process intersection data into world-space shading information
    HitState hitState = getHitState(mesh, barycentricCoords, worldToObject, objectToWorld, triID, ray.Direction);

    // Store intersection data in payload for further processing
    payload.hitT          = hitT;           // Distance to hit point
    payload.hit           = hitState;       // Hit state information
    payload.instanceIndex = instanceIndex;  // Instance index
  }
  else
  {
    // Ray missed all geometry - set distance to infinity
    payload.hitT = INFINITE;
  }
}

//-----------------------------------------------------------------------
// SHADOW TESTING - Optimized visibility queries
//-----------------------------------------------------------------------
// Shadow ray - return true if a ray hits anything
// Uses early termination flags for maximum performance
bool traceShadow(RayDesc ray, inout uint seed)
{
  // Use optimized ray query for shadow testing - terminates at first hit
  RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> q;
  q.TraceRayInline(topLevelAS, RAY_FLAG_NONE, 0xFF, ray);

  // Process intersections (simplified for shadow rays)
  while(q.Proceed())
  {
    // Adapted from https://github.com/nvpro-samples/vk_gltf_renderer/blob/7d31471/shaders/raytracer_interface.h.slang#L163-L176
    int    instanceID   = q.CandidateInstanceIndex();
    int    renderPrimID = q.CandidateInstanceID();
    int    triangleID   = q.CandidatePrimitiveIndex();
    float2 bary         = q.CandidateTriangleBarycentrics();

    // Barycentric coordinate on the triangle
    const float3 barycentrics = float3(1.0 - bary.x - bary.y, bary.x, bary.y);

    GltfRenderNode      renderNode = pushConst.gltfScene->renderNodes[instanceID];
    GltfRenderPrimitive renderPrim = pushConst.gltfScene->renderPrimitives[renderPrimID];

    float opacity = getOpacity(renderNode, renderPrim, triangleID, barycentrics);

    // do alpha blending the stochastically way
    if(rand(seed) < opacity)
      q.CommitNonOpaqueTriangleHit();
  }

  // Return true if any intersection was found (surface is in shadow)
  return (q.CommittedStatus() != COMMITTED_NOTHING);
}

//-----------------------------------------------------------------------
// MONTE CARLO PATH TRACING - Main rendering algorithm
//-----------------------------------------------------------------------
// Implements unbiased Monte Carlo path tracing with importance sampling.
//
// Lighting strategy (same bounce order as vk_gltf_renderer/gltf_pathtrace.slang):
// - Direct lighting:  Next Event Estimation (NEE) — explicitly sample the light
// - Indirect lighting: BSDF importance sampling — sample a new bounce direction
//
// Per-bounce order (important for correctness):
//   NEE eval -> BSDF sample -> shadow test -> Russian roulette
//
// Returns accumulated radiance (color) along the camera ray path.
float3 pathTrace(RayDesc ray, inout uint seed)
{
  GltfSceneInfo* sceneInfo = pushConst.sceneInfoAddress;
  HitPayload     payload;

  // Path tracing state (see vk_gltf_renderer PathTracerState)
  float3 radiance      = float3(0.0F, 0.0F, 0.0F);  // Accumulated radiance (final pixel color)
  float3 throughput    = float3(1.0F, 1.0F, 1.0F);  // Path throughput (energy along the path)
  float  lastSamplePdf = DIRAC;
  int    surfaceDepth  = 0;  // Number of surface bounces so far
  bool   isInside      = false;

  // Main path tracing loop — each iteration is one surface interaction
  while(surfaceDepth < pushConst.maxDepth)
  {
    //-----------------------------------------------------------------------
    // STEP 1: Trace ray into the scene
    //-----------------------------------------------------------------------
    traceRay(ray, payload, seed);

    //-----------------------------------------------------------------------
    // STEP 2: Environment hit — ray escaped without hitting geometry
    //-----------------------------------------------------------------------
    if(payload.hitT == INFINITE)
    {
      float3 envColor;
      if(sceneInfo.useSky == SkyType::eSimpleSky)
      {
        // Sample procedural sky (sun + gradient atmosphere)
        envColor = evalSimpleSky(sceneInfo.skySimpleParam, ray.Direction);
      }
      else if(sceneInfo.useSky == SkyType::ePhysicalSky)
      {
        // Adapted from https://github.com/nvpro-samples/vk_gltf_renderer/blob/67dc673/shaders/gltf_pathtrace.slang#L145-L153
        envColor     = evalPhysicalSky(sceneInfo.skyPhysicalParam, ray.Direction);
        float envPdf = sampleSkyPDF(sceneInfo.skyPhysicalParam, ray.Direction);
        envColor *= computeEnvHitMisWeight(lastSamplePdf, envPdf);
      }
      else
      {
        envColor = sceneInfo.backgroundColor;
      }

      radiance += throughput * envColor;
      break;
    }

    //-----------------------------------------------------------------------
    // STEP 3: Retrieve hit material and build PbrMaterial for BSDF
    //-----------------------------------------------------------------------
    int               materialID = pushConst.gltfScene.renderNodes[payload.instanceIndex].materialID;
    GltfShadeMaterial material   = pushConst.gltfScene.materials[materialID];

    // From https://github.com/nvpro-samples/vk_mini_samples/blob/c78df0c/samples/gltf_raytrace/shaders/gltf_pathtrace.slang#L388
    material.pbrBaseColorFactor *= payload.hit.color;  // Modulate the base color with the vertex color

    PbrMaterial pbrMat = pbrMaterialFromGltf(material, payload.hit, isInside, pushConst.metallicRoughnessOverride.x,
                                             pushConst.metallicRoughnessOverride.y);

    // Adding emissive
    // From https://github.com/nvpro-samples/vk_mini_samples/blob/c78df0c/samples/gltf_raytrace/shaders/gltf_pathtrace.slang#L394-L395
    radiance += pbrMat.emissive * throughput;

    // Apply volume attenuation
    // From https://github.com/nvpro-samples/vk_mini_samples/blob/c78df0c/samples/gltf_raytrace/shaders/gltf_pathtrace.slang#L397-L405
    bool thin_walled = (pbrMat.thickness == 0.0f);
    if(isInside && !thin_walled)
    {
      const float3 abs_coeff = absorptionCoefficient(pbrMat);
      throughput.x *= abs_coeff.x > 0.0 ? exp(-abs_coeff.x * payload.hitT) : 1.0;
      throughput.y *= abs_coeff.y > 0.0 ? exp(-abs_coeff.y * payload.hitT) : 1.0;
      throughput.z *= abs_coeff.z > 0.0 ? exp(-abs_coeff.z * payload.hitT) : 1.0;
    }

    //-----------------------------------------------------------------------
    // STEP 4: NEXT EVENT ESTIMATION (NEE) — direct lighting toward the light
    //-----------------------------------------------------------------------
    // Sample the scene punctual light (or sky sun).
    DirectLight directLight;
    sampleDirectLight(sceneInfo, payload.hit.pos, seed, directLight);

    // Light can contribute if it illuminates the front face (N·L > 0), or if the material lets it through
    // Adapted from https://github.com/nvpro-samples/vk_gltf_renderer/blob/7d31471/shaders/gltf_pathtrace.slang#L717-L735
    float3     contribution   = float3(0.0F);
    const bool transmissive   = pbrMat.diffuseTransmissionFactor > 0.0f || pbrMat.transmission > 0.0f;
    bool       nextEventValid = dot(directLight.direction, payload.hit.nrm) > 0.0f || transmissive;

    if(nextEventValid)
    {
      // Evaluate BSDF (bsdf_functions.h.slang) for the fixed light direction
      // k1 = view direction V (toward camera); k2 = light direction L (toward light)
      // ray.Direction points into the scene, so -ray.Direction points back toward the camera.
      BsdfEvaluateData evalData;
      evalData.k1 = -ray.Direction;
      evalData.k2 = directLight.direction;
      evalData.xi = float3(rand(seed), rand(seed), rand(seed));
      bsdfEvaluateAll(evalData, pbrMat, directLight.pdf);

      // Monte Carlo estimator for direct lighting:
      //   L_direct += throughput * (Li / pdf_light) * MIS * f(ω_i, ω_o)
      // bsdf_diffuse and bsdf_glossy already include cos(theta) (N·L)
      if(evalData.pdf > 0.0)
      {
        const float3 w = throughput * directLight.radianceOverPdf;
        contribution += w * evalData.bsdf_diffuse;
        contribution += w * evalData.bsdf_glossy;
      }
    }

    //-----------------------------------------------------------------------
    // STEP 5: BSDF SAMPLING — pick the next bounce direction (indirect path)
    //-----------------------------------------------------------------------
    bool pathContinue = true;
    {
      BsdfSampleData sampleData;
      sampleData.k1 = -ray.Direction;                              // View direction V (toward camera)
      sampleData.xi = float3(rand(seed), rand(seed), rand(seed));  // Random numbers for lobe selection

      // Sample diffuse or glossy lobe and get bsdf/pdf (see bsdf_functions.h.slang)
      bsdfSample(sampleData, pbrMat);

      if(sampleData.event_type == BSDF_EVENT_ABSORB)
      {
        // Invalid direction (e.g. below the surface) — path ends after this bounce's NEE
        pathContinue = false;
      }
      else
      {
        // Update throughput with BSDF/PDF ratio (standard path tracing Monte Carlo weight)
        throughput *= sampleData.bsdf_over_pdf;
        ray.Direction = sampleData.k2;  // Sampled outgoing direction (away from surface, into scene)
        lastSamplePdf = sampleData.pdf;

        // Offset next ray origin along geometric normal (avoids self-intersection)
        bool   isTransmission = (sampleData.event_type & BSDF_EVENT_TRANSMISSION) != 0;
        float3 offsetDir      = isTransmission ? -payload.hit.geonrm : payload.hit.geonrm;
        ray.Origin            = safeOffsetRay(payload.hit.pos, offsetDir, payload.hit.offsetDistance);
        ray.TMin              = 0.0;

        // Adapted from https://github.com/nvpro-samples/vk_gltf_renderer/blob/7d31471/shaders/gltf_pathtrace.slang#L827-L845
        if(isTransmission && pbrMat.thickness > 0.0F)
          isInside = !isInside;
      }
    }

    //-----------------------------------------------------------------------
    // STEP 6: SHADOW TESTING — add direct light only if not occluded
    //-----------------------------------------------------------------------
    // Deferred from step 4 to keep less live state per bounce (same as vk_gltf_renderer).
    // Still runs when pathContinue is false so the last bounce's NEE is not lost.
    if(nextEventValid)
    {
      // Shadow terminator fix: use shadowPos on the lit side, pos on the back side
      bool   shadowSideForward = dot(directLight.direction, payload.hit.nrm) > 0.0F;
      float3 shadowOffsetDir   = shadowSideForward ? payload.hit.geonrm : -payload.hit.geonrm;
      float3 shadowOffsetBase  = shadowSideForward ? payload.hit.shadowPos : payload.hit.pos;

      RayDesc shadowRay;
      shadowRay.Origin    = safeOffsetRay(shadowOffsetBase, shadowOffsetDir, payload.hit.offsetDistance);
      shadowRay.Direction = directLight.direction;
      shadowRay.TMin      = 0.0;  // Safe with the offsetRay
      shadowRay.TMax      = directLight.distance;

      if(!traceShadow(shadowRay, seed))
      {
        radiance += contribution;
      }
    }

    // If the path does not continue, break out of the loop
    // This means the path hit an absorbing surface
    if(!pathContinue)
      break;

    //-----------------------------------------------------------------------
    // STEP 7: RUSSIAN ROULETTE — unbiased early termination of low-throughput paths
    //-----------------------------------------------------------------------
    // Survival probability scales with throughput; surviving paths are boosted by 1/P
    // so the estimator remains unbiased. Only applied after RR_MIN_DEPTH bounces.
    if(surfaceDepth >= RR_MIN_DEPTH)
    {
      float rrPcont = min(max(throughput.x, max(throughput.y, throughput.z)) + RR_PCONT_FLOOR, RR_PCONT_CAP);
      if(rand(seed) >= rrPcont)
        break;                // Terminate — path unlikely to contribute much more
      throughput /= rrPcont;  // Boost energy of surviving paths
    }

    surfaceDepth++;
  }

  return radiance;
}


//-----------------------------------------------------------------------
// PIXEL SAMPLING - Anti-aliasing and camera ray generation
//-----------------------------------------------------------------------
// Sample a single pixel with subpixel jittering for anti-aliasing
float3 samplePixel(inout uint seed, float2 launchID, float2 launchSize)
{
  GltfSceneInfo* sceneInfo = pushConst.sceneInfoAddress;

  // ANTI-ALIASING: Subpixel jittering for temporal supersampling
  // First frame uses pixel center, subsequent frames use random subpixel positions.
  // Jitter is relative to the pixel center (which `generatePrimaryRay` already targets), so the offset stays in [-0.5, 0.5).
  const float2 subpixelJitter = pushConst.frame == 0 ? float2(0.0f, 0.0f) : float2(rand(seed) - 0.5f, rand(seed) - 0.5f);
  RayDesc ray = generatePrimaryRay(launchID + subpixelJitter, launchSize, sceneInfo[0]);

  // Trace the primary ray through the scene
  float3 radiance = pathTrace(ray, seed);

  // FIREFLY CLAMPING - Remove bright noise artifacts
  // Calculate luminance using standard RGB-to-luminance conversion
  float lum = dot(radiance, float3(0.212671F, 0.715160F, 0.072169F));
  if(lum > FIREFLY_CLAMP_THRESHOLD)
  {
    // Clamp overly bright pixels while preserving color ratios
    radiance *= FIREFLY_CLAMP_THRESHOLD / lum;
  }

  return radiance;
}


//-----------------------------------------------------------------------
// COMPUTE SHADER ENTRY POINT - GPU thread dispatch and accumulation
//-----------------------------------------------------------------------
// Each thread processes one pixel using Monte Carlo path tracing
// Results are accumulated over multiple frames for progressive refinement
[shader("compute")]
[numthreads(WORKGROUP_SIZE, WORKGROUP_SIZE, 1)]  // GPU workgroup size (typically 16x16)
void main(uint3 threadIdx: SV_DispatchThreadID)
{
  // Get current pixel coordinates from thread dispatch ID
  float2 launchID = (float2)threadIdx.xy;

  // Get output image dimensions
  uint2 imgSize;
  outImage.GetDimensions(imgSize.x, imgSize.y);  // Query texture dimensions
  float2 launchSize = imgSize;

  // Early exit for threads outside image bounds (GPU dispatch alignment)
  if(launchID.x >= launchSize.x || launchID.y >= launchSize.y)
    return;

  // Initialize high-quality random number generator
  // Uses xxhash32 with pixel coordinates and frame number for good distribution
  uint seed = xxhash32(uint3(uint2(launchID.xy), pushConst.frame));

  // Sample the pixel using Monte Carlo path tracing
  // From https://github.com/nvpro-samples/vk_mini_samples/blob/c78df0c/samples/gltf_raytrace/shaders/gltf_pathtrace.slang#L541-L547
  float3 pixel_color = float3(0.0F, 0.0F, 0.0F);
  for(int s = 0; s < pushConst.maxSamples; s++)
  {
    pixel_color += samplePixel(seed, launchID, launchSize);
  }
  pixel_color /= pushConst.maxSamples;

  bool first_frame = (pushConst.frame == 0);

  // TEMPORAL ACCUMULATION - Progressive refinement over multiple frames
  if(first_frame)
  {
    // First frame: Initialize with current sample
    outImage[int2(launchID)] = float4(pixel_color, 1.0);
  }
  else
  {
    // Subsequent frames: Blend with accumulated result
    // Uses exponential moving average for stable convergence
    float  a                 = 1.0F / float(pushConst.frame + 1);              // Blend factor
    float3 old_color         = outImage[int2(launchID)].xyz;                   // Previous accumulated result
    outImage[int2(launchID)] = float4(lerp(old_color, pixel_color, a), 1.0F);  // Blend and store
  }
}
