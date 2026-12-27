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

#pragma once

// From https://github.com/nvpro-samples/vk_gltf_renderer/blob/7d31471/shaders/get_hit.h.slang#L57-L73
//-----------------------------------------------------------------------
// Rounding-error bounds for the self-intersection offset (HitState::offsetDistance)

static const float FLOAT_UNIT_ROUNDOFF = 5.96046448e-8F;  // u = 2^-24, the relative rounding error of one float operation

// Bound on the relative rounding error of `n` chained float operations, gamma(n) in "Physically Based
// Rendering" (Pharr, Jakob, Humphreys, 4th ed., 6.8.1).
float roundingGamma(int n)
{
  return (n * FLOAT_UNIT_ROUNDOFF) / (1.0F - n * FLOAT_UNIT_ROUNDOFF);
}

// The hardware ray/triangle test's own rounding, in units of u times the triangle's size. Vulkan does
// not specify it, so it is measured (tests/render/ray_offset.py): a floor whose shadow rays run along
// it in object space shadows itself without this term, and is clean from 1. 16 leaves a margin, and
// still lets a ray from a 100 m floor pass under an object 0.5 mm above it (a leak from about 59).
static const float RAY_TEST_ERROR_ULPS = 16.0F;

// From https://github.com/nvpro-samples/vk_gltf_renderer/blob/7d31471/shaders/pathtrace_functions.h.slang#L224-L241
//-----------------------------------------------------------------------
// The next float above / below `v` (PBRT's NextFloatUp / NextFloatDown).
//-----------------------------------------------------------------------
float nextFloatUp(float v)
{
  if(isinf(v) && v > 0.0F)
    return v;
  v = (v == 0.0F) ? 0.0F : v;  // -0 steps up like +0
  return asfloat(v >= 0.0F ? asuint(v) + 1u : asuint(v) - 1u);
}

float nextFloatDown(float v)
{
  if(isinf(v) && v < 0.0F)
    return v;
  v = (v == 0.0F) ? -0.0F : v;  // +0 steps down like -0
  return asfloat(v > 0.0F ? asuint(v) - 1u : asuint(v) + 1u);
}

// From https://github.com/nvpro-samples/vk_gltf_renderer/blob/7d31471/shaders/pathtrace_functions.h.slang#L243-L262
//-----------------------------------------------------------------------
// Self-intersection offset (PBRT 6.8.6, OffsetRayOrigin). `offsetDistance` covers the rounding errors
// between the computed hit point and the surface, and the hardware's test of the next ray against it
// (HitState::offsetDistance); `offsetDirection` is the geometric normal, turned to the side the ray
// leaves on. Stepping that far puts the surface behind the ray, and rounding the result one float
// further away keeps the step from being lost to the addition's own rounding.
//-----------------------------------------------------------------------
float3 safeOffsetRay(float3 worldPosition, float3 offsetDirection, float offsetDistance)
{
  const float3 offset = offsetDistance * offsetDirection;
  float3       origin = worldPosition + offset;
  [unroll]
  for(int i = 0; i < 3; i++)
  {
    if(offset[i] > 0.0F)
      origin[i] = nextFloatUp(origin[i]);
    else if(offset[i] < 0.0F)
      origin[i] = nextFloatDown(origin[i]);
  }
  return origin;
}
