# WebGPU Bindings

## Scope

This document lists WebGPU resource bind groups and binding indices used by
IgnisRenderer.

The list covers:

- Core render pipeline layouts in `src/backends/webgpu/WebGPUPipelineLayouts.ts`.
- Frame, material, particle, clustered-lighting, G-buffer, shadow, present, and
  OIT bindings under `src/backends/webgpu/`, including
  `rendergraph/WebGPUFrameOrchestrator.ts` and
  `WebGPUShadowCasterRenderer.ts`.
- WGSL bindings under `src/shaders/webgpu/`, including
  `common/definitions.wgsl`, `scene/fragmentPrelude.wgsl`,
  `environment/background.wgsl`, `particles/render.wgsl`,
  `particles/simulation.wgsl`, and post-process shaders.
- WebGPU compute kernels created through `ComputeRuntime` by
  `WebGPUPrefilterExecutor`,
  `SobelNormalMapper`, and `WebGPUParticleSimulator`.

This document does not list vertex attribute `shaderLocation` values.

## Background

WebGPU scene rendering uses stable bind group roles:

- `group(0)` is frame-scoped scene data for scene and post-process
  frame-aware passes. Billboard particles use a separate camera-only group.
- `group(1)` is model/material data for mesh scene passes, particle material
  data for particle render passes, or pass-specific animation data for shadow
  passes.
- `group(2)` is clustered lighting data for scene lighting passes.

Standalone compute and post-process kernels generally use `group(0)` for
pass-local resources. Some kernels use `group(1)` for the shared frame bind
group.

## Binding Tables

### Shared WGSL Math Constants

`#import <ignis/webgpu/constants>` must provide these shared `f32` constants:

| Constant | Value |
| --- | --- |
| `PI` | `3.14159265359` |
| `TWO_PI` | `6.28318530718` |
| `HALF_PI` | `1.57079632679` |
| `INV_PI` | `0.31830988618` |
| `INV_TWO_PI` | `0.15915494309` |
| `EPSILON` | `1e-6` |

Built-in shaders and custom WGSL should import this module instead of defining
duplicate equivalents. Pass-specific tolerances may remain local when their
different value is intentional.

### Core Pipeline Bind Groups

The following pipeline layouts must preserve these bind group roles:

| Pipeline layout | Group 0 | Group 1 | Group 2 | Group 3 |
| --- | --- | --- | --- | --- |
| `scenePipelineLayout` | `sceneFrameBindGroupLayout` | `modelBindGroupLayout` | `clusteredSceneBindGroupLayout` | N/A |
| `sceneDepthPrepassPipelineLayout` | `depthFrameBindGroupLayout` | `depthModelBindGroupLayout` | `depthMaterialBindGroupLayout` | N/A |
| `environmentPipelineLayout` | `environmentFrameBindGroupLayout` | N/A | N/A | N/A |
| `particlePipelineLayout` | `particleFrameBindGroupLayout` | `particleBindGroupLayout` | N/A | N/A |

Forward single-target, MRT, and scene-capture pipelines share
`scenePipelineLayouts[family]`; their attachment and depth states remain
pass-specific.

### `sceneFrameBindGroupLayout` - `group(0)`

| Binding | Shader name | Resource contract |
| --- | --- | --- |
| `0` | `frame` | `FrameCameraUniforms` uniform buffer (272 bytes) |
| `1` | `shadowAtlas` | `texture_depth_2d` |
| `2` | `envSpecularTexture` | `texture_2d<f32>` |
| `3` | `envSpecularSampler` | Filtering sampler |
| `6` | `shadowTransmittanceAtlas` | `texture_2d<f32>` |
| `7` | `brdfLUTTexture` | `texture_2d<f32>` |
| `9` | `shadowComparisonSampler` | Comparison sampler |
| `10` | `frameLights` | `FrameLightUniforms` uniform buffer (1,712 bytes) |
| `11` | `frameShadows` | `FrameShadowUniforms` uniform buffer (6,544 bytes) |
| `12` | `frameEnvironment` | `FrameEnvironmentUniforms` uniform buffer (4,128 bytes) |

### `environmentFrameBindGroupLayout` - `group(0)`

| Binding | Shader name | Resource contract |
| --- | --- | --- |
| `0` | `frame` | `FrameCameraUniforms` uniform buffer (272 bytes) |
| `1` | `environmentTexture` | `texture_2d<f32>` |
| `2` | `environmentSampler` | Filtering sampler |
| `3` | `environmentBackground` | Environment background uniform buffer (16 bytes) |

### `modelBindGroupLayout` - `group(1)`

`WebGPUDrawResourceCache` stores solid, wireframe, and depth model binding slots
with their draw-owned object history. Compatible scene bindings are shared by
material snapshot, animation payload, morph buffers, and object arena, with
reference counting. Binding `0` is a dynamic uniform binding into a shared
object arena; the submission supplies one dynamic offset per draw. Bindings hold
material resource records directly, and the cache manages references to shared
common, lighting, and custom shader uniform buffers. A new material revision gets
a distinct buffer set; replaced bindings retain the previous set until the next
frame boundary.

| Binding | Shader name | Resource contract |
| --- | --- | --- |
| `0` | `object` | `ObjectUniforms` dynamic uniform offset into the shared object arena |
| `1` | `baseColorTexture` | `texture_2d<f32>` |
| `2` | `baseColorSampler` | Filtering sampler |
| `3` | `metallicRoughnessTexture` | `texture_2d<f32>` |
| `4` | `metallicRoughnessSampler` | Filtering sampler |
| `5` | `normalTexture` | `texture_2d<f32>` |
| `6` | `normalSampler` | Filtering sampler |
| `7` | `emissiveTexture` | `texture_2d<f32>` |
| `8` | `emissiveSampler` | Filtering sampler |
| `9` | `occlusionTexture` | `texture_2d<f32>` |
| `10` | `occlusionSampler` | Filtering sampler |
| `11` | `specularTexture` | `texture_2d<f32>` |
| `12` | `specularSampler` | Filtering sampler |
| `13` | `specularColorTexture` | `texture_2d<f32>` |
| `14` | `specularColorSampler` | Filtering sampler |
| `15` | `clearcoatTexture` | `texture_2d<f32>` |
| `16` | `clearcoatSampler` | Filtering sampler |
| `17` | `clearcoatRoughnessTexture` | `texture_2d<f32>` |
| `18` | `clearcoatRoughnessSampler` | Filtering sampler |
| `19` | `clearcoatNormalTexture` | `texture_2d<f32>` |
| `20` | `clearcoatNormalSampler` | Filtering sampler |
| `21` | `sheenColorTexture` | `texture_2d<f32>` |
| `22` | `sheenColorSampler` | Filtering sampler |
| `23` | `sheenRoughnessTexture` | `texture_2d<f32>` |
| `24` | `sheenRoughnessSampler` | Filtering sampler |
| `25` | `transmissionTexture` | `texture_2d<f32>` |
| `26` | `transmissionSampler` | Filtering sampler |
| `27` | `thicknessTexture` | `texture_2d<f32>` |
| `29` | `iridescenceTexture` | `texture_2d<f32>` |
| `31` | `iridescenceThicknessTexture` | `texture_2d<f32>` |
| `33` | `anisotropyTexture` | `texture_2d<f32>` |
| `34` | `animationParams` | `AnimationParams` uniform buffer (24 bytes) |
| `35` | `jointMatrices` | Read-only storage buffer |
| `36` | `morphWeights` | Read-only storage buffer |
| `37` | `morphPositionDeltas` | Read-only storage buffer |
| `38` | `morphNormalDeltas` | Read-only storage buffer |
| `39` | `shaderUniforms` | Optional material shader uniform buffer |
| `40` | `staticInstances` | Read-only storage buffer |
| `41` | `materialCommon` | Shared `MaterialCommonUniforms` uniform buffer |
| `42` | `pbrMaterial` | PBR-layout-only `PBRMaterialUniforms` uniform buffer |
| `43` | `phongMaterial` | Phong-layout-only `PhongMaterialUniforms` uniform buffer |
| `44` | `flatMaterial` | Flat-layout-only `FlatMaterialUniforms` uniform buffer |

Material texture slots are defined by `WEBGPU_TEXTURE_SLOT`. Texture bindings
are `1 + slot * 2`. Dedicated sampler bindings are `2 + slot * 2` only for
slots `0..12`. `thicknessTexture`, `iridescenceTexture`,
`iridescenceThicknessTexture`, and `anisotropyTexture` do not have dedicated
sampler bindings; shader code samples them with `transmissionSampler`.
`anisotropyTexture` is `WEBGPU_TEXTURE_SLOT.ANISOTROPY` at slot `16` and uses
binding `33`. Auxiliary model resources start at binding `34`, immediately
after the material texture range. Custom shader uniform declarations that used
binding `36` must migrate to binding `39`.

Every model bind-group layout contains the common bindings through `41`,
subject to the existing sparse sampler entries. It additionally contains
exactly one of bindings `42..44` for PBR, Phong, or Flat. The Unlit
layout contains no lighting-model binding. Scene, G-buffer, planar, and custom
`ShaderMaterial` depth pipeline layouts select the same family layout as the
draw binding they consume. Built-in Early-Z uses the independent layout below.

### Built-in depth prepass bindings

The single `sceneDepthPrepassPipelineLayout` is shared across shading families.
Its camera, object, animation, and static-instance buffers preserve the scene
ABI offsets and storage strides while the depth shader reads current positions
only. `WebGPUDrawResourceCache` shares one dynamic object-arena slot between a
draw's scene and depth bindings. `WebGPUStaticMeshBatcher` owns the static
control uniform and instance arena independently of material bindings.

| Group | Binding | Resource |
| --- | --- | --- |
| `0` | `0` | Shared `FrameCameraUniforms` camera buffer |
| `1` | `0` | Shared `ObjectUniforms` dynamic arena slot or static control buffer |
| `1` | `34` | `AnimationParams` |
| `1` | `35` | Joint matrices storage buffer |
| `1` | `36` | Morph weights storage buffer |
| `1` | `37` | Morph position deltas storage buffer |
| `1` | `40` | Static instance arena storage buffer |
| `2` | `0` | 48-byte `DepthMaterialUniforms` |
| `2` | `1` | Base-color texture sampled for alpha |
| `2` | `2` | Base-color filtering sampler |

`DepthMaterialUniforms` contains three `vec4<f32>` values: `params` stores
alpha factor and cutoff in its first two lanes; `transformA` stores offset and
scale; `transformB` stores rotation and UV-set index in its first two lanes.
Opaque draws use shared neutral material bindings and have no fragment stage.
MASK draws resolve only the base texture and alpha coverage data. The depth
binding and material caches retain replaced bindings through the current frame.
Custom shader depth draws retain the scene model ABI and family scene layouts.

### `clusteredSceneBindGroupLayout` - `group(2)`

| Binding | Shader name | Resource contract |
| --- | --- | --- |
| `0` | `clusterGrid` | `ClusterGridParams` uniform buffer |
| `1` | `clusterPositionRanges` | Read-only storage buffer of positions and ranges |
| `2` | `clusterDirectionOuters` | Read-only storage buffer of directions and outer cone cosines |
| `3` | `clusterColorInners` | Read-only storage buffer of colors and inner cone cosines |
| `4` | `clusterAreaPayloads` | Read-only storage buffer of area light data |
| `5` | `clusterMetadata` | Read-only storage buffer of flags and shadow indices |
| `6` | `clusterHeaders` | Read-only storage buffer of cluster headers |
| `7` | `clusterIndices` | Read-only storage buffer of light indices |

### Clustered Lighting Compute

`clusteredLightingCull.wgsl` shares one compute layout across both culling
modes. Gather runs `csGather`, followed by `csResolveOverflow` when the active
light count exceeds `maxLightsPerCluster`. Scatter runs `csClear`, `csScatter`, then
`csFinalize`. The last `u32` in `ClusterGridParams` stores `maxLightsPerCluster`
so compute and fragment passes agree on each cluster's index span.

| Group | Binding | Shader name | Resource contract |
| --- | --- | --- | --- |
| `0` | `0` | `clusterParams` | `ClusterGridParams` uniform buffer |
| `0` | `1` | `clusterCullData` | Read-only storage buffer of culling bounds and scores |
| `0` | `2` | `clusterDirectionOuters` | Read-only storage buffer of directions and outer cone cosines |
| `0` | `3` | `clusterAreaPayloads` | Read-only storage buffer of area light data |
| `0` | `4` | `clusterMetadata` | Read-only storage buffer of flags and shadow indices |
| `0` | `5` | `clusterHeaders` | Read-write storage buffer of cluster headers |
| `0` | `6` | `clusterIndices` | Read-write storage buffer of light indices |
| `0` | `7` | `clusterSliceDepths` | Read-only storage buffer of depth slice boundaries |
| `1` | `0` | `frame` | `FrameCameraUniforms` uniform buffer through `sceneFrameBindGroupLayout` |
| `1` | `10` | `frameLights` | Light enablement through `sceneFrameBindGroupLayout` |

### Post-process MRT Attachments

Forward MRT scene draws write lit scene color and the following post-process
attachments through the scene pipeline layout:

| Location | Shader field | Resource contract |
| --- | --- | --- |
| `0` | `sceneColor` | `rgba16float` scene color |
| `1` | `gAlbedoAlpha` | `rgba8unorm` base color and alpha |
| `2` | `gNormalRoughMetal` | `rgba8unorm` encoded view-space normal, roughness, metallic |
| `3` | `gEmissiveOcclusion` | `rgba16float` emissive color and occlusion |
| `4` | `gMotionDepth` | `rgba16float` motion and linear depth |

Post-process kernels bind these textures through their pass-local layouts.

### Particle Render Bindings

Particle render pipelines use `particleFrameBindGroupLayout` as `group(0)` and
`particleBindGroupLayout` as `group(1)`.

| Group | Binding | Shader name | Resource contract |
| --- | --- | --- | --- |
| `0` | `0` | `frame` | `FrameCameraUniforms` uniform buffer |
| `1` | `0` | `particleTexture` | `texture_2d<f32>` |
| `1` | `1` | `particleSampler` | Filtering sampler |
| `1` | `2` | `particleUVTransform` | Particle UV transform uniform buffer |

### Particle Simulation Compute

`particleSimulation.wgsl` declares the full simulation layout:

| Binding | Shader name | Resource contract |
| --- | --- | --- |
| `0` | `particles` | Read-write storage buffer |
| `1` | `instances` | Read-write storage buffer |
| `2` | `drawArgs` / `indirect` | Read-write storage buffer |
| `3` | `params` | `ParticleSimParams` uniform buffer |

`WebGPUParticleSimulator` creates narrower kernels with the same binding
indices:

| Kernel | Bound resources |
| --- | --- |
| `WebGPUParticleReset` | `2 indirect` |
| `WebGPUParticleSpawn` | `0 particles`, `3 params` |
| `WebGPUParticleSimulate` | `0 particles`, `1 instances`, `2 indirect`, `3 params` |

### Shadow Pass Bindings

`WebGPUShadowCasterRenderer` uses a dedicated shadow pipeline layout:

| Group | Binding | Shader name | Resource contract |
| --- | --- | --- | --- |
| `0` | `0` | `shadowMvps` | Read-only storage buffer of shadow MVP matrices |
| `0` | `1` | `shadowInstances` | Read-only storage buffer of shadow instance data |
| `0` | `2` | `shadowTransmittance` | Read-only storage buffer |
| `1` | `0` | `animationParams` | `AnimationParams` uniform buffer |
| `1` | `1` | `jointMatrices` | Read-only storage buffer |
| `1` | `2` | `morphWeights` | Read-only storage buffer |
| `1` | `3` | `morphPositionDeltas` | Read-only storage buffer |

### Present and OIT Resolve Bindings

`WebGPUFrameOrchestrator` uses these pass-local `group(0)` bindings:

| Pass | Binding | Shader name | Resource contract |
| --- | --- | --- | --- |
| Present | `0` | `srcTexture` | `texture_2d<f32>` |
| Present | `1` | `srcSampler` | Sampler |
| Present | `2` | `presentParams` | `PresentParams` uniform buffer (8 bytes) |
| OIT resolve | `0` | `sceneColorTexture` | `texture_2d<f32>` |
| OIT resolve | `1` | `oitAccumTexture` | `texture_2d<f32>` |
| OIT resolve | `2` | `oitRevealTexture` | `texture_2d<f32>` |
| OIT resolve | `3` | `linearSampler` | Sampler |

### IBL Prefilter Compute

`iblPrefilter.wgsl` and `WebGPUPrefilterExecutor` use:

| Binding | Shader name | Resource contract |
| --- | --- | --- |
| `0` | `envSampler` | Sampler |
| `1` | `envTexture` | `texture_2d<f32>` |
| `2` | `outputTexture` | Write-only `rgba16float` storage texture |
| `3` | `params` | `PrefilterParams` uniform buffer (32 bytes; source mip count at offset 24) |

### Sobel Normal Compute

`sobelNormal.wgsl` and `SobelNormalMapper` use:

| Binding | Shader name | Resource contract |
| --- | --- | --- |
| `0` | `src` / `srcTexture` | `texture_2d<f32>` |
| `1` | `dst` / `dstTexture` | Write-only `rgba8unorm` storage texture |
| `2` | `params` | `Params` uniform buffer |

### Post-process Compute Bindings

All entries in this section are pass-local `group(0)` unless stated otherwise.

| Shader / pass | Bindings |
| --- | --- |
| `toneMapping.wgsl` | `0 srcTex` texture, `1 params` uniform (12 bytes), `2 outTex` write storage texture |
| `gamma.wgsl` | `0 srcTex` texture, `1 params` uniform (8 bytes), `2 outTex` write storage texture |
| `colorFilter.wgsl` | `0 srcTex` texture, `1 linearSampler` sampler, `2 params` uniform, `3 outTex` write storage texture |
| `fxaa.wgsl` | `0 srcTex` texture, `1 linearSampler` sampler, `2 params` uniform, `3 outTex` write storage texture |
| `fog.wgsl` | `0 srcTex` texture, `1 gMotionDepth` texture, `2 linearSampler` sampler, `3 params` uniform, `4 outTex` write storage texture |
| `motionBlur.wgsl` | `0 srcTex` texture, `1 gMotionDepth` texture, `2 linearSampler` sampler, `3 params` uniform, `4 outTex` write storage texture |
| `dof.wgsl` | `0 srcTex` texture, `1 gMotionDepth` texture, `2 linearSampler` sampler, `3 params` uniform, `4 outTex` write storage texture |
| `bloom.wgsl` (`csDownsample`) | `0 srcTex` texture, `1 linearSampler` sampler, `2 downsampleParams` uniform, `3 dstTex` write storage texture |
| `bloom.wgsl` (`csBlurH`, `csBlurV`) | `0 srcTex` texture, `1 linearSampler` sampler, `3 dstTex` write storage texture, `4 blurParams` uniform |
| `bloom.wgsl` (`csUpsample`) | `0 srcTex` texture, `1 linearSampler` sampler, `3 dstTex` write storage texture, `5 secondaryTex` texture, `6 upsampleParams` uniform |
| `bloom.wgsl` (`csComposite`) | `0 srcTex` scene texture, `1 linearSampler` sampler, `3 dstTex` write storage texture, `5 secondaryTex` bloom texture, `7 compositeParams` uniform |
| `ssao.wgsl` | `0 texA` texture, `1 texB` texture, `2 linearSampler` sampler, `3 params` uniform, `4 outTex` write storage texture |
| `ssgi.wgsl` trace/temporal | `0 sceneColor` texture, `1 gNormalRoughMetal` texture, `2 gMotionDepth` texture, `3 hiZ` texture, `4 ssgiHistory` texture, `5 motionHistory` texture, `6 linearSampler` sampler, `7 traceParams` uniform, `8 outSSGIHistory` write storage texture |
| `ssgi.wgsl` trace frame group | `group(1) binding(0) frame` uniform. Runtime supplies the shared scene frame bind group. |
| Shared `denoise.wgsl` | `0 signalSource` texture, `1 normalTexture` texture, `2 depthTexture` texture, `3 linearSampler` sampler, `4 params` uniform (48 bytes), `5 signalOut` write storage texture, `6 momentTexture` texture |
| `ssgi.wgsl` compose | `0 composeScene` texture, `1 composeSSGI` texture, `2 composeAlbedo` texture, `3 composeNormalRoughMetal` texture, `4 composeMotionDepth` texture, `5 composeSampler` sampler, `6 composeParams` uniform, `7 composeOut` write storage texture |
| `taa.wgsl` | `0 currentColor` texture, `1 historyColor` texture, `2 motionDepth` texture, `3 motionHistory` texture, `4 linearSampler` sampler, `5 params` uniform, `6 outColor` write storage texture, `7 outHistory` write storage texture |
| `hiz.wgsl` depth seed | `0 depthTex` texture, `1 outTex` write storage texture |
| `hiz.wgsl` mip downsample | `0 srcTex` texture, `1 dstTex` write storage texture |
| `ssr.wgsl` trace | `0 sceneColor` texture, `1 gNormalRoughMetal` texture, `2 gMotionDepth` texture, `3 hiZ` texture, `4 ssrHistory` texture, `5 motionHistory` texture, `6 linearSampler` sampler, `7 traceParams` uniform, `8 outSSR` write storage texture, `9 ssrMomentHistory` texture, `10 outSSRMoments` write storage texture |
| `ssr.wgsl` trace frame group | `group(1) binding(0) frame` uniform. Runtime supplies the shared scene frame bind group. |
| `ssr.wgsl` compose | `0 composeScene` texture, `1 composeSSR` texture, `2 composeMotionDepth` texture, `3 composeSampler` sampler, `4 composeParams` uniform, `5 composeOut` write storage texture, `6 composePlanarReflectionMask` texture |
| `ssrf.wgsl` trace | `0 backgroundColor` texture, `1 transmissionSurface0` texture, `2 transmissionSurface1` texture, `3 transmissionSurface2` texture, `4 opaqueMotionDepth` texture, `5 hiZ` texture, `6 linearSampler` sampler, `7 traceParams` uniform, `8 outRefraction` write storage texture, `9 opaqueNormal` texture |
| `ssrf.wgsl` trace frame group | `group(1) binding(0) frame` uniform. Runtime supplies the shared scene frame bind group. |
| `ssrf.wgsl` compose | `0 composeScene` texture, `1 composeRefraction` texture, `2 composeTransmissionLighting` texture, `3 composeSampler` sampler, `4 composeParams` uniform, `5 composeOut` write storage texture |
| `volumetric.wgsl` | `0 sceneColor` texture, `1 gMotionDepth` texture, `2 hiZ` texture, `3 volumetricHistory` texture, `4 motionHistory` texture, `5 linearSampler` sampler, `6 params` uniform, `7 outColor` write storage texture, `8 outHistory` write storage texture, `9 volumetricReservoirHistory` texture, `10 outReservoirHistory` write storage texture, `11 volumetricLightBuffer` read-only storage buffer |
| `volumetric.wgsl` frame group | `group(1) binding(0) frame` uniform. Runtime supplies the shared scene frame bind group. |

### ComputeRuntime Dynamic Kernel Contract

`ComputeRuntime` kernels must define `bindings` in
`ComputeKernelDescriptor`. The descriptor controls `group(0)` binding order by
`key`, `binding`, and `type`.

The supported `type` values are:

| Type | Resource contract |
| --- | --- |
| `buffer` | `IRenderBuffer` |
| `texture` | `IRenderTexture` |
| `sampler` | `ISampler` |

`extraBindGroups` may bind additional groups with index greater than `0`.
`extraBindGroups` must not target group `0`, because group `0` is managed by
the kernel schema.

## Maintenance

Use this command to verify WGSL binding declarations:

```bash
rg -n "@group\\([0-9]+\\) @binding\\([0-9]+\\)" src/backends/webgpu src/shaders/webgpu -g "*.ts" -g "*.wgsl"
```

Use this command to verify TypeScript bind group layout entries:

```bash
rg -n "createBindGroupLayout|createBindingGroup|binding:" src/backends/webgpu src/addons/SobelNormalMapper.ts src/simulation/particles/WebGPUParticleSimulator.ts -g "*.ts"
```

When adding a new binding, update the WGSL declaration, the TypeScript layout or
kernel schema, the resource population site, and this document in the same
change.

## Diagnostics

- A shader validation error for a missing binding is triggered when WGSL
  declares a binding that is absent from the pipeline layout.
- A bind group creation error is triggered when TypeScript provides a resource
  whose binding index is absent from the layout.
- A resource type error is triggered when a buffer, texture, sampler, or storage
  texture does not match the WGSL declaration and layout entry.
- A sampler limit error can be triggered if additional material samplers are
  added without accounting for `WEBGPU_TEXTURE_DEDICATED_SAMPLER_SLOT_COUNT`.
- `ComputeRuntime` throws when a kernel schema has duplicate keys, duplicate
  binding indices, unsupported binding types, missing required resources, or
  `extraBindGroups` targeting group `0`.

## Compatibility

Changing any binding index, group index, or resource type is a breaking shader
contract change. A compatible change may add a binding only when every affected
pipeline layout, WGSL declaration, bind group population site, warmup path, and
fallback resource path are updated together.

The former monolithic `FrameUniforms` binding is split across
`FrameCameraUniforms` at binding `0`, `FrameLightUniforms` at binding `10`,
`FrameShadowUniforms` at binding `11`, and `FrameEnvironmentUniforms` at
binding `12`. Custom WGSL that reads lights, shadows, or probe data through
`frame` must migrate those reads to `frameLights`, `frameShadows`, or
`frameEnvironment`. Only camera matrices and temporal jitter remain on `frame`.
Light and shadow enablement are typed integer fields on their owning buffers;
SH and IBL state belong to `frameEnvironment`. Background and IBL texture
formats supply linear RGB without shader decoding flags. The environment header
packs three flags and the maximum mip level into 16 bytes, and the background
buffer contains one 16-byte vector. Binding indices remain stable; custom layouts
must use the current field offsets and buffer sizes.

## Related Documents

- [WebGPU architecture](../architecture/webgpu.md)
- [WebGPU contract](../contracts/webgpu.md)
- [Shader contract](../contracts/shaders.md)
- [Compute runtime guide](../public/compute-runtime.md)
