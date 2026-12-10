# Migration Guidance

This document collects the upgrade actions that remain relevant to current
IgnisRenderer consumers and contributors. Completed implementation history that
does not require an action is retained in Git rather than in the documentation
tree.

## Axis-Aligned Bounds

Remove imports of `Box2` and `Box3`. Use a `min` and `max` pair of `Vector2`
values to store 2D bounds, or use the `BoundingBox` type for 3D mesh bounds.
Replace calls to the removed class methods with application-owned bounds
operations.

## Built-in Shader Sources

For code importing the shader submodule directly, pass a shader definition to
`ShaderSource.load()`, `prepare()`, `get()`, `has()`, and `getIdentity()`
in place of the former string key. Batch entries change from `{ key, params }`
to `{ source, params }`. For example, from a module next to `src/index.ts`:

```ts
import { ShaderSource } from "./shaders/ShaderSource";
import { webglSceneShader } from "./shaders/webgl/sources";

await ShaderSource.prepareMany([{ source: webglSceneShader }]);
const fragment = ShaderSource.get(webglSceneShader).stages.fragment;
```

Use `ShaderSource.loadFile("./webgpu/postprocess/denoise.wgsl")` for a
standalone file. Supply the path relative to `src/shaders/`. Remove the
import callback, key, source kind, and asset ID from these calls. File
artifacts use the path for their key and identity. A custom loader receives
the same path as its descriptor key. Reusable named definitions continue to
use `shaderFile(key, path, importer, sourceKind?)`.
Use the backend's named definition for a composition, or supply its manifest,
key, and asset imports to `shaderComposition()`.

Replace first-use `ShaderSource.getSync()` calls for WebGL animation with
`await ShaderSource.load(webglDirectiveAnimationShader)`. For WebGPU mipmaps,
use `await ShaderSource.loadFile("./webgpu/utility/mipmapBlit.wgsl")`.
For synchronous access to a named definition after preloading, await
`ShaderSource.prepare(definition)` first and then call `ShaderSource.get(definition)`.
Move custom `syncLoader` implementations to the asynchronous `loader` option.

Replace `ShaderSource.resetConfiguration()` with `ShaderSource.configure({})`
to restore the default loaders and clear all source caches.

Replace `ShaderSourceKey`, `ShaderSourceSyncKey`, and shader-part name types
in deep imports with `typeof` the required definition. Use `ShaderDefinition`
for generic consumers and pass the definition type to `ShaderSourceParams`,
`ShaderSourceRequest`, or `ShaderSourceResult`.

Import `ShaderSource` as a named binding and call `loadFile()` with a string
literal in browser code. The repository Vite config already enables the shader
transform. Applications that bundle the engine with Vite can use the same setup.

```ts
import { defineConfig } from "vite";
import { shaderFileVitePlugin } from "ignisrenderer/scripts/shaderFilePlugins.mjs";

export default defineConfig({
	plugins: [shaderFileVitePlugin()],
	worker: { format: "es", plugins: () => [shaderFileVitePlugin()] },
});
```

For esbuild, add `shaderFileEsbuildPlugin()` from the same module to `plugins`.
The esbuild adapter requires the optional `rollup` peer during the build.
Node and Bun can load a runtime path directly from the shader directory.

Bundlers must load `.wgsl?raw` and `.glsl?raw` imports as text. Vite
handles these imports directly. In esbuild, set the `.wgsl` and `.glsl`
loaders to `text`. The package provides TypeScript declarations for its shader
imports. Node TypeScript loaders can use the original shader files on disk.
Remove calls to the retired `build:shaders` script.

Give each custom file or composition its own canonical key. Reusing an
occupied key for a different definition produces a shader cache conflict.

When invoking WebGL post-process implementations directly, await `warmup()`
and `execute()` before starting dependent work or inspecting the result.
Pass the effect's local `shaderFile()` definition as the `fragment` argument of
`compiler.createFullscreenSlot()`.
Await `slot.warmupAsync()` during warmup or `slot.tryGetAsync()` before drawing.
The slot loads its vertex and fragment files on demand. The renderer already
awaits the effect's warmup and execution.
WebGPU passes using the internal shared denoiser must call
`shared.getDenoiser(WebGPUDenoiser)` and import the constructor in the pass.

See the [shader contract](../contracts/shaders.md).

## Frame Context Scene Data

Replace `FrameContext.viewCamera` reads with `FrameContext.scene.camera`.
Custom backends and test fixtures must provide the active camera inside the
prepared scene and remove the separate camera property. Secondary captures must
rebuild the prepared scene for their capture camera before backend execution.

Replace `FrameContext.sceneState` and `FrameContext.view` reads with
`FrameContext.scene`, which contains both scene state and camera-local view data.

See the [renderer contract](../contracts/renderer.md).

## Presentation Alpha Mode

Replace `presentationAlphaMode` with `alphaMode` on `Renderer`, `RenderSurface`,
and `FrameContext`, including custom backend implementations and test fixtures.
The `PresentationAlphaMode` type, `"opaque"` and `"premultiplied"` values, and
`RendererOptions.transparentOutput` behavior remain unchanged.

See the [renderer contract](../contracts/renderer.md).

## Opaque Renderer Resources

Remove reads and writes of `_gpuResource`, `_gpuTexture`, `_gpuView`,
`_webgpuTexture`, `_cpuData`, and `_cpuPixels` on renderer resources. Native
state is private to the backend. Keep application source data separately and
use resource factories, upload operations, and command encoders for GPU work.

Obtain resources from the owning renderer or backend extension instead of
constructing wrapper-shaped objects, cloning facades, or proxying them. The
resource-specific readonly `kind` distinguishes buffers, textures, samplers,
shader modules, pipelines, and binding groups. Every resource now declares an
idempotent `destroy()` operation; custom backend implementations must implement
the corresponding resource kind and explicit lifetime.

Shared binding entries accept renderer buffers, textures, samplers, or a
`BufferBindingRange` whose `buffer` is an `IRenderBuffer`. Replace raw native
binding entries with resources from the same owner. After device or context
restoration, recreate resources instead of reusing retired facades.

See the [renderer contract](../contracts/renderer.md).

## Analytical Ambient and Probe SH

Custom frame producers must remove `FrameContext.shCoeffs` and supply only probe
radiance through `FrameContext.shAmbientCoeffs`. Analytical ambient irradiance
remains separate from probe SH; custom shaders must add its diffuse contribution
independently of SH enablement, localized probe blending, and probe Fresnel.

Remove uses of the internal `Renderer.shCoeffs` and `setSHCoefficients()` bridge.
Author analytical lighting through scene lights and probe radiance through
`LightProbe.sh`. `Renderer.shAmbientCoeffs` now returns a detached diagnostic
snapshot; mutating it does not author lighting.

WebGL integrations must upload global probe SH through the scene uniform array.
The internal global coefficient texture uploader and its
`webgl-sh-ambient-texture-*` diagnostics have been removed; localized probe
coefficient textures retain their existing upload path.

Analytical probe captures now convert uniform ambient irradiance to radiance
with `E / PI`. Re-capturing affected probes produces lower ambient radiance
consistent with the analytical light units.

See the [lighting contract](../contracts/lighting.md) and
[renderer contract](../contracts/renderer.md).

## Fog Rendering

Remove `FogOptions.application` from fog configuration. `FogPass` now always
executes in the post-process stack; scene-mode fog is no longer supported.
The default post-process falloff, color, density, strength, order, and alpha
behavior remain unchanged. Configurations that previously selected scene mode
must account for screen-space depth and the later fog composition order,
especially when rendering transparent surfaces and particles.

Custom WebGPU scene and particle integrations must remove the frame-group fog
uniform at binding `4`. Other frame binding numbers remain unchanged. Custom
WebGL scene and particle integrations must remove `uFogParams0` and
`uFogParams1`; the dedicated fog post-process shader retains its own uniforms.

The unused `webgl.part.postProcessStubFragment` source is no longer available.
Use dedicated post-process passes instead of requesting the combined placeholder
shader.

## Texture Sampling Color Space

Remove uses of `Texture.formatExplicit`; current format and source encoding
determine native sampling regardless of how the format was initialized.

GPU color texture samples now arrive in linear RGB through native texture formats.
Remove shader-side source sRGB decoding and the removed per-texture decoding
uniforms from custom integrations. Display-output encoding remains separate.

Byte color textures default to `rgba8unorm-srgb`; linear byte textures use
`rgba8unorm`. Floating-point sources default to HDR. An explicit format without a
`colorSpace` now infers source encoding from that format: non-sRGB integer and
normalized formats imply linear data. Specify `colorSpace: "sRGB"` when uploading
sRGB source bytes through a compatible explicit non-sRGB format.

Material data slots use non-sRGB sampling formats. Custom `ShaderMaterial`
bindings retain their `linear` override by selecting the native sampling resource,
without shader decode constants. An sRGB source without a compatible sRGB format,
or a backend fallback that loses sRGB decoding, now throws instead of relying on
shader conversion. Import current shared WGSL declarations. The background
parameters now occupy 16 bytes. The environment header places the maximum mip
level at offset `12` and SH coefficients at offset `16`; its complete buffer is
4,128 bytes. Remove obsolete decoding-field padding from custom environment
layouts. Material transform vectors retain their existing aligned layout.

See the [material contract](../contracts/materials.md).

## WebGPU Parameter Uniform Layouts

Custom integrations must adopt the compact parameter sizes listed in the
[WebGPU contract](../contracts/webgpu.md). Denoiser and SSRF trace buffers now
contain twelve scalar words, and SSGI trace buffers contain sixteen. Animation
parameters contain six scalar words in both scene and shadow consumers.

Remove unused tail padding from gamma, tone-mapping, presentation, occlusion,
and SSR composition buffers. These standalone uniforms may occupy fewer than
16 bytes. The IBL prefilter buffer remains 32 bytes, but its source mip count
moves to byte offset `24` and its zero padding moves to the final word.

Replace `writeSSGIDenoiseParams()` in tooling with `resolveSSGIOptions()` to
inspect normalized settings. The obsolete eight-float packing helper has been
removed; GPU SSGI denoising uses the shared denoiser's 48-byte parameter block.

## Probe Capture Dirty Reason

Replace the removed `reflection-probe` dirty reason and
`RENDER_DIRTY_REASON_MASK["reflection-probe"]` with `probe-capture` and
`RENDER_DIRTY_REASON_MASK["probe-capture"]`. Probe capture progress and completed
reflection capture writeback now share this reason. The removed name has no
compatibility alias and follows the normal unknown-reason fallback.

## Post-Process Dirty Reason

Replace `postfx-light`, `postfx-standard`, and `postfx-cinematic` dirty reasons
with `postfx`. Replace their `RENDER_DIRTY_REASON_MASK` entries with
`RENDER_DIRTY_REASON_MASK.postfx`; `RENDER_DIRTY_GROUP.postfx` now contains only
that mask. The remaining built-in reasons are packed contiguously:

| Reason | Previous bit | Current bit |
| --- | --- | --- |
| `decal` | `16` | `12` |
| `probe-capture` | `17` | `13` |
| `render-target` | `18` | `14` |

Other built-in mask values retain their previous bit positions. The removed
names follow the `unknown` fallback.

`Renderer` continues to replay the complete scene and post-process chain and
reset temporal history for `postfx`.

Post-process schedules contain placement and order only. Remove incremental
metadata and secondary pass registrations from callers.
`PostProcessSchedule.incremental`, `PostProcessIncrementalMetadata`,
`PostProcessGrade`, `GAMMA_PASS_INCREMENTAL`, and `TONE_MAPPING_PASS_INCREMENTAL`
are removed. Register logical passes with `renderer.postProcess.registerPass()`.
Remove legacy calls to `registerPostProcessPass()` and
`unregisterPostProcessPass()`. Remove the post-process snapshot from scene
preparation inputs. Remove
`PostProcessPassResult.preservesOutsideDirtyTiles`; enabled effects always
produce full-frame output coverage.

The unused `IncrementalDirtyRect` type and `isPostProcessPassStage()` helper are
removed. Logical effect IDs are not frame stages; use the frame pipeline's
registered stages for stage queries.
`getEnabledCustomPostProcessPassIds()`, `hasEnabledCustomPostProcessPass()`, and
`PostProcessPassRegistrySnapshot.hasEnabledCustomPass()` are also removed.
Enumerate enabled passes with `snapshot.getEnabledPasses()` and filter or test
`!resolved.pass.builtIn` to query custom passes. Read each resolved pass's `id`
when IDs are needed.

When post-processing is supported and any pass is enabled, the renderer reconstructs the complete
scene and runs the complete enabled chain. Disable all post-process passes to
retain incremental scene coverage. Full coverage for enabled post-processing
alone preserves valid temporal history.

See the [renderer contract](../contracts/renderer.md) and
[post-process contract](../contracts/postprocess.md).

## Incremental Dirty Reasons and Pipeline Stages

Remove calls to `registerRenderDirtyReason()`, `unregisterRenderDirtyReason()`,
and `getDefaultIncrementalRegistry()`, along with uses of
`renderer.pipeline.incremental`, `registerDirtyReason()`, and
`unregisterDirtyReason()`. Pass a matching built-in reason to
`renderer.requestRender()` or `scene.invalidate()`. Use either method without a
reason to request the `unknown` fallback, which redraws the full frame and resets
temporal history. Unrecognized names follow the same fallback.

Remove imports and type annotations for `IncrementalDirtyReasonDescriptor`,
`IncrementalFramePassDescriptor`, and `RenderPipelineStageIncrementalOptions`
when removing the corresponding registrations and stage options.

Rebuild stored masks from reason names using `renderDirtyReasonToMask()` after
mapping legacy names to their replacements. A numeric mask alone cannot
distinguish the old and current layouts. Bits `12` through `14` have been
reassigned, and bits `15` through `31` are unrecognized by the renderer.

Keep custom stages registered through `renderer.pipeline.registerPipelineStage()`.
Remove `incremental.order` from stage registrations and use `dependsOn` to
order stages. Incremental plans select built-in start stages. Request a full
redraw to run an eligible custom stage that a partial frame would skip.

Remove `incrementalRegistry` from the constructor options for `RenderPipelineRegistry`.
Remove calls to `IncrementalFramePlanner.plan()` and imports of
`IncrementalFramePlanner`, `IncrementalPlanInput`, and `IncrementalPlan`.
The renderer determines coverage during frame preparation. For the applied
start stage, reason mask, and temporal-history decision, read `result.incremental.plan`
from `await renderer.renderFrame(nowMs)`.

See the [renderer contract](../contracts/renderer.md).

## Post-Process Implementation Ownership

Replace `PostProcessPass.getImplementation(backendType)` calls with
`pass.getImplementationFactory(backend.profile.id)?.(backend)` in tests or
custom backend integrations that construct implementations directly. Retain the
returned instance and explicitly call its `invalidate()` or `destroy()` hooks
as needed. Renderer-managed passes already use backend-owned instances.

`PostProcessPass.invalidate()` and `destroy()` retain their lifecycle change
notifications. Remove backend selector arguments from these methods and from
registry `invalidatePasses()` and `destroyPasses()` calls. These logical
notifications do not invalidate or destroy implementation instances.

See the [post-process contract](../contracts/postprocess.md).

## Scene and ECS Projection

Use scene nodes directly for rendering, interaction, animation, physics, and
prefab instantiation. Applications that need an ECS projection create and own
an `experimentalECS.ECSWorld`:

```ts
const world = new experimentalECS.ECSWorld(scene);
const entity = world.getEntityByNode(node);
```

Replace `scene.ecs` with the application-owned world and `node.entityId` with
`world.getEntityByNode(node)`. Call `world.destroy()` when finished.

- Bind animation through `AnimationMixer.bindNode()`.
- Pass nodes, body handles, or body ids to physics runtime methods.
- Treat `NodePrefab.instantiate(scene)` as returning the cloned root `Node`;
  resolve its entity through the optional world when needed.

See the [ECS projection contract](../contracts/ecs.md).

## Interaction

Replace `InteractionManager` with `InteractionController` and attach it through
`attach(scene, camera, physicsSystem?)`. Replace ECS component registration
with `controller.interactables.set(node, interactable)`, using `Interactable`
instead of the deprecated `InteractableComponent` alias.

Use `getSelection()` for the primary node, `getSelectedNodes()` for the full
selection, and `InteractionState` for outlines, drag rectangles, and gizmo UI.
See the [interaction guide](../public/interaction.md).

## Mesh Vertex Colors

Remove `IVertex.color` and `IPrimitiveGeometry.colors` from authored geometry.
`MeshAsset.fromFaces()` ignores per-vertex color input, and `GLTFLoader` ignores
`COLOR_0`. Use material colors or textures for surface color.
`RGBA` is no longer re-exported by the mesh modules; import it from the package
root instead.
See the [geometry contract](../contracts/geometry.md) and
[loader contract](../contracts/loaders.md).

## Mesh Morph Weights

`MeshAsset.defaultMorphWeights` and the second `MeshAsset` constructor argument
are removed. Pass initial weights to `MeshInstance` instead:

```ts
const mesh = new MeshAsset(primitives);
const instance = new MeshInstance({ mesh, morphWeights: initialWeights });
```

Without `morphWeights`, a new instance allocates zero weights for every
primitive's morph targets. `GLTFLoader` initializes loaded instances using
mesh weights and node overrides. Reusing only a loaded instance's `mesh` does
not preserve its pose; pass its `morphWeights` explicitly or clone the instance
or prefab. Supplied and cloned weights are copied into independent arrays.
See the [geometry contract](../contracts/geometry.md) and
[loader contract](../contracts/loaders.md).

## WebGPU Frame Uniforms

Custom WGSL using frame uniforms must adopt the new layout without legacy
field aliases. `FrameCameraUniforms` now contains four unjittered matrices:
`viewProjection`, `prevViewProjection`, `inverseView`, and `inverseProjection`,
followed by `jitterNdc` and `prevJitterNdc`. Replace `cameraPosition` and
`environmentBasis*` with the inverse-view columns and shared camera helpers.

Move ambient color, light counts, and clustered enablement reads to
`frameLights`; shadow enablement to `frameShadows`; and SH/IBL state
to `frameEnvironment`. Counts and flags use `u32`. Background texture formats
provide linear samples directly. Existing binding numbers remain stable,
but buffer sizes and offsets change. Import the shared frame declarations
instead of copying their layouts into custom shaders.

The camera declaration and math helpers use the `ignis/webgpu/frame-camera`
import. Helpers take only the matrices and jitter required by the operation:

```wgsl
#import <ignis/webgpu/frame-camera>

let worldPosition = cameraReconstructWorldPosition(
	frame.inverseView, frame.inverseProjection, frame.jitterNdc, uv, linearDepth
);
```

Use `ignis/webgpu/frame-uniforms` for the light, shadow, and environment
declarations in shader compositions that provide the shared light-data types.

Backend frame packers accept separate camera/light/shadow/environment inputs
and return `ArrayBuffer`, with an optional reusable writer. The old combined
`WebGPUFrameUniformInput` and packed option vectors have been removed.
See the [WebGPU contract](../contracts/webgpu.md) and
[binding reference](../reference/webgpu-bindings.md) for the complete ABI.

## Shadow Sampling Quality

`ShadowSamplingSettings` now contains only `quality`, with supported values
`"low"`, `"medium"`, and `"high"`. Shadow filter selection and strength moved
to top-level shadow-map options. There is no compatibility adapter for removed
sampling fields.

```ts
scene.shadows.createCascaded({
	filterMode: "pcss",
	sampling: { quality: "high" },
	strength: 0.9,
});
```

Migrate an old positive `sampling.radius` to `filterMode: "pcss"`; otherwise
use `"pcf"`. Move `sampling.strength` to `strength`. Approximate old sample
budgets as `<= 4` to `"low"`, `<= 8` to `"medium"`, and larger budgets to
`"high"`. Custom PCF radii, PCSS radii, filter counts, and blocker-search
counts no longer have exact equivalents because the built-in filters now use
fixed cross-backend quality presets.

## Shadow Backend Profiles

`RenderBackendProfile.shadow` and `IShadowBackendCapabilities` are removed.
Backend profiles continue to advertise general shadow support through
`BackendCapabilities.shadows`, but they cannot configure light-type limits,
filter support, shadow budgets, transmission, or shadow planning.

Remove the `shadow` property from custom backend profiles. `ShadowPlanner` now
selects fixed policies for built-in backend identifiers and a fixed
cross-backend policy for custom identifiers. There is no compatibility adapter
or custom shadow-policy registration API.

## Environment Lighting Ownership

Environment spherical harmonics projection and specular prefiltering are
explicit application or tooling operations. `Renderer` no longer schedules an
environment update stage or exposes environment bake/update methods.

Replace renderer-owned environment updates with:

- `projectEnvironmentTextureToSH(...)` for spherical harmonics coefficients.
- `IBLPrefilter` or `prefilterEnvironmentIBL(...)` for specular mip chains.
- Explicit assignment of the generated data to the target probes.
- `renderer.requestRender("lighting")` after replacing probe data.

The removed surface includes `Renderer.setEnvironmentIBLUpdateOptions`,
`Renderer.getEnvironmentIBLUpdateOptions`,
`Renderer.requestEnvironmentIBLUpdate`,
`bakeEnvironmentIBLFromEnvironmentMap`, and `EnvironmentIBLBake*` types.

`IBLPrefilter` accepts its backend through `service`. Positional sources,
`IBLPrefilterBackendSource`, `IBLPrefilterSourceOptions`,
`IBLPrefilterOptions.backend`, `IBLPrefilterOptions.computeSource`, and direct
WebGPU compute sources are removed.

## Mesh Bounds Mutation

`MeshAsset` no longer observes direct primitive-array mutation or polls
`IPrimitive.geometryVersion`. Primitive arrays are readonly snapshots and each
primitive belongs to one mesh asset.

Replace direct mutations with the owning asset API:

```ts
mesh.addPrimitive(primitive);
mesh.setPrimitives(primitives);
mesh.setPrimitiveGeometry(primitive, replacementGeometry);

primitive.geometry.positions[0] = nextX;
mesh.markPrimitiveGeometryDirty(primitive);
```

Use `replacePrimitive` and `removePrimitive` for other structural changes.
Direct writes to `mesh.boundingBox`, `mesh.boundingSphere`,
`primitive.geometryVersion`, and the `mesh.primitives` array are no longer
supported.

## WebGL Context Work

WebGL frame lifecycle operations, warmup, environment prefiltering, maintenance,
and custom render-target readback share the backend context work queue.
Applications must wait for an active renderer frame to finish before requesting
custom render-target readback.

## Material Shading

Rename `BasicMaterial` imports and constructor calls to `FlatMaterial`.
For direct material-module imports, rename the module to `FlatMaterial` and
the parameter type to `FlatMaterialParams`. Update checks for the built-in
`type` value from `"Basic"` to `"Flat"`, including checks on `Material`
instances constructed without an explicit `type`.

Replace removed vertex-lit material instances with `PhongMaterial`. The
`diffuse`, `specular`, `ambient`, and `shininess` parameters remain supported.
Use `ShadingModel.Phong` for generic material authoring and `LitShader` with
`BlinnPhongStrategy` for internal Software shader integrations.

## WebGL Physical Lighting

Require WebGL2 with `EXT_color_buffer_float`, a successful `RGBA16F`
framebuffer-completeness probe, and linear filtering for half- or full-float
textures. Handle `WebGLCapabilityError` from `WebGLBackend.initialize()` when
these requirements are unavailable; there is no `RGBA8` scene-radiance fallback.
Inspect `Renderer.getDisplayOutputState()` for actual display output, since
internal HDR support does not guarantee HDR presentation.

- Treat one world unit as one meter, including light ranges, material
  thickness, and attenuation distance. Retune point and spot intensities for
  inverse-square falloff; the default intensity remains `1`.
- Remove compensating probe-capture intensity multipliers and application-side
  `PI` corrections for SH. Use the units in the
  [lighting contract](../contracts/lighting.md#units-and-world-scale).
- Retune Phong highlights for energy-normalized Blinn-Phong.
  `PhongMaterial.specular` defaults to `{ r: 56, g: 56, b: 56 }` for roughly
  four-percent linear dielectric reflectance. Provide light, environment,
  probe, or emissive radiance where older scenes relied on an ambient floor.
- Split materials or reduce active maps when warmup or drawing reports
  `material-texture-unit-overflow`; active glTF/KHR maps consume texture units.
- Review scenes with mixed alpha and transmission layers: mesh transmission
  uses sorted composition with a scene snapshot before each transmissive
  packet rather than weighted OIT.

See the [WebGL contract](../contracts/webgl.md).

## Post-Process Execution Declarations

Custom post-process implementations describe color, G-buffer, history,
transient, backend-shared resources, and frame requirements through one
`describeExecution()` result.

Migrate resource behavior away from graph metadata, context-binding metadata,
and descriptor-specific methods. Use the fixed declaration-checked resource
accessor during execution. There is no compatibility adapter for the removed
metadata and pass-ID execution paths.

## Shader Directive Runtime

Directive processing is owned by `ShaderRuntime`, `ShaderDirectiveStage`, and
`ShaderBackendCompileStage`. Replace `preprocessEngineShaderDirectives(...)`
and `ENGINE_DIRECTIVE_RUNTIME` with the staged runtime API.

`ShaderRule` supports `transform` and `replace`; source maps may carry
`schemaVersion` and optional column spans. Runtime caches are memory-only, so
persisted cache migration is unnecessary.

The cross-backend `ShaderDirectiveProfileRegistry`,
`DEFAULT_SHADER_DIRECTIVE_PROFILE_REGISTRY`,
`createDefaultShaderDirectiveProfileRegistry()`, and registry completeness
assertion are removed. Construct `ShaderBackendCompileStage` with one composed
backend-owned `profile`. Injection scripts must declare an argument schema;
backend directive hooks remain additive and may not replace profile modules.

Built-in engine injection scripts are removed. Custom shader integrations must
not invoke `ignis/material/uniform-block`,
`ignis/material/texture-binding`, `ignis/postprocess/luma`,
`ignis/postprocess/fxaa`, or `ignis/postprocess/volumetric`.
`ShaderMaterial.uniformBindings` and `textureBindings` now produce
backend-owned generated source blocks automatically. Shader chunks using those
bindings must remove matching manual uniform, sampler, binding, and helper
declarations. Generic hook-provided `ShaderInjectionScript` values remain
supported.

Custom material UV selection is resolved during shader source generation.
The `webgpu.material.textureHelpers` and `webgl.material.textureHelpers` source
keys are removed, and `ignisSelectShaderMaterialUv` is no longer injected.
Custom chunks can use the existing per-binding `ignisSampleTexture_<token>`
and `ignisSampleTextureLevel_<token>` functions with their existing parameters,
or select their UV parameter explicitly.

Remove `webglUniform` from `ShaderMaterial` texture bindings. WebGL sampler
names are generated from the binding name: for example, `noise-map` becomes
`uShaderTex_noise_map`. Update GLSL that uses a former custom sampler name to
use the generated name or the corresponding `ignisSampleTexture_<token>`
helper. Numeric uniform bindings retain their `webglUniform` option.

Remove `ShaderMaterialParams.glslToWgsl`, the `glslToWgsl` getter,
`setGLSLToWGSL()`, and imports of `ShaderMaterialGLSLToWGSL`. WebGPU chunks now
require `backend: "webgpu"` and `language: "wgsl"` for every shader stage.
Convert existing GLSL sources outside the material runtime or provide WGSL
directly. WebGL requires separate chunks with `backend: "webgl"` and
`language: "glsl"`; it no longer borrows `webgpu` GLSL chunks. Existing WGSL
MRT-to-single fragment fallback and optional depth-fragment behavior remain.

## Software Backend Lifecycle

`SoftwareBackend` participates in the same attach, initialize, frame
transaction, abort, restore, and destroy lifecycle as the GPU backends. Illegal
lifecycle calls now throw, and failed frames do not publish temporal or
post-process history.

The package-root `Rasterizer` export is removed without a public replacement.
Applications render through `Renderer` configured with `SoftwareBackend`.

## Renderer Construction

Renderer construction now uses
`new Renderer(canvas, backend, camera?, options?)`. Move `canvas`, `backend`,
and the optional initial `camera` out of the former single options object.
`RendererOptions` now contains only optional renderer configuration.

Use `renderFrame(nowMs)` for a manually scheduled frame and `renderLoop()` for
continuous rendering instead of the deprecated `renderScene(nowMs)` alias.

## Compute Runtime Sources

Keep the `WebGPUBackend` used to construct the renderer and pass it directly
to `ComputeRuntime`. Replace `Renderer` and `{ backend }` wrapper inputs with
that backend. See the [compute runtime guide](../public/compute-runtime.md).

## Software HDR Color Pipeline

The Software backend color pipeline is now normalized linear RGBA32F. This is
a breaking rendering change: lighting and post-process intermediates are no
longer byte-scaled, radiance above `1.0` is preserved, and previous Software
screenshots or exact RGBA8 pixel values are not expected to match.

`FrameAttachments.pixels` remains available as an RGBA8 presentation and
diagnostic preview, but is no longer authoritative scene color. Custom
Software post-process implementations must replace direct access to that
buffer with the declaration-checked `context.resources.color` accessor. TAA
or other custom histories that represent color should use float resources and
must not clamp HDR radiance to `1.0`.

Continue using `RendererOptions.displayOutput`, `setDisplayOutput()`, and
`getDisplayOutputState()`. Software now attempts Display-P3 Float16 Canvas 2D
HDR for `"auto"` and `"hdr"`; unsupported browsers and non-HDR displays safely
fall back to SDR. Callers handling fallback reasons should accept the new
`canvas-hdr-output-unsupported` value.

## Screen-Space Global Illumination

WebGPU SSGI uses depth-based ray marching, independent temporal history, and
depth/normal-aware denoising. Remove legacy gather-mode configuration and pass
the current world-space distance and thickness settings directly. WebGL,
Software, and orthographic WebGPU cameras do not execute SSGI.

## Screen-Space Ambient Occlusion

Retune GPU SSAO settings authored in pixel units to view-space distances.
`SSAOOptions.radius` defaults to `0.65` and `bias` to `0.025` on every backend.
Keep bias well below the radius. See the
[post-process contract](../contracts/postprocess.md#ambient-occlusion).

## WebGPU Forward Rendering

WebGPU uses forward scene shading in single-target, color-only, and MRT modes.
Remove `WebGPUBackendOptions.enableDeferredLighting` and the `ShaderMaterial`
properties `deferredLighting`, `fragmentDeferredEntryPoint`,
`fragmentDeferredBaseEntryPoint`, and `fragmentDeferredExtensionsEntryPoint`.
Replace deferred fragment chunks with `stage: "fragment"` chunks whose `mode`
is `"single"` or `"mrt"`. WebGPU chunks must contain WGSL.

MRT fragments write lit `sceneColor` at location `0`, followed by
`gAlbedoAlpha`, `gNormalRoughMetal`, `gEmissiveOcclusion`, and `gMotionDepth`
at locations `1..4`. Remove extension replay entries, material-word packing,
and extension texture bindings. See the
[WebGPU contract](../contracts/webgpu.md#forward-scene-rendering) and
[bindings reference](../reference/webgpu-bindings.md#post-process-mrt-attachments).

Projected `Decal` objects remain available for Software rendering. WebGPU and
WebGL ignore them; select `SoftwareBackend` when projected decals are required.
Software receiver matching uses the complete unsigned 32-bit `renderLayers`
and `receiverLayerMask` masks. Higher layer bits are no longer truncated.

## Shadow Definitions and Planning

The supported built-in authoring workflows are
`scene.shadows.createSingle`, `createCascaded`, and `bind`. Paged shadows
(`createPaged`, `PagedShadowMap`, option types, shaders, and backend implementations)
have been removed completely. Applications must migrate directional definitions to
`createCascaded` and other definitions to `createSingle` as appropriate.

Built-in shadow objects are definition facades; backend-native textures are
owned by the attached backend runtime.

Direct assignment to `enabled`, `size`, `priority`, `bias`, and `sampling`
remains supported and now invalidates the scene. Prefer `shadow.update({...})`
when changing multiple settings so the scene is invalidated once.

`ShadowMapRegistry`, `scene.shadows.registerMapType`, external
`ShadowMapBase` subclassing, `ShadowConfig`, `ShadowRenderSet`, and
`Renderer.shadowMaps` are removed. Migrate applications to built-in
`scene.shadows` definitions; custom backends must consume immutable
`ShadowFramePlan` directly. There is no compatibility adapter or transition
window.

## Scene Transforms and Environment Background

`Renderer.features.worldMatrix` and `FrameContext.worldMatrix` are removed.
Author scene-wide transforms on a parent scene node instead.
`Renderer.features.enableEnvironment` and
`RendererFeatureRequest.enableEnvironment` are removed. Use
`scene.environment.backgroundEnabled` to control background rendering;
`scene.environment.lightingEnabled` continues to control environment lighting.

## Material Unlit Shading

`Renderer.features.enableLighting` and `RendererFeatureRequest.enableLighting`
are removed. Applications that previously disabled lighting globally on
`Renderer.features` must configure unlit materials directly with `UnlitMaterial`
or `ShadingModel.Unlit`.

For an existing `PBRMaterial`, assign `material.shading = ShadingModel.Unlit`
to retain its linear `albedo` and `emissive` factors, plus its base color and
emissive textures and UV channels.
Unlit shading ignores the authored transmission factor and map until the
material is switched back to `ShadingModel.PBR`.

Custom WebGPU scene integrations must remove `FrameLightUniforms.lightingEnabled`;
`clusteredLightingEnabled` now sits at byte offset `32`, while `directionalLights`
retains byte offset `48` and the `FrameLightUniforms` buffer remains `1,712`
bytes. Custom WebGL scene integrations must remove `uEnableLighting`.

See the [lighting contract](../contracts/lighting.md) and
[WebGPU contract](../contracts/webgpu.md).

## Related Documents

- [Renderer guide](../public/renderer.md)
- [Renderer contract](../contracts/renderer.md)
- [Lighting contract](../contracts/lighting.md)
- [Shader contract](../contracts/shaders.md)
- [Post-process contract](../contracts/postprocess.md)
- [WebGL contract](../contracts/webgl.md)
