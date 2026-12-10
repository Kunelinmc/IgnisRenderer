# Rendering Architecture

This document explains the cross-backend frame pipeline, data conventions, and
ownership boundaries. Normative rendering, shader, material, lighting, and
post-process behavior lives in the linked contracts.

## Frame Flow

```mermaid
flowchart TD
	A["Resolve renderer features"] --> D["Run animation and physics simulation"]
	D --> E["Update transforms and prepare scene packets"]
	E --> P["Run particle simulation and prepare particle work"]
	P --> F["Execute ordered rendering passes"]
	F --> G["Run backend-owned post-processing"]
	G --> H["Commit and present"]
```

Applications can call `Renderer.warmup()` separately to prepare backend
resources before rendering. The regular frame pipeline starts with feature
resolution.

The renderer pipeline expresses portable intent. A backend may expand one
renderer stage into several native passes as long as the shared ordering and
transaction boundaries remain intact. WebGPU `main-opaque` owns forward scene
shading, with optional MRT attachments for post-processing. Projected decals
are applied only by Software; WebGPU and WebGL ignore them.

Shadow authoring definitions and persistent light bindings belong to
`Scene.shadows`. `ShadowPlanner` resolves them once into an immutable
`ShadowFramePlan` before backend execution. Backend shadow runtimes own physical
atlas resources and publish backend-private sampling state; they do not rewrite
the shared plan. Particle work does not contribute shadow casters or receivers;
shadow planning consumes prepared non-particle mesh submissions.
Shadow enablement is definition-owned: `ShadowMapBase.enabled` is observed by
`ShadowManager`, and no renderer feature flag independently gates the shadow
pipeline.

Within WebGPU, `WebGPUShadowRuntime` coordinates the atlas allocator and caster
renderer directly. The allocator owns reusable depth and transmittance textures;
the caster renderer owns pipelines, draw resources, and command encoding.
`WebGPUShadowFrameModule` connects this runtime to the internal frame graph.

Before the frame plan is created, `FrameCoordinator` composes prepared scene
work, subsystem render intent, post-process intent, and resolved render support
into backend-neutral `FramePassRequirements`. The default pipeline consumes
that snapshot and does not branch on backend identifiers or capability objects.

## Data Conventions

IgnisRenderer uses a right-handed world, linear-light shading, and explicit
CPU-to-GPU matrix packing. The rendering contract owns the exact coordinate,
matrix, vertex-layout, texture-decoding, and color-domain requirements.

The data path is:

```mermaid
flowchart LR
	M["Scene and material data"] --> P["PreparedScene submissions and view packets"]
	P --> B["Backend resource views"]
	B --> S["Backend shaders or software kernels"]
	S --> C["Linear scene color"]
	C --> PP["Post-process color-domain plan"]
	PP --> O["Display output"]
```

Backend-specific packing is private, while logical semantics such as position,
normal, motion, roughness, metallic, and specular remain explicit at shared
boundaries.

Prepared mesh work is split into two layers. A camera-independent
`DrawSubmission` resolves authoring objects into narrow source, geometry,
instance, material, deformation, bounds, and pass bindings. A `DrawPacket`
references one submission and adds only view-dependent sorting state. Published
submissions are readonly and may be shared by packets for different cameras;
packets themselves are owned by one camera view.

Shadow caster and transmitter membership is camera-independent prepared-scene
state and is represented by `DrawSubmission` collections. Shadow planning and
backend shadow runtimes consume those submissions directly. They must not wrap
shadow work in a `DrawPacket` with a main-camera `sortDepth`; a shadow pass that
needs ordering must derive it from its own light or slice view.

`PreparedSceneBuilder` is the resolution boundary for `MeshInstance`,
`MeshAsset`, and primitive authoring state. Backends consume resolved bindings
and must not recover scene or mesh ownership from geometry resource identity.

`TextureFormat` and backend-neutral `TextureFormatInfo` metadata are owned by
`src/core/TextureFormat.ts`. Backend-specific format capabilities and storage
costs remain in their owning backend modules.
Texture resource resolution combines source encoding with the sampling role to
choose native color or data formats. GPU material and environment shaders consume
linear color samples directly; Software retains decoding in its CPU path. The
material contract defines format pairing, unsupported inputs, and fallback rules.

WebGL uses a strict internal HDR pipeline and may present Display HDR when the
browser exposes a verified floating-point drawing buffer. Scene, post-process,
OIT, and transmission intermediates retain linear `rgba16float` radiance until
display conversion. Chromium implementations with `drawingBufferStorage()` may
present through an `RGBA16F` Display-P3 drawing buffer; other implementations
retain the same internal HDR pipeline and fall back to SDR presentation. A
backend that cannot create and linearly filter the internal resources is
unavailable rather than a different normalized-color renderer.

## Shader Ownership

Shader sources are stored by backend applicability under `src/shaders/`.
Runtime transformation and source mapping are owned by the shader runtime;
scene, material, post-process, and backend services own their pipeline and
binding integration. TypeScript orchestration references shader assets instead
of embedding long source strings.

Each GPU backend declares shader compositions, their assets, specialization
rules, and directive-profile inputs in a pure-data manifest. Each pass or
service references its standalone shaders by path. The browser build turns
those references into lazy imports in their owning modules. WebGL initialization
and its consumers share definitions for preloaded shaders. WebGL fullscreen
slots prepare optional effect fragments on demand.
`ShaderSource` owns loading, composition, and caching. Backend services
derive specialization parameters but must not rewrite built-in shader text.

WebGPU scene shader assets are composed at complete function boundaries. The
scene entry function prepares shared fragment data and passes it explicitly to
the Phong and PBR shading functions. Material-specific lighting remains in its
own shader asset, including direct-light evaluators and surface input types.
Lighting helpers used across materials remain in common shader assets.

WebGPU scene, planar-reflection composite, and shadow vertex stages share
morph and skinning logic through `common/animation.wgsl`. Each consumer owns
its bindings and pose selection; the shadow variant evaluates positions only.

Built-in WebGPU depth prepasses also evaluate current positions only. Their
camera, geometry, and alpha-coverage bindings are prepared independently from
scene lighting materials. `WebGPUDrawResourceCache` owns object transform history,
scene and depth model bindings, material snapshots, and shared material buffers
under one frame lifecycle. Each draw record owns its transform history, one
aligned slot in a shared object-uniform arena, fixed solid/wireframe binding
slots, and depth binding. Compatible scene bindings are shared by material
snapshot, animation payload, morph buffers, and arena. They share one usage
frame and whole-record eviction. Object updates compare current inputs with the
packed uniform payload and retain only the previous transform as separate
history.
Each material record tracks revision refresh and its solid/wireframe snapshots;
each resolved material record holds its snapshot inputs and lazy GPU buffer set.
Scene and static bindings hold the record directly; the draw resource cache owns
reference counting and disposal. Animation buffers remain
borrowed from `WebGPUAnimationPayloadPool`.
Prepared draw commands carry explicit binding slots so submission does not
assume that group `2` always contains lighting resources. Custom depth shaders
continue to use the scene material ABI.

Directive profiles follow the same ownership boundary. Prepared static bases
provide asset-backed include modules, while each backend instance contributes a
capability-resolved overlay. Backend material compilers may add structured
generated source blocks between directive expansion and runtime validation.
The generic shader runtime composes and executes supplied inputs but does not
construct WebGPU, WebGL, or Software profiles or material ABI declarations.

## Lighting and Materials

Prepared scene lights are normalized into backend-appropriate views before
feature runtimes consume them. Clustered lighting, probes, shadows, materials,
and environment IBL retain separate state owners while sharing explicit scene
and shader data contracts.

The material subsystem resolves PBR lobes, volume, and effective texture use
for each material. WebGL and WebGPU derive their material variants
from this shared snapshot, which also records authored texture presence. WebGL specializes programs from effective features. WebGPU specializes
built-in PBR fragment pipelines with WGSL override constants and shares the
shader module across those pipelines. Material flags are derived from factors
and texture references. Numeric bit encodings belong to backend packing.

Reflection probes own their derived caches. Frame transform synchronization
and warmup preparation share the lighting runtime's cache refresh function;
the renderer facade does not expose this subsystem operation.

Environment prefiltering is a standalone workflow owned by `IBLPrefilter` and
its CPU, worker, WebGPU, or WebGL executor. GPU executors consume generic
backend capabilities: WebGPU compute or WebGL auxiliary raster work. Backends
must not construct or register IBL-specific executors. Renderer frame
scheduling does not own environment bake work.

Public analytical lights share meter-based geometry and physical-unit
semantics across backends. SH stores radiance; the consuming BRDF owns the
Lambertian `1 / PI` factor. Frame-global SH aggregates probe radiance separately
from analytical ambient irradiance. Backends add ambient diffuse independently
of probe selection and the probe BRDF response. WebGL transmissive packets remain
sorted scene work: the frame graph snapshots accumulated scene color before each packet so
nearer surfaces can refract already-composited farther transparent surfaces.

## Post-Processing

`Renderer` owns the public post-process registry; backends own execution.
Logical pass registration owns effect configuration and order independently of
incremental scene dirty-region planning. Passes do not describe scene
dirty-region inflation or fallback policy.
`PostProcessPlanner` resolves logical order and resource declarations once per
frame. GPU backends compose the resulting subgraph into their authoritative
whole-frame graph, while Software executes the logical plan directly.
Enabled post-processing causes frame coordination to reconstruct the complete
scene and execute the full enabled post-process sequence. When all effects are
disabled, scene rendering may retain incremental coverage. Full coverage and
temporal-history invalidation are separate decisions, so ordinary full-frame
post-processing can reuse valid history.

WebGPU feature modules exchange backend-private typed frame messages during
analysis, configuration, and graph planning. Message handlers declare their
inputs and outputs when the runtime is composed; the registry validates an
acyclic dependency graph before the first frame. A module must not invoke or
retain another feature module to establish frame ordering. Cross-feature
requirements are represented as resource demands and graph dependencies.

Histories, camera jitter, color versions, and presentation participate in the
same frame transaction. Failed or skipped work is resolved by the backend
runtime without exposing a public backend graph API.

## Placement Guide

| Change | Owning area |
| --- | --- |
| Cross-backend renderer stage | `src/pipeline/` and renderer contract |
| Shadow definition or binding | `src/lights/shadows/` and shadow contract |
| Cross-backend shadow planning | `src/lights/shadows/` and shadow contract |
| Native shadow resources or graph nodes | Owning backend shadow runtime |
| Backend-private pass expansion | Owning backend runtime and backend contract |
| Cross-backend post-process pass | `src/postprocess/passes/` and post-process contract |
| Shader transformation | `src/shaders/runtime/` and shader contract |
| Material or texture semantics | Materials contract and backend resource integration |
| Lighting or probe behavior | Lighting contract and owning runtime |
| Presentation or output encoding | Backend contract and post-process color-domain plan |

## Related Documents

- [Engine architecture](engine.md)
- [Render Graph architecture](render-graph.md)
- [WebGPU architecture](webgpu.md)
- [Rendering contract](../contracts/rendering.md)
- [Shader contract](../contracts/shaders.md)
- [Post-process contract](../contracts/postprocess.md)
- [Software backend contract](../contracts/software.md)
