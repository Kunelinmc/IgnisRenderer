# WebGL Backend Contract

This document defines the current WebGL backend lifecycle, frame graph, resource ownership, execution, and compatibility behavior.

## Contract

- Incremental scene clears must reconstruct an enabled environment background
  inside the same dirty rectangles before geometry draws. Partial-frame status
  must not suppress environment planning or execution after those clears.
- Global post-process invalidation must reconstruct the full scene before
  running the post-process chain, including when a local scene edit coincides.
- WebGL scene lighting must use the forward material path. Its material G-buffer
  must serve post-processing independently of scene lighting.

### Backend lifecycle and execution

- WebGL resource facades must expose only portable resource metadata and an
  idempotent `destroy()` method. Native textures, buffers, samplers, programs,
  shader sources, pipeline descriptors, binding entries, and scope membership
  must remain in typed, context-owner-local resource tables.
- Resource resolution must reject fabricated handles, handles from another
  resource owner, destroyed handles, and handles from an expired auxiliary
  scope before issuing native commands. Context teardown must explicitly
  release outstanding native allocations and invalidate their handles.
- `WebGLTextureRegistry` must release its textures and cancel pending uploads
  when the source `Texture.dispose()` is called. When `FinalizationRegistry`
  is available, unreachable source textures and geometry resource keys must
  also release their registry-owned native resources. Context teardown must
  release all remaining resources without requiring finalization.
- Failed or stale texture uploads must release unpublished allocations while
  preserving previously cached or pending allocations that remain in use. A
  later resolve must be able to retry the upload.
- Auxiliary pipeline caching must share programs through private records while
  issuing separate scope-owned handles. Shader source and pipeline state must
  participate in cache identity without reading private fields from handles.

- Whole-frame graph compilation may reuse the previous compiled graph only
  when the complete logical frame plan is unchanged, including resource
  descriptors and physical bindings, ordered stages and dependencies, node
  payloads, post-process composition, exports, and diagnostics. The cache must
  be bounded and backend-local. Every reuse must start a fresh graph analysis
  attempt; skipped-node aliases and commit or abort state must not carry over.
- Built-in material snapshots may consume a submission's prepared material
  revision without rescanning authoring fields. Standalone material resolution
  must retain its per-frame refresh behavior. Subsequent scene preparation
  must continue to observe direct and nested material mutations.

- WebGL must execute scene-view render-target jobs inside the active frame
  context rather than through an idle-only reentrant context request.
- Each job must own isolated camera, lighting, clustered-lighting, framebuffer,
  viewport, depth, blend, and transparency state.
- Completion must restore main-frame state before later passes execute.
- Float readback rows must be normalized to top-left origin before a committed
  job ticket is published.

- `WebGLBackend` must prepare its static directive profile assets during
  initialization and compose an instance overlay after context capability
  probing. The overlay and WebGL scene-source requests must use the same
  resolved logical light limits.
- Context restoration must reuse the prepared static profile base, rebuild the
  instance overlay and directive compile stage, and invalidate context-scoped
  shader program caches before restored services are published.
- WebGL custom-material source augmentation must generate GLSL uniform,
  sampler, and sampling-helper declarations from resolved material bindings.
  It must pass generated blocks through `ShaderBackendCompileStage` rather than
  emitting engine-owned `#inject` directives.
- WebGL material ABI revision must participate in custom scene and depth-program
  cache identity. Warmup and draw-time compilation must use the same generated
  block path.

- `WebGLBackend.initialize()` must require `EXT_color_buffer_float`, a complete
  `RGBA16F` framebuffer probe, and half- or full-float linear filtering.
  Capability probing must complete before `_gl` or context-scoped services are
  published.
- A failed color-buffer probe must throw `WebGLCapabilityError` with code
  `hdr-float-color-buffer-unavailable`. A failed filtering probe must use code
  `hdr-float-linear-filtering-unavailable`.
- Context restoration must repeat the same probes. Failure must leave the
  backend context-lost and must not publish partially restored services.
- `profile.capabilities.displayHDR` must be `true`; actual Display HDR
  availability must be reported by `DisplayOutputState` after runtime probing.
- The WebGL context must use `alpha: true`, `premultipliedAlpha: true`, and
  `antialias: false` so `RGBA16F` drawing-buffer storage can be selected without
  recreating the renderer. Opaque presentation must force alpha `1.0`;
  transparent presentation must copy valid premultiplied alpha from the final
  color resource.
- Main scene and dirty-region clears must use alpha `0.0` only for transparent
  presentation. Environment background rendering must restore alpha `1.0`.
- SDR and HDR presentation shaders must safely unpremultiply for output-range
  handling and premultiply their output again. Presentation must follow the
  shared incomplete-color-domain warning contract in `docs/contracts/rendering.md`
  and must not apply missing display conversions.
- Display HDR must require `drawingBufferStorage()`, reflected
  `drawingBufferFormat` and `drawingBufferColorSpace` attributes,
  `EXT_color_buffer_float`, and a matching high-dynamic-range media query. The
  active HDR drawing buffer must use `RGBA16F` and Display-P3.
- Missing drawing-buffer APIs must use `canvas-hdr-output-unsupported`; a
  non-HDR display must use `display-not-hdr-capable`; rejected or unverifiable
  configuration must use `hdr-context-configuration-failed`.
- Display-output changes must be coalesced by the context work queue and applied
  while idle. Resize and context restoration must reapply the current requested
  output. Failed HDR configuration must restore an `RGBA8` sRGB drawing buffer.

- `WebGLBackend` must report core `profile.capabilities.sh = true`.
- `WebGLBackend` must report `profile.capabilities.clusteredLighting = true`.
- `WebGLBackend` must report `profile.capabilities.postProcess = true`.
- `WebGLBackend` must report `profile.capabilities.meshParticles = false`.
- Projected decals must be supported only by `SoftwareBackend`.
  `WebGLBackend` must ignore prepared `DecalPacket` instances without capability
  probing, receiver planning, resource allocation, decal passes, diagnostics,
  or changes to forward frame output.
- WebGL post-process support must be derived from pass-owned WebGL
  implementations.
- `WebGLBackend.extensions` must not expose `renderer.postprocess`.
- `WebGLBackend.extensions` must expose the stable
  `WEBGL_AUXILIARY_RASTER_EXTENSION` facade for scheduled application raster
  work and lighting-owned WebGL IBL prefilter execution.
- The auxiliary raster facade must remain identity-stable across WebGL context
  loss and restoration. It must reject work while uninitialized, retain a
  request only when its context-loss policy permits replay, and late-bind work
  to restored context-scoped services.
- The stable facade and scheduling policy must be owned by the WebGL extension
  owner rather than `WebGLBackend`. The context-generation raster runtime must
  be shared with custom render-target execution and owned beside, not inside,
  `WebGLFrameServices`.
- WebGL fragment IBL prefiltering must require `EXT_color_buffer_float` and
  either `OES_texture_float_linear` or `OES_texture_half_float_linear`.
- `WebGLContextWorkQueue` must serialize frame lifecycle operations, backend
  passes, fragment IBL prefilter work, custom render-target readback, warmup,
  and frame-sized maintenance.
- A frame pass or frame-end operation must reserve ownership before awaiting
  pass-boundary work. A concurrent pass must reject with `active-pass`; a
  concurrent frame-end operation must reject with `active-frame`.
- The queue must permit fragment IBL prefiltering at an active frame pass
  boundary. It must reject context work requested while a backend pass callback
  is executing and must reject idle-only work while any frame is active.
- WebGL warmup requested at a safe active-frame boundary must wait for frame
  release and execute before a subsequent frame begins. Warmup requested while
  a backend pass callback is active must reject. Each released frame must fix
  the deferred warmup batch eligible before the next frame so work enqueued by
  that batch cannot starve rendering.
- WebGL scene geometry uploads must support `immediate` and `deferred`
  scheduling. The backend enables deferred scheduling: a first-use draw
  submission whose primitive has no uploaded geometry must enqueue a budgeted
  upload request and skip drawing for that frame instead of blocking the pass.
- Deferred geometry uploads must process during frame-begin within per-frame
  upload-count and byte budgets, cache results keyed by opaque geometry
  resource identity and
  geometry version, discard queued requests whose geometry version changed,
  and preserve retry semantics for transient allocation failures. Permanent
  validation failures must cache a failure result exactly like immediate
  scheduling.
- Replacing a cached geometry version must invalidate its old cache entry before
  its native resources are destroyed or the replacement upload is queued.
- Prepared draw geometry must be consumed through its opaque resource key,
  captured data, topology, and version. WebGL must not inspect primitive
  authoring state through the resource key.
- A newly queued deferred geometry submission must notify the backend during the
  frame that skipped it. The backend must emit a render-invalidation event with
  the submission's conservative viewport-space projected bounds so the next frame
  can redraw its affected tiles without defaulting to full-frame coverage.
  Repeated lookups of the same submission in one pending request must not
  duplicate the notification.
- When deferred geometry uploads remain queued after processing, the registry
  must notify the backend again for their affected submissions so rendering
  continues until the queue drains. Scene, depth-prepass, and shadow passes
  share one geometry registry, so skipped work stays consistent across passes
  within a frame.
- WebGL resize must update desired dimensions synchronously and schedule one
  keyed, latest-wins maintenance operation. Active-frame resize must not destroy
  frame resources until frame-end or frame-abort cleanup, and the queue must
  complete that maintenance operation before the next frame begins. Frame-end
  and frame-abort settlement must not wait for unrelated idle maintenance; the
  drain order alone sequences maintenance ahead of any subsequent frame begin.
- The queue must restore the active scene framebuffer baseline after
  pass-boundary auxiliary work and the default framebuffer baseline after idle
  work. IBL execution must additionally restore pixel-pack state.
- When a frame and auxiliary work are both waiting, the queue must execute at
  most one auxiliary item between complete frames. It may drain auxiliary work
  continuously when no frame is waiting.
- Context loss must reject active context work. Pending work with a retain
  policy must remain queued and late-bind to the restored context generation;
  pending readback must reject because framebuffer contents do not survive
  restoration.
- Context loss must reject boundary waiters and pending or active warmup, and
  warmup must observe the queue abort signal between compilation and
  finalization slices. Warmup must not replay on the restored generation.
- Pending resize maintenance must not replay after context loss. Context
  restoration must initialize the restored frame services with the latest
  desired dimensions.
- WebGL fragment IBL prefiltering must use transient input, output, and
  framebuffer resources and must delete them on success, cancellation,
  context loss, or failure.
- `WebGLBackend.endFrame()` must return and settle the complete asynchronous
  present and commit operation before the context work queue releases frame
  ownership. Pending idle maintenance is not part of frame settlement; it runs
  after frame release and before any subsequent frame begins.
- `WebGLBackend.executePass({ stage: "postprocess" }, context)` must delegate
  to backend-owned post-process runtime execution.
- `WebGLBackend.endFrame()` must commit post-process histories only after the
  WebGL frame executor ends successfully.
- `WebGLBackend.abortFrame(error)` must abort post-process runtime before
  clearing WebGL frame executor state.
- `WebGLBackend.resize(size)` must invalidate post-process frame-sized
  resources before invalidating WebGL frame targets.
- WebGL context replacement must destroy the post-process resource pool before
  destroying the previous context-scoped WebGL frame services.
- `WebGLPostProcessServices` must own WebGL post-process execution contexts,
  controlled color publication, and per-frame publication state. Aborting or
  ending a frame must clear pending publication state without publishing it.
  Warmup contexts must not publish color or draw fullscreen.
- `WebGLBackend.warmup(context, options)` must use
  `BackendPostProcessRuntime.planWarmup(context)` once and reuse that validated
  declaration plan while warming post-process implementations.
- `WebGLPostProcessExecutor.createGBufferBridge(context)` must return a
  `LogicalGBufferBridge` that wraps WebGL texture handles.
- `FogPass` must provide a WebGL post-process implementation. Scene and particle
  programs must not bind fog uniforms or apply fog during shading.
- WebGL G-buffer bridge channels must report actual runtime attachment formats.
- TAA and motion history textures must be allocated and destroyed by the
  backend post-process resource pool. WebGL frame-target allocation must not
  create or destroy temporal history textures.
- When an enabled WebGL post-process implementation requires `albedo`,
  `roughness`, `metallic`, or `specular`, the backend must attempt to allocate
  a five-target material G-buffer. It must require both `MAX_DRAW_BUFFERS`
  and `MAX_COLOR_ATTACHMENTS` to be at least `5`.
- The material G-buffer must use `sceneColor`, `gMotionDepth`,
  `gNormalRoughMetal`, `gAlbedoAlpha`, and `gSpecular`. The latter three must
  expose `linear-rgb-alpha`, `normal-roughness-metallic.z/.w`, and
  `specular-color-factor.rgba` logical encodings through `LogicalGBufferBridge`.
- `gNormalRoughMetal` and `gSpecular` must use `rgba16float`;
  `gAlbedoAlpha` may use `rgba8unorm`.
- PBR `gSpecular` values must include the resolved `specularColorFactor` and
  `specularFactor`. Built-in opaque PBR, Phong, and Unlit draws may write the
  material payload; `ShaderMaterial` keeps its existing MRT compatibility path.
- WebGL scene color, motion-depth, normal/specular material data, post-process
  ping/pong/history, OIT accumulation, and transmission background targets must
  use `rgba16float`. Required float allocations must fail rather than fall back
  to normalized storage.
- The backend must validate pass dependency order per frame and must treat
  `skipPass` as an executed stage.
- WebGL custom color targets must support exact storage for `r8unorm`,
  `rg8unorm`, `rgba8unorm`, `rgba8unorm-srgb`, `r16float`, `rg16float`,
  `rgba16float`, `r32float`, `rg32float`, and `rgba32float`.
- Float custom color targets must require `EXT_color_buffer_float`; they must
  not fall back to normalized formats.
- WebGL custom depth targets must use sampleable depth textures. Supported
  formats are `depth16unorm`, `depth24plus`, and `depth32float`.
- WebGL custom targets must reject stencil formats, unsupported formats,
  attachment counts beyond `MAX_DRAW_BUFFERS` or `MAX_COLOR_ATTACHMENTS`, and
  incomplete framebuffers.
- WebGL custom render passes must set the viewport from their attachments,
	enable scissor testing when a scissor rect is set, and restore the
	frame-executor baseline state on success or failure.
- WebGL custom render passes must reject compute commands, texture copies,
  resolve targets, non-zero `baseVertex`, and non-zero `firstInstance`.
- WebGL custom vertex layouts must map public `float16x2`, `snorm16x4`, and
  `unorm16x4` formats to `HALF_FLOAT`, normalized `SHORT`, and normalized
  `UNSIGNED_SHORT` attributes respectively. This support does not change the
  WebGL scene-geometry layout.
- WebGL scene geometry must retain position and surface data in the existing
  scene stream and must place skinning data in a separate stream. Skinning
  profiles are `"static"`, `"skin4"`, and `"skin8"`; joint and weight groups
  must use shader locations `7` through `10` and floating-point shader inputs.
- WebGL geometry resources must store at most eight morph targets. Position and
  normal deltas must use separate target-major `RGBA32F` textures with one
  vertex delta per texel. Morph tangent deltas are not consumed by WebGL.
- `WebGLAnimationPayloadPool` must be context-lifetime state shared by scene,
  early-Z, shadow-depth, and shadow-transmittance consumers. It must key entries
  by `DrawSubmission.id`, retain current and previous joint matrices and morph
  weights, and resolve or upload an entry at most once per logical frame.
- A newly active or rebuilt animation payload must initialize previous data
  from current data. A changed payload must retain the former current data as
  previous, and the next unchanged logical frame must settle previous to
  current. Inactive entries must bind a context-lifetime zero texture
  immediately and release packet-owned storage after 60 logical frames.
- Animation consumers must resolve runtime payloads only through submission
  deformation binding keys and must not recompute skeleton matrices or recover
  morph weights from mesh authoring state. An active binding with a missing
  required payload must skip the packet in scene, early-Z, and shadow passes and
  emit one deduplicated diagnostic.
- WebGL GPU deformation must apply morph position and normal deltas before
  four- or eight-influence linear-blend skinning. Invalid joint indices and
  non-positive skin weights must be ignored, remaining skin weights must be
  normalized, and a zero valid weight sum must retain the undeformed input.
- WebGL scene variants must include the complete deformation profile. Depth and
  shadow variants may omit morph-normal state but must include skinning and
  morph-position state. Warmup and draw-time resolution must use the same exact
  profile.
- Scene, depth-prepass, and shadow shader specialization must be resolved by
  the WebGL shader manifest. Backend passes must not rewrite built-in GLSL.
- Animation payload, morph-position, and morph-normal samplers must use
  backend-reserved vertex texture units selected from the high end of the
  combined unit range. They must not collide with the exact low-unit fragment
  sampler layout. A packet whose required vertex textures or payload dimensions
  exceed device limits must be skipped with a deduplicated diagnostic; WebGL
  must not silently draw its base geometry.
- WebGL custom target descriptors may retain normalized multisample requests,
  but frame synchronization must reject `sampleCount > 1`; WebGL custom targets
  remain single-sampled.
- WebGL custom target readback must preserve native bottom-left row order and
  must return bytes matching the exact attachment format.
- SH lighting must use 16 coefficients. Global SH coefficients must use the
  scene uniform array; localized light-probe coefficients must use
  texture-backed data for shader sampling.
- The global SH array must contain only probe radiance. Analytical ambient
  irradiance must remain in `uAmbientColor` and must be added independently of
  global or localized probe diffuse lighting and its Fresnel response.
- Clustered lighting must be CPU-built with tile and z-slice partitioning.
- Clustered lighting must provide runtime fallback to legacy forward lighting
  when requirements are not met.
- For non-perspective cameras, clustered lighting must be disabled for the frame
  and a warning key must be emitted.
- Forward-lighting uniform budgets must clamp to `4` directional lights, `16`
  point lights, and `8` spot lights.
- `WebGLShadowRuntime` must be the sole frame-aware entry point for the WebGL
  shadow subsystem. It must consume `FrameContext.shadowPlan` and own physical
  atlas placement, reusable raster planning, and the identity-stable sampling
  state read by scene consumers. It must not rebuild
  shared projection metadata or apply backend capability fallback.
- `WebGLShadowRasterPass` must consume only a prepared
  `WebGLShadowRasterPlan`. It must not inspect `FrameContext`, light collection
  state or frame-target services, and it must exclusively
  own the shadow framebuffer, depth atlas, and transmittance atlas.
- `WebGLShadowRasterPass` must clear depth and transmittance only within each
  active atlas slice by using its scissor rectangle. It must not clear the full
  atlas before slice rasterization; an active slice without transmitters must
  still clear its transmittance region to fully lit.
- WebGL frame preparation must consume prepared shadow lights before light
  packing, prepare predictable native targets, and compile the frame graph only
  after those targets are known.
  The shadow graph node must execute only the prepared plan.
- Skinned or morphed caster and transmitter submissions must use the same current
  animation payload as the scene draw. Shadow depth and transmittance must not
  render bind-pose geometry or omit an otherwise valid animated packet.
- Shadow consumers must obtain atlas, transmittance, and availability data
  through one readonly sampling-state contract. Runtime-owned
  typed arrays must remain identity-stable and must not be mutated by consumers.
- WebGL shadow sampling must implement the shared PCF and PCSS quality presets.
  A logical bilinear comparison tap must be reconstructed from four depth
  comparisons without adding a second shadow-atlas sampler binding. Filter
  footprints must clamp to the selected atlas tile or cascade.
- Shadow frame abort must clear pending plans and active sampling availability
  while retaining reusable native resources. Missing shader programs must
  disable sampling for the frame without discarding prepared targets.
- PBR materials with `transmissionFactor > 0` must be treated as transparent
  pass submissions even when `alphaMode` is `OPAQUE`.
- Direct PBR transmission must use the same isotropic thin-surface GGX BTDF
  as WebGPU for directional, point, and spot lights, including clustered
  lighting. A Lambertian back-light term must not replace specular transmission.
  The half vector must use the light direction mirrored across the oriented
  normal, and invalid microfacet-facing configurations must contribute zero.
- Transmission GGX alpha must use squared perceptual roughness scaled by
  `clamp(2 * ior - 2, 0, 1)`, with a numerical floor of `0.0016`. Narrow aligned
  peaks must retain their normalization. Fresnel must use the transmission half
  vector. Base-color tint, metallic suppression, volume and clearcoat
  attenuation, light attenuation, and shadow visibility must remain effective.
  Exact curved-volume exits and anisotropic transmission remain outside this
  thin-surface approximation.
- Transmissive PBR receivers must orient the shadow-query normal toward the
  light. The opaque receiver's back-face shadow shortcut must not make direct
  transmitted light bypass occluders. This orientation applies only to shadow
  sampling and bias; it must not change the normal used by the BSDF.
- If any mesh packet in a frame uses transmission, the WebGL mesh-transparent
  stage must disable weighted OIT and preserve global back-to-front packet
  order. Each transmissive packet must be preceded by a copy of the current
  scene color into a dedicated mipmapped `rgba16float` background texture.
- Transmission must use the opaque linear-depth copy for a 16-step coarse ray
  march followed by four binary-refinement steps. It must use world-space
  thickness and model scale, Beer-Lambert attenuation, roughness-selected
  background mips, environment fallback for misses, and total internal
  reflection with zero transmission weight.
- A transmission draw must disable blending and output its coverage composite
  against the sampled current background so source-over blending cannot apply
  the background twice.
- A zero sheen color must not attenuate the base IBL lobe at grazing angles.
- The WebGL PBR material path must support the public specular, clearcoat,
  sheen, transmission, thickness, iridescence, and anisotropy factors and maps.
  Texture channels must follow glTF/KHR semantics: specular factor A, specular
  color RGB, clearcoat R, clearcoat roughness G, sheen roughness A,
  transmission R, thickness G, and anisotropy direction RG plus strength B.
- Built-in WebGL scene materials must resolve to one of the `pbr`, `phong`,
  `flat`, or `unlit` shading families.
  `flat` must retain a distinct shader-family identity while sharing the
  current Phong lighting-data layout and lighting behavior.
- Built-in scene and built-in depth-prepass programs must consume immutable
  material authoring data through std140 uniform blocks. Binding point `0`
  must contain `IgnisMaterialCommon`; binding point `1` must contain the active
  `IgnisPBRMaterial` or `IgnisPhongMaterial` block. Unlit programs must not bind
  a lighting-family block.
- WebGL material common state and the active lighting-family state must be
  resolved and uploaded at most once per material render revision. Scene
  planning, warmup, scene drawing, and depth prepasses must reuse the same
  resolved material snapshot. Object, animation, pass, and texture-resource
  availability state must remain outside the immutable material blocks.
- Exact built-in variants must treat material texture presence as compile-time
  state. Inactive maps must not declare samplers, allocate material transform
  slots, resolve native textures, or consume texture units. Deferred fallback
  textures and completed uploads must both provide linear color sampling through
  their native formats; replacing a fallback must not require shader decode state.
- Scene and depth variant key caches must observe mutations to caller-owned
  descriptors, including nested scene and material flags. Identity-based key
  reuse must be limited to immutable descriptors. Normalization must produce
  immutable snapshots, including nested scene and material objects, without
  freezing caller-owned inputs. Material buffer layout key caches must also
  observe mutable material variant flags. Material snapshots must publish
  immutable material variant flags so scene and depth draws can reuse layout
  keys safely.
- Resolved texture cache shortcuts must compare `Texture.format` as well as
  version, dimensions, and color-space state. Direct format changes must
  re-evaluate the native sampling format even when `Texture.version` is unchanged.
- `ShaderMaterial`, its custom bindings, and the `full` compatibility scene
  specialization must retain the individual-uniform ABI. They must not be
  required to declare Ignis material uniform blocks.
- A built-in material program that cannot obtain the required uniform-block
  bindings, block capacity, reflected blocks, or native buffers must throw
  `WebGLCapabilityError` with code
  `material-uniform-buffer-unavailable`. WebGL must not silently fall back to a
  second built-in individual-uniform path.
- Built-in PBR scene variants and their exact sampler layouts must be derived
  from the named flags returned by `resolvePBRMaterialFeatures`. Effective
  texture flags must control sampler pruning, including extension maps
  annihilated by a zero resolved factor. Exact PBR variants must use the shared
  `specular` and `volume` flags for specular customization and volume thickness.
  WebGL snapshots must not retain or
  interpret material feature or texture masks.
- The full compatibility scene specialization must remain available to
  explicit `ShaderSource` callers; semantic feature pruning applies to exact built-in material
  variants used for rendering and warmup.
- Scene variants with transmission disabled, including custom-material fallback
  variants, must omit transmission tracing and background sampling along with
  their runtime uniforms. The `full` material family must not independently
  enable code that references pruned transmission resources.
- Scene programs must own one variant-aware `WebGLSceneSamplerLayout` shared by
  warmup and all binders. If an exact collision-free layout cannot fit the
  active runtime limit, warmup or the first relevant draw must throw
  `WebGLCapabilityError` with code `material-texture-unit-overflow`; the message
  must include required, available, and all active sampler names.
- The exact `WebGLSceneSamplerLayout` must be the sole authority for scene
  texture-unit allocation. WebGL must not disable shadow transmittance or
  material samplers through fixed texture-unit thresholds. An over-budget
  exact layout must fail rather than remove an active sampler.
- WebGL frame preparation must prepare every exact built-in scene variant that
  a frame may select, including both available and temporarily unavailable
  shadow-transmittance sampling states. Resolving an unprepared exact variant
  must throw `WebGLProgramPreparationError`; it must not substitute the full or
  default scene variant.
- Scene program planning should deduplicate material identity and deformation
  profile pairs within one planning call before expanding scene and depth
  variants. Deduplication must not persist across planning calls or omit output,
  OIT, GBuffer, or shadow-transmittance alternatives.
- A cached built-in scene program must still require its canonical source
  identity to be present in the prepared source cache. Cache hits should reuse
  that identity instead of resolving source parameters again.
- Scene and shadow matrix uploads should reuse scratch arrays owned by their
  backend runtime or pass. Previous-model arrays must remain submission-owned;
  their previous values must be uploaded before current values overwrite them.
- WebGL frame preparation must issue program compilation for every exact
  planned built-in scene and depth-prepass variant that has neither a compiled
  program nor an in-flight compilation. Issuance must not record warmup handles
  or query compile/link status. After issuing the batch, preparation must poll
  `COMPLETION_STATUS_KHR` when `KHR_parallel_shader_compile` is available and
  yield to browser tasks while compilation remains pending, before resolving
  frame-begin. Waiting must observe context-work cancellation and reject stale
  compiler generations. It must not finalize programs or reflect uniforms.
  The wait set must contain only programs required by the current scene plan,
  including required programs whose compilation started before this batch.
  Unrelated optional programs must not delay frame preparation. Empty plans
  and plans whose programs are already ready must not poll unrelated programs
  or schedule compilation timers.
  Without the extension, draw-time resolution must retain synchronous
  finalization. Warm-cache frames must not schedule compilation timers.
- Cold scene-source preparation and program issuance must share a cooperative
  main-thread budget of approximately 4 ms during frame preparation. Work must
  yield through a browser task between source or program units when the budget
  expires, and recheck cancellation before continuing. A single unit may exceed
  the budget. Prepared sources and issued programs must skip redundant work and
  yield checks. Compiler invalidation during issuance must reject the batch
  before another program is issued.
- `WebGLSceneRuntime` must own the frame-preparation budget.
  `WebGLWarmupCoordinator` must supply its options-derived yield controller
  and context-work abort signal to contributor tasks, including scene-source
  preparation. The scene program repository must use the caller's controller
  without creating its own scheduling policy. `yieldIntervalMs: 0` must disable
  cooperative source-preparation yields; idle scheduling and custom budgets
  must reach that work. Source preparation must recheck cancellation after
  asynchronous preparation and yields before starting another source unit.
- Backend initialization must prepare the fixed sources required by its core
  rendering paths. Optional post-process fragments must load on demand through
  their fullscreen program slots.
- Fixed WebGL programs must be owned by the feature runtime or pass that
  executes them through context-scoped program slots. The scene program
  repository may own only built-in, custom-material, and depth-prepass scene
  program caches.
- `WebGLProgramCompiler.createSlot()` requires explicit vertex and fragment
  sources. `createFullscreenSlot({ label, fragment, reflect })` must supply
  the shared fullscreen-triangle vertex shader, which outputs `vec2 vUv`.
  A scene-color copy must pass `webglPartCopyFragmentShader` as its fragment
  and bind the input texture to the sampler `uSourceMap`.
- Fullscreen slots must use the normal slot lifecycle. Registration
  must defer source loading. For a named WebGL shader file, `warmupAsync()`
  and `tryGetAsync()` must prepare the shared vertex and the selected fragment
  through `ShaderSource` before issuing compilation. A callback may instead
  supply fragment text or a source descriptor. `tryGetAsync()` may return
  `null` while the GPU program is pending. Synchronous slot operations require
  prepared sources. Destroying or invalidating a slot during a pending load
  must prevent that request from issuing compilation.
- `WebGLTransparencyRuntime` must own the copy and OIT resolve program slots,
  while its colocated `WebGLTransparencyWarmupContributor` adapter must own the
  plan-dependent selection of their warmup tasks. The contributor must not own
  frame state or WebGL program slots.
- `ShaderMaterial` custom WebGL scene shaders must resolve `webgl` GLSL
  `fragment-single` for `single` mode.
- `ShaderMaterial` custom WebGL scene shaders must resolve `webgl` GLSL
  `fragment-mrt` for `mrt` mode and may fall back to `fragment-single` when
  `fragment-mrt` is absent.
- Every WebGL shader chunk must explicitly set `backend: "webgl"`.
- WebGL custom scene and depth programs must use only `webgl` GLSL chunks.
  They must not borrow shader source declared for WebGPU.

### Internal frame graph

- `WebGLBackend.beginFrame()` must require `FrameContext.framePlan`, including
  when called directly by a tool or test. If it is absent, the call must reject
  before reserving frame ownership or preparing frame resources. Direct callers
  must supply the complete enabled backend pass plan before beginning a frame.
- `WebGLFrameGraphPlanner` must create WebGL internal nodes for every enabled
  renderer-level `FramePass` during `beginFrame()`.
- `WebGLFrameGraphRuntime` must execute synthetic `scene-clear` and optional
  `environment` nodes during `beginFrame(context)`.
- `WebGLFrameGraphRuntime` must execute a synthetic `present` node during
  `endFrame(context)`.
- `WebGLFrameServices` must construct device-scoped WebGL frame services
  and destroy them in dependency order. It must directly provide frame begin,
  finish, abort, resize, and service lifetime coordination.
- Each WebGL frame runtime must own and destroy the native handles it creates.
  Frame-sized attachments must be owned exclusively by
  `WebGLFrameTargetManager`; post-process histories must be owned exclusively
  by `BackendPostProcessRuntime` resource pools.
- Localized probe SH coefficient textures must be created, uploaded to, and
  destroyed exclusively by `WebGLProbeSHTextures`. Global probe SH must use
  the scene uniform array and must not allocate a separate coefficient texture.
- WebGL scene-pass functions must consume an explicitly constructed
  `WebGLScenePassDeps` dependency bundle and must not read or write mutable
  frame state through the concrete `WebGLFrameServices` type. Per-draw scratch
  such as the active OIT pass mode and active draw buffers must live in a
  scene-pass-owned `WebGLSceneDrawState` that the owner resets at frame
  boundaries.
- `WebGLFrameNodeExecutorRegistry` must assign every WebGL graph node kind to
  exactly one executor and must reject missing or duplicate registrations.
- WebGL graph node execution must be routed through a
  `WebGLFrameNodeAdapter` that implements the frame-graph execution facade by
  delegating each node kind directly to its owning runtime. `WebGLFrameServices`
  must not expose per-node pass-through methods.
- `WebGLFrameServices` must not own renderer-level pass orchestration.
- WebGL graph and post-process runtimes must depend on narrow internal
  contracts and must not require the concrete `WebGLFrameServices` type.
- The frame graph runtime must retain one post-process declaration plan,
  configure frame targets, finalize that plan, and pass only generic finalized
  frame requirements to frame services before scene execution.
- WebGL temporal camera state must commit only after post-process histories
  commit. Frame abort must restore the tentative jitter sequence and previous
  view-projection state.
- `WebGLFrameGraphCompiler` must compile one whole-frame definition and
  preserve planner order among retained nodes.
- `executePass()` must consume a precompiled stage slice and must not plan or
  compile the stage again.
- The WebGL resource catalog must provide complete logical descriptors when
  metadata is known and stable physical IDs without native handles.
- `WebGLFrameTargetManager` must describe only scene, OIT, and post-process
  targets that it owns. `WebGLShadowRuntime` must separately describe prepared
  shadow resources, and the `WebGLFrameNodeAdapter` must merge both catalogs
  before whole-frame compilation.
- A retained shadow stage must declare `shadow:atlas` and
  `shadow:transmittance` only when their prepared physical resources exist. A
  frame without a retained shadow stage must omit both descriptors and
  bindings.
- Opaque scene nodes and every legacy or OIT transparent raster node must
  optionally read `shadow:transmittance` as `texture-sampling`.
- Render Graph shadow descriptors must describe logical extent and physical
  identity only. Native atlas allocation and destruction must remain owned by
  the shadow runtime and raster pass.
- `WebGLFrameGraphCompiler` must emit diagnostics for missing resources,
  reads before creation, duplicate creates, unsupported usages, and WebGL
  texture feedback loops.
- WebGL OIT graph nodes must use separate `oit-accum` and `oit-reveal` nodes
  because WebGL cannot assign different blend states per attachment.
- WebGL OIT scene-color copy and composition must use separate
  `oit-copy-scene-color` and `oit-resolve` nodes. The copy node must read
  `frame:scene-color` and write `post:color`; the resolve node must read
  `post:color`, `oit:accum`, and `oit:reveal` before writing
  `frame:scene-color`.
- WebGL frame graph debug state may be exposed through backend-internal hooks.
- Legacy barrier records must be projections of shared logical transitions;
  they must not represent native WebGL synchronization commands.
- Shared shadow diagnostics must not enter the legacy `graphDiagnostics`
  array or trigger `Logger`.
- `WebGLFrameGraphRuntime.endFrame` must seal graph analysis after successful
  presentation. `WebGLBackend` must commit analysis only after post-process
  history and backend frame cleanup succeed. Any failure must abort analysis.
- Custom render passes and particle simulation that bypass graph executors must
  have always-retained opaque placeholder nodes and mark analysis coverage as
  `"opaque"` without changing their execution path.
- The WebGL internal graph must not add public renderer graph registration APIs.

## Usage

### Backend lifecycle and execution

```ts
import { FogPass, Renderer, WebGLBackend } from "../src";

const backend = new WebGLBackend();
const renderer = new Renderer(canvas, backend, camera);
renderer.features.enableSH = true;
renderer.features.enableClusteredLighting = true;
renderer.features.clusteredLightingOptions = {
	tileSizePx: 64,
	zSlices: 24,
	maxLights: 256,
	maxLightsPerCluster: 64,
};
renderer.postProcess.registerPass(new FogPass({
	enabled: true,
}));

await renderer.initialize();
renderer.requestRender();
```

```bash
bun tests/run_all.mjs tests/static/webgl
bun tests/static/webgl/test_webgl_frame_executor_fxaa.mjs
```

### Internal frame graph

Backend tests that attach WebGL directly must supply a complete `RenderSurface`
and an event sink. Applications should let `Renderer` attach the backend.

```ts
import { WebGLBackend } from "../src/backends/webgl/WebGLBackend";
import { resolveDisplayOutputOptions } from "../src/rendering/DisplayOutput";

const backend = new WebGLBackend();
backend.attach({
	surface: {
		canvas,
		displayOutput: resolveDisplayOutputOptions(),
		alphaMode: "opaque",
	},
	events,
});
```

```bash
bun tests/static/webgl/test_webgl_frame_graph_planner.mjs
bun tests/static/webgl/test_webgl_frame_graph_compiler.mjs
bun tests/static/webgl/test_webgl_frame_graph_runtime.mjs
```

## Diagnostics

### Backend lifecycle and execution

- Compiler, scene-program, geometry, texture, and light-collection services
  must emit log-only warnings locally through `Logger.warn`, preserving their
  warning keys and global once-key deduplication. Their options and constructors
  must not accept forwarding warning callbacks. Tests may observe output through
  the Logger sink.
- With `Logger.setLevel("debug")`, `WebGLProgramCompiler` must report `issue`,
  `wait`, and `finalize` timings with the program label or batch label, program
  count, duration in milliseconds, and parallel-compile availability. `issue`
  includes source processing and native compile/link submission; `wait`
  includes time yielded to browser tasks; `finalize` measures synchronous
  status checks and validation, excluding uniform reflection. These durations
  must not be described as GPU execution time. Other log levels must skip
  timing collection. A missing `wait` record with `parallel: false` identifies
  the synchronous fallback.
- `webgl-clustered-perspective-only`: triggered when
  `enableClusteredLighting` is `true` on a non-perspective camera.
- `webgl-clustered-light-budget`: triggered when light count exceeds
  `clusteredLightingOptions.maxLights`.
- `webgl-clustered-texture-size-overflow`: triggered when clustered buffers
  cannot fit within texture capacity.
- `webgl-local-light-probe-texture-create-failed`: triggered when localized
  probe SH coefficient texture allocation fails.
- `webgl-local-light-probe-texture-upload-failed`: triggered when localized
  probe SH coefficient texture upload fails.
- `hdr-float-color-buffer-unavailable`: thrown when float color-buffer support
  or the `RGBA16F` completeness probe is unavailable.
- `hdr-float-linear-filtering-unavailable`: thrown when neither half-float nor
  float linear filtering is available.
- `material-texture-unit-overflow`: thrown when the active scene/material
  sampler set cannot be assigned without collision.
- `material-uniform-buffer-unavailable`: thrown when a built-in scene material
  cannot use the required common/family uniform-block ABI.
- `webgl-gbuffer-material-semantics-unsupported`: triggered when an enabled
  material-semantic post-process requirement cannot use the five-target WebGL
  G-buffer because the runtime reports fewer than five draw buffers or color
  attachments.
- `"<backend>-postprocess-unsupported-<passId>"`: triggered when an enabled
  renderer-default built-in post-process pass has no WebGL implementation.
- `WebGL custom render target "<id>" requires EXT_color_buffer_float.`:
  triggered when an exact float attachment cannot be allocated.
- `WebGL custom render target "<id>" exceeds the runtime color attachment limit.`:
  triggered when MRT requirements exceed WebGL limits.
- `WebGL custom framebuffer "<id>" is incomplete`: triggered when attachment
  allocation produced an invalid framebuffer.
- `WebGL IBL prefilter acceleration requires ...`: triggered when required
  floating-point render-target or filtering extensions are unavailable.
- `WebGL IBL prefilter framebuffer is incomplete at mip <level>`: triggered
  when a transient RGBA16F output mip cannot be attached for rendering.
- `WebGL context work "<label>" cannot run while frame pass "<stage>" is
  active.`: triggered when work would wait on the pass that requested it.
- `WebGL render-target readback cannot run while a frame is active.`: triggered
  when `readColor` is requested before the current frame completes.

### Internal frame graph

- `read-before-create` must trigger when a required node read references an
  inactive resource.
- `duplicate-create` must trigger when a node creates an active resource.
- `missing-resource` must trigger when OIT or other required runtime targets are
  unavailable.
- `texture-feedback-loop` must trigger when a node samples and writes the same
  texture in one framebuffer pass.
- `unsupported-node-resource` must trigger when a node declares a usage outside
  the WebGL graph usage set.
- `missing-node-executor` must trigger when a planned node has no runtime
  executor.
- `webgl-frame-graph-stage-unsupported-{stage}` must be logged once when a
  renderer-level pass has no WebGL internal graph plan.
- `graphAnalysis` must expose grouped canonical transitions, generation-aware
  live ranges, completeness, shadow diagnostics, and successful/failed
  snapshots without native handles.

## Verification

```bash
bun tests/run_all.mjs tests/static/webgl
bun tests/static/webgl/test_webgl_backend_stub.mjs
bun tests/static/webgl/test_webgl_auxiliary_raster.mjs
bun run test:browser:webgl
bunx tsc --noEmit
```

## Related Documents

- [Rendering architecture](../architecture/rendering.md)
- [Render Graph architecture](../architecture/render-graph.md)
- [Post-process contract](postprocess.md)
