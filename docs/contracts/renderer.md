# Renderer Contract

This document defines the lifecycle, scheduling, warmup, incremental rendering, extension, command recording, and custom render-target contracts owned by `Renderer` and `IRenderBackend`.

## Contract

### Scene-owned transforms and background

- `Renderer.features` must not expose `worldMatrix` or `enableEnvironment`.
  `FrameContext` must not carry a renderer-level `worldMatrix`.
- Applications must author transforms on scene nodes. Environment background
  rendering and warmup must follow `Environment.backgroundEnabled` and
  `Environment.backgroundTexture`, independently of environment lighting,
  for both main views and scene-view render targets.

### Opaque renderer resources

- `IRenderBuffer`, `IRenderTexture`, `ISampler`, `IShaderModule`,
  `IRenderPipeline`, `IComputePipeline`, and `IBindingGroup` must expose only
  backend-neutral metadata, a resource-specific readonly `kind`, and explicit
  `destroy()` behavior. They must not carry native handles or CPU storage fields.
- Native state must reside in typed, backend-instance-owned resource owners.
  Resource resolution must reject foreign, destroyed, forged, and retired
  device or context generation resources before recording native commands.
- Resource `destroy()` must be idempotent. Backend teardown must explicitly
  release live owned state; weak references must not replace resource disposal.
  Shared native allocations must retain their existing cache ownership rules.
- `BindingResource` and `BufferBindingRange` must accept renderer resource
  facades only. Native binding inputs must remain in backend-private contracts.
- Backend caches must track the actual native allocation and texture view where
  relevant. Distinct facades that share one native allocation must preserve
  native cache identity without exposing that allocation publicly.

### Renderer and backend lifecycle

#### 1. Frame Scheduling & Loop (`Renderer`)

- `new Renderer(canvas, backend, camera?, options?)`
  - Input contract: must accept `canvas` and `backend` as the first two
    positional arguments, followed by the optional initial `camera` and
    optional `RendererOptions`.
  - `RendererOptions` may contain `displayOutput` and `transparentOutput`.
  - `transparentOutput` must default to `false` and may be selected only when
    the renderer is constructed. `true` must resolve the presentation surface
    to premultiplied-alpha output; `false` must resolve it to opaque output.
  - The resolved presentation alpha mode must be exposed as `Renderer.alphaMode`,
    `RenderSurface.alphaMode`, and every renderer-owned main
    `FrameContext.alphaMode`, using `"opaque"` or `"premultiplied"`.
- `Renderer.renderLoop()`
  - Behavior contract: must schedule frames through `requestAnimationFrame`.
  - Behavior contract: must await each `renderFrame(nowMs)` call before scheduling the next frame.
  - Behavior contract: must log frame failures through `Logger.error` and continue scheduling later frames.
  - Output contract: must return an idempotent function that stops the loop and cancels a pending animation frame request when possible.
  - Constraint: repeated calls while the loop is active must return the same stop function and must not create another loop.
- `Renderer.renderFrame(nowMs)`
  - Input contract: `nowMs` must use the animation-frame timestamp time base in milliseconds.
  - Behavior contract: must render at most one frame and must not schedule a later frame.
  - Behavior contract: each executed frame must create its own transient store
    and pass it through coordinator, pipeline, and backend execution.
  - Constraint: `Renderer` must not expose a separate transient-contributor
    registry, registration methods, or contributor collection.
  - Constraint: concurrent calls must reject.
  - Output contract: must return an `IncrementalFrameStatus` in every result branch, including an on-demand clean result.
  - Output contract: `IncrementalFrameStatus` must distinguish planned tile coverage from verified final-output coverage.
  - Behavior contract: before returning an on-demand `"clean"` result, the
    renderer must refresh materials reachable from the active scene and treat
    a changed global material revision as a material dirty reason.
- `Renderer.renderScene(nowMs)`
  - Compatibility contract: must remain a deprecated alias of `renderFrame(nowMs)`.
  - Constraint: new application code must use `renderFrame(nowMs)` for manual rendering or `renderLoop()` for automatic scheduling.
- `Renderer.updateSH()`
  - Behavior contract: must delegate probe spherical harmonics updates to the renderer-owned `FrameCoordinator`.
  - Constraint: must throw when the renderer-owned `FrameCoordinator` is unavailable and must not execute a fallback SH implementation.
  - Output contract: `FrameContext.shAmbientCoeffs` must contain only probe
    radiance coefficients. Frame contexts and the renderer must not retain a
    combined analytical-light `shCoeffs` buffer.
  - Ownership contract: `Renderer.shAmbientCoeffs` is an internal diagnostic
    snapshot. Reading it must return detached coefficient storage; applications
    must author probe lighting through `LightProbe.sh` instead.
- `Renderer.features.enableSH`
  - Behavior contract: changing the requested SH feature state must invalidate
    scene lighting so an on-demand backend evaluates the new state on the next
    `renderFrame()` call.
- `Renderer.destroy()`
  - Behavior contract: must stop the active render loop before waiting for an in-progress frame and destroying the attached backend.

#### 2. Device Lifecycle (`Renderer` & `IRenderBackend`)

- `IRenderBackend.attach(context)`
  - Behavior contract: must bind the backend instance to one renderer-owned surface and event sink.
  - Constraint: each backend instance may be attached only once.
  - Constraint: a second call must throw, including after `destroy()`.
- `IRenderBackend.profile.id`
  - Output contract: must identify the backend implementation.
- `RenderBackendDeviceLostInfo`
  - Input contract: `reason` may contain a backend-specific loss reason.
  - Input contract: `message` may contain a diagnostic message.
- `RenderBackendEvent`
  - Must be a discriminated union representing backend state transitions.
  - `type: "device-lost"`: emitted when the backend observes device loss. Must carry `info` payload when diagnostics are available.
  - `type: "device-restored"`: emitted when the backend finishes context restoration.
  - `type: "render-invalidated"`: emitted when the backend invalidates visual
    state. Must carry a semantic `reason` of type `RenderDirtyReason` and may
    carry conservative viewport-space `dirtyRects` for the affected output.
    The renderer must accumulate supplied rectangles until the next rendered
    frame and merge them with prepared-scene dirty coverage before tile
    quantization and full-frame fallback evaluation.
    An invalidation without usable rectangles must retain the conservative
    full-frame fallback behavior.
  - `type: "resource-lifecycle"`: emitted when backend-owned resources require renderer-side invalidation or destruction.
- `RenderBackendEventSink`
  - `emit(event: RenderBackendEvent): void`: method called by attached backends to dispatch events.
- `IRenderBackend.initialize()`
  - Behavior contract: must initialize the graphics context and acquire device resources.
  - Constraint: must throw when called before `attach(context)`, after the backend is destroyed, or when already initialized.
- `IRenderBackend.getDebugInfo()`
  - Output contract: must return a `RenderBackendDebugInfo` snapshot.
  - Behavior contract: must not initialize backend resources or change renderer lifecycle state.
  - Behavior contract: must return `available: false` with `unavailableReason` before backend initialization.
  - Behavior contract: may omit or redact `device`, `limits`, and `features` fields when browser privacy policy or runtime support prevents collection.
  - Constraint: callers must not use `driverVersion` or device identifier strings for feature gating. Feature decisions must use `IRenderBackend.profile.capabilities`.
- `RenderBackendDebugInfo`
  - `backend`: must identify the backend implementation.
  - `api`: must identify the graphics API surface as `"software"`, `"webgpu"`, or `"webgl2"`.
  - `available`: must be `true` only when the backend has collected runtime diagnostics.
  - `unavailableReason`: should describe why diagnostics are unavailable when `available` is `false`.
  - `device`: may contain best-effort adapter identifiers including `vendor`, `renderer`, `architecture`, `device`, `description`, `isFallbackAdapter`, `driverVersion`, and `raw`.
  - `limits`: may contain selected numeric API limits.
  - `features`: may contain sorted backend feature or extension names.
- `BackendCapabilities.meshParticles`
  - Output contract: must be `true` only when the backend can render mesh
    particle templates through the regular mesh material pipeline.
  - Behavior contract: renderer frame planning must use this capability instead
    of comparing backend identifiers.
- `IRenderBackend.restore()`
  - Behavior contract: must rebuild the graphics context and device resources after loss.
  - Behavior contract: must trigger resource recovery and emit `device-restored` when complete.
- `IRenderBackend.destroy()`
  - Behavior contract: must release all device contexts, textures, buffers, and cached post-process implementations.
  - Constraint: must be idempotent.
- `Renderer.initialize()`
  - Behavior contract: must call `IRenderBackend.initialize()`.
  - Constraint: must throw if already initialized.
- `Renderer.restore()`
  - Behavior contract: must call `IRenderBackend.restore()`.
  - Behavior contract: resets the prepared-scene cache and marks the next frame dirty.
- `Renderer.destroy()`
  - Behavior contract: must wait for the active frame to finish, then call `IRenderBackend.destroy()`.
  - Constraint: must be idempotent.
- `RendererEvents.devicelost`
  - Output contract: emitted to the application after renderer-owned device-loss bookkeeping completes.
- `WebGPUBackend`
  - Must listen to `GPUDevice.lost`.
  - Must perform internal rollback, mark device as lost, and then emit `device-lost` event through `RenderBackendEventSink`.
- `WebGLBackend`
  - Must handle `webglcontextlost` by marking context as lost and emitting `device-lost`.
  - Must handle `webglcontextrestored` by restoring state and emitting `device-restored`.

#### 3. Frame Execution Lifecycle (`IRenderBackend`)

- `RenderPipelineRegistry.getExecutionOrder()` must return stage definitions
  whose dependency arrays can be modified without changing later frame ordering
  or registered pass dependencies.
- Before creating `FrameContext.framePlan`, `FrameCoordinator` must resolve one
  backend-neutral `FramePassRequirements` snapshot from prepared scene work,
  subsystem render intent, post-process execution intent, and resolved backend
  support.
- Built-in pipeline-stage predicates must consume `FramePassRequirements` and
  must not inspect backend identifiers or backend capability objects directly.
- `FrameContext.framePlan` must remain the authoritative source of enabled
  backend passes. A backend must not add renderer-level passes after
  `beginFrame()` to compensate for missing requirements.
- Direct backend tests or tools may omit `framePlan` only when the selected
  backend permits it. WebGL requires the complete plan at `beginFrame()`; see
  the [WebGL contract](webgl.md).

- `FrameContext.scene`
  - Must provide the complete `PreparedScene`, combining camera-independent
    `PreparedSceneState` with camera-local `PreparedSceneView` data.
  - Consumers must read both data groups through `scene`. `FrameContext` must
    not expose separate `sceneState` or `view` aliases.
- `FrameContext.scene.camera`
  - Output contract: must provide the active view/projection camera for the
    current frame or secondary capture context.
  - Behavior contract: all frame consumers must use the prepared scene's camera
    for view/projection, particle sorting, lighting, and temporal state.
  - Constraint: secondary capture contexts, such as reflection probe captures,
    must rebuild `FrameContext.scene` for the capture camera before backend
    execution. Replacing only the camera must not reuse another view's mesh
    visibility or sorting state.
  - Composition contract: secondary capture implementations must use
    `PreparedSceneBuilder.buildView()` for backend-neutral visibility,
    packet construction, and sorting. Backend capture passes may apply
    capture-specific filtering afterward, but must not maintain duplicate mesh
    packet builders.
  - Rebuild contract: secondary-camera rebuilds must reuse camera-independent
    shadow submission lists from the source prepared scene and rebuild only
    packets needed by the secondary view.
  - Compatibility contract: Software planar reflections may instead use an
    internal immutable mirrored view over the prepared main-view packets. That
    view must not mutate the application `Camera` or commit main-view temporal
    history.
- `FrameContext.shadowPlan`
  - Output contract: must contain the immutable cross-backend shadow plan
    resolved from scene bindings, prepared caster intent, the active camera,
    and the planner-owned policy selected by `RenderBackendProfile.id`.
  - Camera contract: `ShadowPlanner` must resolve camera-dependent policy from
    the active camera's world position. Callers must not supply a separate
    camera-position value that can diverge from the camera transform.
  - Profile contract: `RenderBackendProfile` must not expose shadow-planning
    capability or configuration metadata. Built-in shadow policies belong to
    the shadow planner and are not backend extension points.
  - Constraint: backend execution must not mutate the plan or apply a second
    shared fallback or budget policy.
  - Caster contract: particle work must not contribute shadow casters,
    transmitters, or receivers. Backend execution must use the prepared
    non-particle submissions selected by the frame plan.
- `IRenderBackend.beginFrame(context: FrameContext)`
  - Behavior contract: must prepare command encoders, bind presentation attachments, and transition frame state.
  - Constraint: must throw if another frame is already active or if the backend is uninitialized.
  - Async contract: callers must await the returned value before invoking
    `executePass()`. A backend may perform asynchronous frame analysis and graph
    sealing before the promise resolves.
- `IRenderBackend.executePass(pass: FramePass, context: FrameContext)`
  - Behavior contract: must execute the commands for the given `FramePass`.
  - Constraint: must throw if no frame is active or `context` is not the active
    frame context.
- `IRenderBackend.skipPass(pass: FramePass)`
  - Behavior contract: called when a pass is disabled in the frame plan, allowing the backend to release/transition dependencies.
- `IRenderBackend.endFrame()`
  - Behavior contract: must finalize command encoders, submit command buffers in
    their recorded order, and present the frame.
  - Behavior contract: temporal histories, completed coverage, and custom render
    target publication must commit only after every frame command buffer and
    post-submit hook succeeds.
  - Behavior contract: backend logical frame state must commit before deferred
    resize, display-output, or shader-runtime invalidation destroys frame-owned
    resources.
  - Error contract: a backend that submits more than one command buffer must
    distinguish a failure before any submission from a failure after partial
    submission. WebGPU must expose structured submitted and pending command
    labels for the latter case.
  - Constraint: must throw if no frame is active.
- `IRenderBackend.getCompletedFrameCoverage()`
  - Internal contract: must return `"dirty-tiles"` only when the completed output preserved every non-dirty tile.
  - Internal contract: must otherwise return `"full-frame"`.
- `IRenderBackend.abortFrame(error?: unknown)`
  - Behavior contract: must cancel/release active encoders and discard command buffers.
  - Constraint: must be idempotent and must not throw if no frame is active.
  - Constraint: before commit begins, must not present to the canvas, commit
    temporal history, or submit work. After a partial-submit failure, abort may
    discard only the remaining work and must not claim that submitted work was
    rolled back.
	- Backends must defer resize and shader runtime compilation updates while a frame is active.
	- Backend-internal frame-target recovery may synchronously select a safe
	  rendering configuration before the first render command is recorded.
  - Deferred updates must be flushed immediately after `endFrame` or
    `abortFrame` reaches a terminal transaction state and clears the active
    frame state.

#### 4. Extension Registry

- `IRenderBackend`
  - Must expose a `RenderBackendExtensionRegistry`.
  - Must preserve extension object identity for the lifetime of the backend.
  - Must not expose feature-specific optional APIs as direct properties when a typed extension key exists.
- `RenderBackendExtensionKey<TApi>`
  - Must carry a unique string `id`.
- `RenderBackendExtensionRegistry.getBackendExtension(key)`
  - Behavior contract: must return the extension API for the specified `key`, or `null` if the backend does not implement it.
- `RenderBackendExtensionRegistry.requireBackendExtension(key)`
  - Behavior contract: must return the extension API or throw a deterministic error if the extension is unavailable.
- `OCCLUSION_CULLING_EXTENSION`
  - Must expose an `OcclusionCullingBackendAdapter` API.
- `WEBGPU_COMPUTE_EXTENSION`
  - Must expose an `IWebGPUComputeFacade` API.
  - WebGPU compute callers must obtain buffer, texture, sampler, shader,
    binding, upload, and command capabilities through this extension.
  - `WebGPUBackend` must not expose backend-specific resource, pipeline,
    binding-group, or command-scheduler forwarding methods.
  - `WebGPUBackend` must not expose native `GPUDevice` or `GPUQueue` handles.
- `WEBGL_AUXILIARY_RASTER_EXTENSION`
  - Must expose an identity-stable, context-scheduled raster API without
    exposing native WebGL handles.
  - Requests must use scope-owned resources and must select only the public
    frame and context-loss policies.
  - The facade must late-bind restored WebGL context generations and must
    revalidate request capabilities before executing retained work.
- Identity Persistence:
  - Extension API objects must maintain the same object identity for the lifetime of the backend runtime.
- Device Loss Behavior:
  - During a device-lost state, extension operations must follow their
    documented retry policy. Explicit WebGL IBL work may wait for context
    restoration; extensions without a retry policy must throw a clear,
    descriptive error.
  - After `restore()` completes, the existing extension API objects must resume normal operation.

#### 5. Command Recording (`ICommandEncoder`)

- `ICommandEncoder.beginRenderPass(desc)` must begin a render pass.
- `ICommandEncoder.beginComputePass(desc?)` must begin a compute pass.
- `ICommandEncoder.copyTextureToTexture(source, destination, copySize)` may record an in-frame texture copy.
- `copyTextureToTexture` must be called only when no render or compute pass is active.
- `source.texture` and `destination.texture` must be owned by the same backend implementation as the encoder.
- `source.texture` must have copy-source usage, and `destination.texture` must have copy-destination usage.
- `copySize.width` and `copySize.height` must be positive integers.
- Backends must preserve command order between render passes, compute passes, and `copyTextureToTexture` calls recorded on the same `ICommandEncoder`.
- Backend-level copy helpers that allocate or batch separate command encoders must not be used when an in-frame pass depends on copy ordering.
- `ICommandEncoder` must not expose native backend command encoders through the shared contract.

#### 6. Render Targets (`Renderer.renderTargets`)

- WebGL and WebGPU custom render-target runtimes must use
  `createCustomRenderTargetResources` for shared attachment allocation and cleanup.
  The allocator must validate resolved dimensions and formats, allocate
  attachments and color resolves, release partial allocation on failure, and
  expose idempotent `destroy()`. Backend resource factories must keep native
  state private. Native initialization must clean its partial state before
  throwing; successful initialization must return a disposal callback that runs
  before attachments retire. Each backend runtime must retain ownership of target
  synchronization, frame execution, and resource lifetime.

- `Renderer.renderTargets.create(descriptor)` must create one persistent render
  target and return a renderer-owned `RenderTargetHandle` with an opaque id.
- `RenderTargetHandle.destroy()` must cancel queued work, reject pending tickets,
  and release the target after referenced backend work is safe to retire.
- `RenderTargetHandle.enqueueJob(descriptor)` must enqueue one FIFO target job
  and return a `RenderTargetJobTicket`.
- `RenderTargetHandle.registerJob(descriptor)` must register recurring work and
  return a destroyable `RenderTargetJobRegistration`.
- Creating a render target must not request a renderer frame by itself.
- Enqueuing or registering target work must request one renderer frame using the
  target's explicit frame reason. Removing a recurring registration must not
  request a frame. Destroying a target must request a frame so backends can
  release its resources.
- Public targets must use the `render-target` frame reason. Renderer-private
  targets may supply another reason, such as `probe-capture`.
- `Renderer` must not infer a frame reason from whether a target is public or
  renderer-private.
- The `render-target` dirty reason must not be capture-relevant.
- The `probe-capture` dirty reason must cover both probe capture progress and
  completed capture writeback. It must belong to the `shading` dirty group,
  force a full scene replay with `firstPass: null`, and reset temporal history.
  It must not count as a capture-relevant scene change.
- Scene-view and custom-pass jobs must share ordering, transaction, generation,
  and readback semantics. `Renderer` must not expose a separate custom
  render-pass registry.
- Scene-view jobs must render only the scene attached to the owning `Renderer`.
  They must accept a camera and backend-neutral content controls, and must
  produce scene-linear HDR without renderer post-processing.
- Scene-view mesh selection must use `content.opaque`, `content.transparent`,
  and `layerMask` after camera visibility is resolved. `layerMask` must default
  to `0xffffffff`; opaque and transparent packets must be included only when
  their mesh instance's `renderLayers` overlaps the mask. Scene-view job
  descriptors must not expose arbitrary draw-packet predicate callbacks.
- A scene-view target must contain exactly one `rgba16float` color attachment,
  use `sampleCount = 1`, and may contain one `depth32float` attachment. Backends
  must keep scene-pipeline scratch attachments private.
- `RenderTargetDescriptor.size` must use `canvas-scale` or `fixed`.
- `RenderTargetDescriptor.color` must contain at least one color attachment.
- `RenderTargetDescriptor.depth` may define one depth attachment.
- `RenderTargetDescriptor.sampleCount` defaults to `1`.
- `RenderTargetDescriptor.sampleCount` must accept a finite number, floor it,
  and clamp it to at least `1`. The descriptor retains the normalized request;
  the execution target reports the backend-resolved count.
- WebGL custom render targets support only `sampleCount = 1` and must reject a
  larger normalized request during backend frame synchronization.
- For a multisampled WebGPU color attachment, `texture` is the render
  attachment and `resolveTexture` is its single-sample result. Single-sample
  color attachments and all depth attachments expose `resolveTexture = null`.
- WebGPU custom render-target readback must read `resolveTexture` when present.
  Multisampled depth attachments do not receive an automatic depth resolve.
- Color attachments must use color formats, and depth attachments must use
  depth-only formats.
- `RenderTargetHandle.readColor(attachmentIndex, options)` must read the latest
  committed target generation.
- A job that requests readback must copy or read its attachment before a later
  job overwrites the same target.
- `RenderTargetJobTicket.done` must resolve only after its frame commits and any
  requested readback completes. A normal frame abort must requeue one-shot work;
  cancellation, target destruction, execution failure, and permanent backend
  loss must reject the ticket.
- `RenderTargetReadbackOptions` may restrict `width` and `height`, but must not
  reinterpret the attachment format or bytes-per-pixel layout.
- `RenderTargetReadbackResult.origin` must be `"top-left"` for every backend.
  WebGL must normalize framebuffer rows before publishing the result.
- `readColor` must read only the most recent successfully completed frame.
- WebGL `readColor` must serialize through the backend context work queue and
  must reject while a renderer frame is active.
- `readColor` must reject before the first successful frame, after an invalid
  target id, for an invalid color attachment index, or when the requested
  dimensions exceed the target.
- A custom-pass job callback must receive an `ICommandEncoder`,
  `CustomRenderTargetExecutionTarget`, `FrameContext`, backend id, dimensions,
  and a backend-owned resource facade.
- Custom render pass callbacks must not receive native backend handles.
- Jobs enqueued after the owning frame is sealed must execute in the next frame.
- WebGPU and WebGL must support render targets, scene-view jobs, custom-pass
  jobs, and color readback. SoftwareBackend must reject these jobs as
  unsupported without failing probe capture fallback.

### Scene transform synchronization

- Frame execution and warmup must refresh reflection-probe runtime caches
  through the lighting runtime after scene world-matrix synchronization and
  before prepared scene construction, as defined in the
  [lighting contract](lighting.md#runtime-cache-ownership).
- `Node.updateLocalMatrix()` must observe direct component edits and replacement
  of `position`, `quaternion`, and `scale`. It should reuse the resolved local
  matrix when those values and the matrix contents remain unchanged.
- `Node.updateWorldMatrix(parentWorldMatrix?, changedNodes?)` should skip
  synchronized subtrees when their parent input is unchanged and no descendant
  needs evaluation. Direct edits below unchanged ancestors must still resolve
  in the same synchronization, including edits through retained references.
  Externally mutable inputs and derived matrices must remain verifiable.
- Changing a parent's resolved world transform must propagate to its descendants.
  Attaching or moving a subtree must schedule it under the new parent. A
  standalone evaluation of an attached node must not prevent the next scene
  synchronization from restoring its parent-relative transform.
- World-matrix evaluation should be skipped when the resolved local transform,
  supplied parent-matrix contents, and resolved world-matrix contents are
  unchanged. Parent-matrix identity alone must not determine reuse; in-place
  edits, reparenting, and switching between parented and standalone updates must
  be observed.
- Parent reuse checks must use the input values from before the preceding
  world-matrix evaluation. This must remain correct when `parentWorldMatrix`
  and `worldMatrix` share storage, including individual row arrays beneath
  distinct `elements` arrays.
- Local and world matrices remain derived transform outputs. Synchronization
  must restore externally edited or replaced outputs from the current transform
  inputs. Clone synchronization must use the clone's own transform inputs and
  supplied parent matrix, without inheriting the source's reuse state.
- Transform revisions and `changedNodes` must continue to describe changes to
  resolved transform values. An unchanged synchronization must not increment
  revisions or publish a node to the scene change journal.
- Local transform revisions must also observe authored TRS changes whose
  matrices are equal, including quaternion sign changes and rotation under zero
  scale. World transform revisions must remain tied to resolved matrix changes.
- `Scene` must retain resolved transform changes until its next publication,
  including changes resolved by direct `Node.updateWorldMatrix()` calls.
  Reentrant scene synchronization must not overwrite a batch being delivered;
  changes resolved during delivery must be published in a subsequent batch.
- Detached nodes must be removed from pending scene transform notifications.
  A synchronization with no remaining changed nodes must not publish an empty
  transform batch.
- Scene lifecycle, metadata, and transform publication must notify all current
  listeners even when an earlier listener throws. After notifying the remaining
  listeners, publication must rethrow the first listener error.
- Subclasses that override `updateLocalMatrix()` must retain their custom local
  transform behavior. World evaluation must not assume that the base class's
  transform inputs describe an override's complete state.
- Skipping a branch must not suppress a descendant's custom
  `updateWorldMatrix()` implementation. If a descendant throws during an
  update, retrying synchronization must still reach unprocessed siblings.

### Incremental rendering

- Built-in dirty reasons must occupy bits `0` through `14`, with `decal`,
  `probe-capture`, and `render-target` at bits `12`, `13`, and `14`. Unknown
  dirty reasons must fall back to `unknown` (`1 << 0`).
- A failed frame must remain eligible for retry. Consumed requests and backend
  invalidations must not be lost, including requests received during the failed
  attempt. Preparation history from that attempt must be invalidated, and the
  next attempt must reconstruct the full frame before partial reuse resumes.
- Global post-process invalidation, including display exposure and enabled-pass
  changes, must replay the complete scene and post-process chain. This remains
  required when local packet or backend dirty rectangles exist in the same frame;
  a previous display-domain result must not be reused as scene-linear input.
- `postfx` must be the only built-in post-process dirty reason, and
  `RENDER_DIRTY_GROUP.postfx` must contain only its mask. Removed graded reason
  names must have no compatibility aliases and must follow unknown-reason
  fallback.
- `FrameCoordinator` must resolve the incremental frame context from the
  accumulated reasons, prepared scene coverage, and enabled effects.
  The frame context and statistics must expose only the frame-stage `firstPass`.
  Full-frame replay must clear `firstPass`. On a partial frame, any mask
  containing `physics` must select `particle-sim`. Other nonzero masks must
  select `main-opaque`. With no explicit reason, `firstPass` must be `null`.
- When post-processing is supported and at least one logical pass is enabled,
  frame coordination must force full scene coverage and clear the incremental
  start stage. This coverage promotion alone must not reset temporal history;
  existing dirty reasons and preparation invalidation must still reset it.
- Scene dirty-region construction and fallback thresholds must be independent
  of post-process passes. `PreparedSceneCache` must not consume post-process
  snapshots or post-process metadata registries.
- When scene work changes while shadows or visible planar-reflection surfaces
  are active, the renderer must conservatively rebuild full-frame coverage and
  execute the shadow and reflection producers before their scene consumers.
  This rule also applies to changes detected without an explicit dirty reason.
- `PreparedSceneBuilder` must resolve mesh authoring state into a
  camera-independent readonly `DrawSubmission`. A `DrawPacket` must reference
  exactly one submission and add only state owned by its camera view.
- Packets belonging to different cameras may share a submission but must not
  share or overwrite view-dependent sorting state.
- Opaque packets must remain grouped by pipeline, material identity, and
  geometry identity, with front-to-back depth ordering inside each group.
  Material and geometry ordering identities must be assigned in first
  submission-preparation order before camera visibility filtering or sorting,
  and must remain stable for those resource objects. Material names must not
  affect draw order. Cached builds and secondary views must reuse these
  identities without assigning them inside the sort comparator.
- `PreparedSceneState.shadowCasterSubmissions` and
  `PreparedSceneState.shadowTransmitterSubmissions` must be the authoritative
  prepared mesh shadow collections. `PreparedScene` must not publish derived
  shadow `DrawPacket` collections with an unrelated camera sort depth.
- Published submissions must not contain `MeshInstance`, `MeshAsset`, or a
  readable primitive authoring contract. Geometry resource keys are opaque and
  may be used only for resource identity.
- Primitive and mesh visibility must control packet admission. Geometry,
  topology, material, render layers, transforms, shadow behavior, and
  deformation must cross the prepared-scene boundary only through their
  resolved submission bindings.
- Source mutations made after scene preparation are observed by the next scene
  preparation and must not alter the active frame transaction.
- Prepared-scene packet caches must reuse camera-independent packet state while
  mesh, primitive, transform, geometry, material, deformation, visibility,
  render-layer, and shadow revisions remain unchanged.
- `PreparedSceneCache` must retain the last reusable camera-independent prepared
  state. When its submissions and scene-wide metadata are still current, the
  next main-camera build must use `PreparedSceneBuilder.buildView()` and rebuild
  only camera-local visibility, sort depth, packets, decals, and occlusion state.
- Before taking that view-only path, the cache must validate mesh membership and
  every submission revision that can affect geometry, transforms, materials,
  deformation, visibility, render layers, or shadow-caster classification.
  Changed scene-wide environment or light/particle membership must fall back to
  a complete `PreparedSceneBuilder.build()`.
- Main-view and secondary-view packet state must be isolated. Reusing a packet
  for one camera must not overwrite sorting or visibility state consumed by
  another camera.
- Opaque packet ordering must group compatible pipeline keys, material
  identities, and geometry resource identities before comparing view depth.
  Distinct pipeline keys must use `String.prototype.localeCompare`, with
  code-unit ordering for keys that compare equal. Display names and instance
  identifiers must not interleave compatible geometry groups.
  Packets within one group must remain front-to-back. Transparent packets
  must retain back-to-front depth ordering.
- Packet caches must be bounded and must not evict entries used by the active
  frame. Eviction must prefer least-recently-used inactive entries.
- Dirty-state matrix and material signatures may be shared by object identity
  within one synchronous `PreparedSceneCache.build()` only. Each build must
  observe current contents using the existing signature fields and precision.
  Decal-specific values must not mutate a shared material signature.
- Packet and decal dirty-state comparisons must include material object identity
  and its complete render-state revision. Changes to material-specific factors,
  shader uniforms, texture identity, and texture sampling state must not be
  omitted because an unrelated packet also changed during the same frame.
- Successful submission validation may be consumed once by the following full
  build within the same synchronous preparation. Failed checks must not be
  memoized. Ending preparation, starting another preparation, clearing the
  cache, or replacing an entry's signature must invalidate this reuse.
- Prepared-scene spatial indexes may defer BVH construction until a query.
  They must snapshot packet membership, ordering, clamped rectangle values,
  and fallback membership at construction. Later edits to input arrays, maps,
  or rectangles must not change that snapshot. Opaque and transparent trees
  must initialize independently, at most once each, including empty trees.
  Deferred construction must preserve query ordering and fallback semantics.
- Every `RenderFrameResult` must include `incremental`.
- Animation pose sampling must complete before world-transform synchronization,
  and deformation payloads and bounds must be resolved only after the current
  world transforms are available.
- Deformation resolution must include every skinned or morphed mesh instance in
  the active scene, including instances that are not bound to an
  `AnimationMixer`. Mixer bindings may supplement but must not define the set of
  renderable deformation owners.
- Every animated `DrawPacket` must carry a monotonic deformation revision and
  conservative world-space bounds for its current skinned or morphed geometry.
- When a packet deformation revision or deformation bounds change, incremental
  dirty coverage must include both the previous-frame and current-frame
  projected packet bounds. Previous deformation coverage must remain owned by
  the prepared-scene cache rather than `MeshInstance` or backend state.
- The prepared-scene cache must compare the current camera view-projection
  matrix with its previous build baseline. A changed matrix must force
  full-frame coverage for that build and rebase cached packet rectangles before
  later partial deformation updates, even when no explicit `"camera"` dirty
  reason was supplied.
- When incremental rendering is disabled, the prepared-scene cache must skip
  dirty-state signatures, projected packet rectangles, and spatial indexes.
  It must invalidate incremental history while retaining camera-independent
  submission reuse. Re-enabling incremental rendering must force one full-frame
  build to establish current packet and decal baselines before partial updates.
- When full-frame coverage is already required by the first enabled build,
  a camera matrix change, or explicit `forceFullFrame`, the
  prepared-scene cache must skip previous-state comparisons and dirty-candidate
  collection. It must still refresh packet and decal baselines, projected packet
  rectangles, and the spatial index so later incremental builds use current state.
- Projected packet bounds used for incremental coverage must conservatively
  enclose the complete world-space bounding sphere under perspective and
  orthographic cameras. A bound that crosses the camera plane must use
  full-viewport coverage rather than an underestimated projected radius.
- Backend-supplied dirty rectangles must participate in the same clamping,
  merging, tile quantization, and area-ratio fallback
  as prepared-scene packet rectangles. Backend events must not directly mutate
  the active frame's immutable incremental context.
- `IncrementalFrameStatus.plan` must report the accumulated reason mask,
  selected start stage, dirty rectangles, and tiles for the completed frame.
- `plannedCoverage` and `finalOutputCoverage` must use an
  `IncrementalTileCoverage` tile grid with sorted, non-overlapping half-open
  `IncrementalTileRange` values.
- The updated and reusable ranges of each coverage object must partition its
  complete tile grid.
- Reported dirty tiles and dirty area must describe the final clamped execution
  rectangles after merging and rectangle-count reduction. Any tiles introduced
  by rectangle expansion must participate in area-ratio fallback and must not
  be reported as reusable.
- `finalOutputCoverage` must report `"full"` unless every backend path that
  affects final visible output proves it preserved non-dirty tiles.
- `"unchanged"` must be used for an on-demand clean frame. Its reusable range
  must cover the whole tile grid.
- `IRenderBackend.getCompletedFrameCoverage()` is internal. It must return
  `"dirty-tiles"` only after a successful frame that preserved non-dirty tiles;
  otherwise it must return `"full-frame"`.
- Frames with enabled post-processing must report full-frame output coverage.
  Post-process pass results must not declare preservation of non-dirty tiles.

### Warmup scheduling

- `WarmupOptions.scheduling` must accept `"immediate"`, `"next-frame"`, or
  `"idle"`.
- `"immediate"` must preserve eager warmup behavior.
- `"next-frame"` must allow one animation frame before scene preparation and
  backend warmup begin.
- `"idle"` must prefer `requestIdleCallback` and must fall back to animation
  frame or timer scheduling when idle callbacks are unavailable.
- `WarmupOptions.yieldIntervalMs` must define the approximate main-thread time
  budget between cooperative yield points.
- `yieldIntervalMs: 0` must disable cooperative timer or idle yields.
- `Renderer.warmup(options)` must remain awaitable and must resolve to
  `WarmupReport` after requested work completes.
- WebGL backend warmup must prioritize core scene and presentation programs
  before optional environment, shadow, particle, OIT, and post-process programs.
- When shadow warmup is requested, WebGL must warm both the depth and
  transmittance raster programs.
- WebGL warmup must validate every requested scene sampler layout. It must
  reject an over-budget layout with `material-texture-unit-overflow` rather
  than omitting a sampler or disabling a material feature.
- WebGL backend warmup should split program finalization across scheduling
  slices so shader status and link checks do not all run in one main-thread
  loop.
- Applications that do not require warmup completion before interaction should
  start idle warmup without awaiting it during bootstrap.

### Environment IBL warmup

- `Renderer.warmup(options)` must not project environment SH or prefilter
  environment IBL.
- `Renderer.warmup(options)` must not synthesize IBL input from
  `environment.backgroundTexture`.
- `Renderer.warmup(options)` must not synthesize background input from
  `environment.iblTexture`.
- `Renderer.warmup(options)` must not create `LightProbe` instances.
- `Renderer.warmup(options)` must not mutate `LightProbe.sh`.
- `Renderer.warmup(options)` must not mutate
  `ReflectionProbe.prefilteredMap`.

## Usage

### Renderer and backend lifecycle

#### 1. Initialization and Lifecycle

```ts
import { Renderer, WebGPUBackend } from "ignisrenderer";

const backend = new WebGPUBackend();
console.info(`Using ${backend.profile.id} backend`);
const renderer = new Renderer(canvas, backend, camera);

await renderer.initialize();

renderer.on("devicelost", ({ info }) => {
	console.warn(`Device lost: ${info?.message ?? "unknown"}`);
});

// Manual recovery
await renderer.restore();
```

#### 2. Backend Debug Info

```ts
const debugInfo = renderer.getBackendDebugInfo();
if (debugInfo.available) {
	console.info(debugInfo.backend, debugInfo.api, debugInfo.device?.vendor);
	console.info(debugInfo.limits?.maxTextureDimension2D);
} else {
	console.info(debugInfo.unavailableReason);
}
```

#### 3. Frame Loop Control

```ts
// Start automatic rendering loop
const stopRenderLoop = renderer.renderLoop();

// Stop automatic rendering when the application no longer needs it.
stopRenderLoop();

// Render one frame manually (e.g. for tools or tests)
await renderer.renderFrame(performance.now());
```

#### 4. Incremental Frame Coverage

```ts
const result = await renderer.renderFrame(performance.now());
const { plannedCoverage, finalOutputCoverage } = result.incremental;

// Ranges are row-major half-open tile indices.
console.info(plannedCoverage.updatedTileRanges);
console.info(finalOutputCoverage.reusableTileRanges);
```

#### 5. Frame Coordinator Execution (Internal / Backend Implementation)

```ts
import { Logger } from "../src/foundation/Logger";

// Inside the FrameCoordinator execution loop
try {
	await backend.beginFrame(frameContext);
	for (const pass of framePlan.backendPasses) {
		if (pass.enabled) {
			await backend.executePass(pass, frameContext);
		} else {
			backend.skipPass?.(pass);
		}
	}
	await backend.endFrame();
} catch (error) {
	try {
		await backend.abortFrame(error);
	} catch (abortError) {
		Logger.warn(`[renderer-backend-abort-failed] ${String(abortError)}`, {
			scope: "Renderer",
		});
	}
	throw error;
}
```

#### 6. Resolving the WebGPU Compute Extension

Use the initialized `WebGPUBackend` from the lifecycle example. The public
helper resolves its compute extension and throws if the source is unsupported.

```ts
import { BufferUsage, resolveWebGPUComputeFacade } from "ignisrenderer";

const compute = resolveWebGPUComputeFacade(backend);
const buffer = compute.createBuffer({ size: 1024, usage: BufferUsage.Storage });
// Release the buffer when the application has finished using it.
buffer.destroy();
```

#### 7. In-Frame Command Recording and Texture Copying

```ts
encoder.beginRenderPass({
	label: "TransparentAccumulation",
	colorAttachments: [
		{
			view: accumTarget,
			loadOp: "load",
			storeOp: "store",
		},
	],
});
encoder.draw(3);
encoder.endRenderPass();

encoder.copyTextureToTexture?.(
	{ texture: sceneColor },
	{ texture: sceneColorCopy },
	{ width, height, depthOrArrayLayers: 1 }
);

encoder.beginRenderPass({
	label: "TransparentResolve",
	colorAttachments: [
		{
			view: sceneColor,
			loadOp: "load",
			storeOp: "store",
		},
	],
});
encoder.draw(3);
encoder.endRenderPass();
```

#### 8. Custom Render Targets & Passes

```ts
import { TextureFormat, type CustomRenderPassContext } from "ignisrenderer";

const inspectTarget = renderer.renderTargets.create({
	size: { mode: "fixed", width: 256, height: 256 },
	color: [
		{ format: TextureFormat.RGBA8Unorm },
		{ format: TextureFormat.RGBA8Unorm },
	],
	depth: { format: TextureFormat.Depth32Float },
});

inspectTarget.registerJob({
	kind: "custom-pass",
	execute(context: CustomRenderPassContext) {
		context.encoder.beginRenderPass({
			label: "InspectClear",
			colorAttachments: context.target.color.map((attachment) => ({
				view: attachment.texture,
				loadOp: "clear",
				storeOp: "store",
				clearValue: { r: 0, g: 0, b: 0, a: 1 },
			})),
			depthStencilAttachment: context.target.depth ? {
				view: context.target.depth.texture,
				depthLoadOp: "clear",
				depthStoreOp: "store",
				depthClearValue: 1,
			} : undefined,
		});
		context.encoder.endRenderPass();
	},
});

await renderer.renderFrame(performance.now());
const readback = await inspectTarget.readColor(0);
```

### Incremental rendering

```ts
const result = await renderer.renderFrame(performance.now());
const coverage = result.incremental.finalOutputCoverage;

if (coverage.mode === "partial") {
	for (const range of coverage.reusableTileRanges) {
		console.info(range.startTile, range.endTileExclusive);
	}
}
```

### Warmup scheduling

```ts
void renderer.warmup({ scheduling: "idle" }).then((report) => {
	if (report.failed > 0) {
		console.warn("Renderer warmup failures", report.errors);
	}
});
```

```ts
void renderer.warmup({
	scheduling: "idle",
	yieldIntervalMs: 4,
});
```

```ts
const report = await renderer.warmup({
	scheduling: "next-frame",
	yieldIntervalMs: 4,
});
```

```bash
bun tests/static/renderer/test_renderer_warmup_lightprobe.mjs
```

### Environment IBL warmup

```ts
await renderer.warmup();
```

```ts
const sh = projectEnvironmentTextureToSH(environmentTexture, {
	maxSampleWidth: 128,
	maxSampleHeight: 64,
});

const prefilteredMap = await prefilterEnvironmentIBL(environmentTexture, {
	service: { backend: webgpuBackend },
	acceleration: "auto",
	maxSampleWidth: 128,
	maxSampleHeight: 64,
	maxMipLevels: 5,
});

lightProbe.sh = sh;
reflectionProbe.prefilteredMap = prefilteredMap;
```

```bash
bun tests/static/renderer/test_renderer_warmup_lightprobe.mjs
```

## Diagnostics

### Renderer and backend lifecycle

- Renderer stage ordering and frame coordination must emit log-only warnings
  directly through `Logger.warn`, preserving their warning keys and global
  once-key deduplication. `RenderPipelineRegistry.getExecutionOrder(context)`
  must not require a warning callback, and frame coordination must not require
  a `Renderer.warn` forwarding method.
- Structured feature and shadow diagnostics must remain available to their
  consumers. Moving log emission must not remove those diagnostic records.
- `Renderer render loop frame failed.`: logged when a frame rejects. The original error must be included in the diagnostic, and the loop must continue.
- `Renderer.renderFrame() cannot run concurrently.`: returned when another frame is still active.
- Errors from manually awaited `renderFrame()` calls must continue to reject to the caller without automatic logging by `Renderer`.
- A failed or aborted frame must not publish a new incremental status or replace the last successful incremental stats snapshot.
- A second call after successful initialization must reject with
  `Renderer.initialize(): already initialized.`.
- `RenderBackendDebugInfo.available === false`: returned before initialization, for the software backend, or when diagnostics cannot be collected. This is not an error.
- WebGPU must report device loss through `Logger.error` and WebGL must report
  context loss through `Logger.warn`. On `device-lost`, `Renderer` must reset
  frame coordination, request a redraw, and forward the details as `devicelost`.
- Context restoration failures must log `WebGL context restore failed` or
  throw the originating `WebGLCapabilityError`. Failed HDR capability probing
  must leave the backend lost and unpublished.
- `beginFrame` called while a frame is active must throw an error.
- If `abortFrame()` fails, `FrameCoordinator` must log
  `renderer-backend-abort-failed` through `Logger.warn` and rethrow the original
  frame error.
- `Render backend extension "<id>" is unavailable.`: thrown when calling `requireBackendExtension` for an unsupported extension.
- During device loss, extensions must follow their retry policy. Operations
  without a retry policy must report a descriptive error. WebGL work configured
  with `retain-pending` may wait for context restoration.
- `Cannot copy textures while a render or compute pass is active.` is thrown when WebGPU records `copyTextureToTexture` during an active pass.
- Looking up a texture owned by another backend must throw
  `WebGPU texture is not owned by this backend.`.
- `webgpu-oit-disabled-runtime` is logged when WebGPU OIT is enabled but the active encoder cannot record in-frame texture copies.
- The renderer assigns target and job IDs. Destroying a target must cancel
  its jobs and reject pending tickets with `Render target "<id>" was destroyed.`.
- `registerJob()` must throw `Recurring render-target jobs cannot request per-frame readback.`
  when a recurring job requests readback.
- `Render target "<id>" sampleCount must be a finite number.` is thrown for an
  invalid request. WebGL reports its backend-specific `sampleCount must be 1`
  error during frame synchronization for a normalized multisample request.
- Before the first committed generation, `RenderTargetHandle.readColor()` must
  reject with `Render target "<id>" has no committed generation.`.
- With `SoftwareBackend`, `enqueueJob()` and `registerJob()` must throw
  `Render-target jobs are unsupported by the active backend.` synchronously.

### Incremental rendering

- A rejected frame must not return an `IncrementalFrameStatus`.
- A failed or aborted frame must not replace the last successful incremental
  stats snapshot.
- Backends that cannot prove final-output preservation must return the
  conservative `"full-frame"` internal coverage report.

### Warmup scheduling

- Rejected warmup promises indicate setup errors outside backend compile error
  reporting and must be handled by fire-and-forget callers.
- Shader compilation failures must be returned through `WarmupReport.errors`.
- `WarmupOptions.onProgress` must continue to report completed backend phases.

### Environment IBL warmup

- `Renderer.warmup()` must not emit environment SH projection or IBL prefilter
  progress events.
- `Renderer.warmup()` must not warn when `environment.iblTexture` is missing,
  invalid, or a load-error fallback.
- Environment SH projection errors must come from `projectEnvironmentTextureToSH`,
  not from `Renderer.warmup()`.
- Environment specular prefilter errors must come from `IBLPrefilter` or
  `prefilterEnvironmentIBL`, not from `Renderer.warmup()`.

## Verification

```bash
bun tests/static/renderer/test_renderer_render_loop.mjs
bun tests/static/renderer/test_renderer_custom_render_targets.mjs
bun tests/run_all.mjs tests/static/pipeline
bunx tsc --noEmit
```

`tests/benchmarks/bench_prepared_scene.mjs` measures preparation plus the first
spatial queries for fixed shared/unique-material and static/changing scenes.
It reports five warmed-up rounds, median and p95 durations, and untimed work
counts. Garbage collection between rounds is excluded from timing; allocation
and collection during samples remain included. Work-count probes run after all
timing cases to avoid perturbing later cases' JIT compilation.
Use `--root=<baseline-checkout> --out=<baseline.json>` to record a
baseline with the same harness, then `--baseline=<baseline.json>` against the
changed checkout. Comparisons must use identical sample settings and fixtures.
Output fingerprints must match; a median regression above 10% is flagged for
repeat measurement before accepting the change. `--quick` reduces samples,
and `--count=1000` or `--filter=shared/static` selects focused cases.

## Related Documents

- [Engine architecture](../architecture/engine.md)
- [Rendering contract](rendering.md)
- [Software backend contract](software.md)
- [Migration guidance](../migrations/README.md)
