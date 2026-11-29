# Post-Process Contract

This document defines logical post-process declarations, planning, backend execution, resources, histories, and transaction ownership.

## Contract

### Cross-backend declarations

- `FogPass` must execute only as a post-process effect. `FogOptions` must not
  expose an application-mode selector, and scene and particle shaders must not
  apply fog independently.
- Fog must mix scene-linear HDR color with the configured fog color using the
  declared G-buffer depth channel. It must retain the `linear`, `exp`, and `exp2`
  falloff models and the existing post-process alpha-coverage calculation.
- Fog must default to placement `"atmosphere"` and order `310`. Its depth
  input represents the screen-space depth channel, not individual transparent
  layers or particle distances.
- Enabled tone-mapping and gamma passes must own their declared display color
  conversions. Backend presentation must not replace disabled, skipped, or
  missing conversion passes; it must warn for an incomplete final color domain
  as specified in `docs/contracts/rendering.md`.
- `PostProcessPassConfig.alphaContract` may be `"opaque-only"` or
  `"premultiplied"` and must default to `"opaque-only"`.
- Transparent presentation must reject an enabled pass whose alpha contract is
  not `"premultiplied"` before graph resource allocation or command recording.
- Every built-in implementation must accept and produce premultiplied RGBA.
  Point operations must safely unpremultiply before nonlinear RGB transforms;
  spatial filters must filter coverage with the same support as RGB; effects
  that add visible radiance outside source coverage must add coverage.
- Alpha-zero post-process output must have zero RGB. Temporal color histories
  must preserve premultiplied alpha and reset transparent pixels to zero.
- `PostProcessPassConfig.schedule` must own placement and numeric order only.
  Resource behavior and incremental rendering policy must not appear in the
  schedule. Post-process passes must not register metadata with
  `IncrementalRegistry` or tune scene dirty-region coverage.
- Frame-stage classification must not infer stages from logical effect IDs.
  Backend scheduling must use the enclosing `"postprocess"` frame stage.
- `PostProcessPassConfig.label` may provide a human-readable pass name for
  diagnostics and consumer-facing metadata. It defaults to `id`.
- `PostProcessPassImplementation.describeExecution(request)` must return one
  complete `PostProcessExecutionDeclaration` for the active backend.
- Engine-owned implementations must compose explicit typed color and resource
  uses. A backend-name factory that infers access or usage must not be the
  source of an implementation declaration.
- The declaration must contain `color` and may contain `gBuffer`, `histories`,
  `transients`, backend `shared` resource entries, and `frameRequirements`.
- `frameRequirements` must use the pipeline-owned
  `FramePreparationRequirements` contract. Post-process declarations are
  requirement producers; backend frame preparation is the consumer.
- `frameRequirements.cameraJitter` must declare the pre-scene camera sampling
  sequence and normalized scale required by the implementation. Backends must
  consume the finalized aggregate instead of identifying a pass by ID.
- The planner must aggregate frame requirements only from eligible passes.
  Identical camera-jitter requirements may be coalesced; incompatible
  requirements must fail planning and identify every conflicting pass.
- History and transient entries must contain their allocation descriptor and
  all logical uses. A second descriptor API or graph-metadata overlay must not
  exist.
- Required G-buffer or shared resources must make a pass ineligible when they
  are unavailable. Optional resources must not affect eligibility.
- Implementations must receive a fixed backend execution context containing a
  `PostProcessResourceAccessor`. Backends must not synthesize pass-specific
  context properties from metadata.
- The accessor must expose assigned color input/output and typed getters for
  G-buffer, history, transient, and shared resources. Access to an undeclared
  resource must throw; a missing optional resource must return `null`.
- `LogicalGBufferBridge.normalSpace` must describe the physical normal channel
  encoding supplied by the active backend. An implementation that reconstructs
  positions or directions in another coordinate space must explicitly convert
  sampled normals before combining them with those values.
- `IPostProcessExecutor.createGBufferBridge(context, options)` must accept
  `resourceMode: "physical" | "synthetic"`; omitted mode must mean
  `"physical"`.
- A physical bridge must expose only channels backed by the active frame's
  allocated resources. A synthetic bridge must expose every logical G-buffer
  semantic with null resource handles while preserving the backend's real
  normal, depth, and motion metadata.
- Creating a synthetic bridge must not allocate CPU or GPU frame resources,
  require initialized device services, or mutate frame lifecycle state.
- Declaration planning and warmup must request a synthetic bridge through
  `createGBufferBridge()`. They must not duplicate backend metadata or infer it
  from a backend identifier.
- `color.output: "new-version"` must receive a backend-assigned output distinct
  from its input. `color.output: "preserve"` must not receive a new output.
- `{ ran: true }` must commit the assigned color output automatically.
  `{ ran: false }` must alias the planned output to its input and must not
  update history.
- A backend implementation may consume a history write resource after writing
  it in the same pass. The history write declaration must include every
  applicable use, including both storage write and sampled read.
- `PostProcessPassResult.updatedHistoryIds` must contain only declared history
  IDs with write uses. The runtime must reject updates reported with
  `{ ran: false }`.
- A missing active-backend implementation must skip the pass and emit
  `postprocess-implementation-missing-<passId>`. Backends must not dispatch a
  fallback kernel by pass ID.
- Backend runtime implementation instances must remain backend-local and must
  be invalidated or destroyed with their owning device lifecycle.
- `PostProcessPass` must expose implementation factories without constructing
  mock backends or caching implementation instances. Backend runtimes must
  invoke those factories with their owning `IRenderBackend`.
- The base `PostProcessPass.invalidate()` and `destroy()` methods must each emit
  one `change` event with reason `"lifecycle"`. They must not invoke backend
  implementation lifecycle methods. Registry lifecycle methods must preserve
  these notifications for every registered pass; backend runtimes retain
  responsibility for invalidating and destroying their own implementations.
- Shared backend services may generalize backend-specific implementation
  details without changing the logical pass contract. The WebGPU denoiser is
  internal to WebGPU execution; Software and WebGL implementations must not be
  required to expose or emulate that service.

### Lens flare

- `LensFlarePass` must generate screen-space ghosts and halos from visible
  scene-linear HDR highlights. It must default to placement `"hdr"` and order
  `490`, before bloom and tone mapping. It must not discover or bind scene lights.
- Only WebGPU must provide an implementation. Other backends must use the
  existing missing-implementation diagnostic and skip the effect.
- The WebGPU implementation must declare three scaled `rgba16float` transients
  for highlight extraction, features, and blur scratch. It must read its assigned
  color input and write a distinct assigned output. It must not access bloom's
  private textures, require G-buffer channels, or retain temporal history.
- Highlight extraction must use a soft luminance threshold before averaging
  downsample taps. Thresholding must use safely unpremultiplied radiance, while
  extracted RGB and coverage must remain premultiplied.
- Ghost and halo samples outside the image must contribute zero. Source-edge
  fading must precede feature blur, halo offsets and chromatic separation must
  account for the full-resolution aspect ratio, and center samples must remain
  finite. Ghost count must not multiply the configured overall ghost strength.
- Ghosts must convolve the extracted highlights with a normalized soft hexagonal
  aperture before their image-center transforms. The aperture must follow every
  highlight rather than mask the image around the optical center. `ghostRadius`
  must specify its circumradius in image-height units, default to `0.035`, and
  clamp to `[0.005, 0.08]`.
- The aperture must use normalized quadrature over a regular hexagon, preceded
  by separable Gaussian filtering with sigma at least half the quadrature tap
  spacing. Gaussian taps must be no more than one working texel apart. This
  must preserve a readable hexagonal face and prevent holes for subpixel
  highlights as resolution, downsampling, and radius change.
- Halo radial filtering must use a normalized smooth kernel with texel-aware
  sampling density, rather than a few separated rings.
- Halo samples must attenuate by the source-to-target radial area ratio, capped
  at one, so a tiny highlight near the optical center cannot inflate into an
  equally bright large ring. The optical center must remain finite and dark
  when that mapping has zero source radius.
- `maxGhostScale` must default to `2` and clamp to `[1, 4]`. For the nominal
  signed sampling scale `a = -1 + ghostSpacing * index`, the effective scale
  must be `a + sign(a) / maxGhostScale`, treating zero as negative. This must
  keep magnification bounded even at nominal zero scale and preserve distinct
  scales as ghosts approach that limit. Enlarged ghosts must attenuate by their
  magnified area; successive ghosts must use decreasing weights and subtle tints.
- Overall intensity must default to `0.22`, ghost intensity to `0.75`, halo
  intensity to `0.08`, chromatic separation to `0.0007` image heights, and blur
  spacing to `0.75` low-resolution pixels. Ghost chromatic offsets must account
  for their effective sampling scale so enlargement does not amplify dispersion.
- `downsample` must default to `4` and resolve to an integer in `[1, 4]`.
  `ghostCount` must default to `4` and resolve to an integer in `[1, 8]`.
  Non-finite option values must fall back to defaults; finite values must be
  clamped to the documented option ranges.
- Zero overall intensity, or zero ghost and halo intensities together, must
  skip command recording and preserve the incoming color version.
- WebGPU must load `webgpu.postprocess.lensFlare` from
  `src/shaders/webgpu/postprocess/lensFlare.wgsl`. Extraction, horizontal and
  vertical aperture prefiltering, aperture convolution, feature generation,
  horizontal blur, vertical blur, and composition must
  use separate dispatches
  with one shared shader module and immutable per-frame parameters.
- Halo generation must read the extracted highlights independently of the ghost
  aperture filter so its circular response does not inherit the hexagonal shape.
- Blur must filter RGB and coverage together. Composition must add HDR radiance
  and coverage outside the original scene coverage, keep alpha-zero RGB zero,
  and bound stored radiance to the finite `rgba16float` range.
- Backend invalidation must release owned pipelines, uniforms, bindings, and the
  module. Frame textures must remain owned by the post-process resource manager.

### Bloom

- WebGPU bloom must load `webgpu.postprocess.bloom` from
  `src/shaders/webgpu/postprocess/bloom.wgsl` and own one shader module shared
  by its downsample, horizontal blur, vertical blur, upsample, and composite
  compute pipelines.
- These pipelines must select `csDownsample`, `csBlurH`, `csBlurV`,
  `csUpsample`, and `csComposite`, respectively. Combining source ownership
  must preserve separate dispatches and intermediate texture dependencies.
- Horizontal and vertical blur must share one Gaussian filter implementation.
  Their entry points must select fixed sampling axes without rewriting a
  shared direction uniform between dispatches.
- Each entry point must use only its own parameters and required textures.
  Destruction must release the shared module once and every owned pipeline.

### Ambient occlusion

- `SSAOOptions.radius` and `bias` must use view-space distance units on every
  backend. Positive radii below `1` must not be rounded up to a pixel radius.
- `radius` must default to `0.65` and `bias` to `0.025`. GPU implementations
  must project the configured radius into UV offsets using the current
  projection matrix and linear depth. The distance falloff must retain the
  configured view-space radius, independent of resolution and downsampling.
- Perspective reconstruction must account for projection scale and offset;
  orthographic reconstruction must account for view bounds and offset.
- Samples within the depth bias or outside the configured radius must not
  create occlusion. Increasing sample count must not compensate for incompatible
  radius and bias units.

### Backend execution

#### Common Planning

- A renderer-level post-process configuration invalidation must request complete
  scene replay before post-process execution, including when it coincides with
  a local scene edit. Replaying an in-place pass over the preceding frame's
  display-domain output must not substitute for reconstruction of its input.
- `PostProcessPlanner` must resolve enabled passes, deterministic schedule
  order, active-backend implementation, execution
  declaration, eligibility, and resource descriptors exactly once per frame.
- Every post-process plan must consider the complete enabled sequence from
  `scene-linear-hdr` input. Frame-level incremental scheduling must not slice
  the sequence or infer an input color domain from skipped passes.
- When the backend supports post-processing and the snapshot contains an
  enabled pass, frame coordination must reconstruct the complete scene before
  executing post-processing. Software implementations must process the full
  attachment dimensions without consuming scene dirty rectangles.
- Post-process execution must not skip work because scene dirty rectangles are
  empty. Frames with no enabled post-process passes may retain incremental
  scene rendering.
- Promoting scene coverage to a full frame solely for enabled post-processing
  must not reset temporal history. Configuration invalidation, history
  incompatibility, and other frame reset conditions must retain their reset
  behavior.
- GPU backends that allocate frame targets from post-process requirements must
  retain a declaration plan before allocation, then finalize resource
  availability from that retained plan after allocation.
- Availability finalization must reuse the retained execution declarations. It
  must not resolve pass order, instantiate implementations, or call
  `describeExecution()` again.
- Finalization must aggregate pre-scene frame requirements from eligible
  passes. Scene preparation must consume that retained aggregate and must not
  query pass IDs or pass-specific option types.
- An implementation's `describeExecution()` must be called at most once for
  one planned frame. The immutable returned declaration must be retained by the
  plan and reused by subgraph building and execution.
- Missing active-backend implementations must be skipped with a stable warning.
- Required G-buffer and shared-resource availability must be evaluated from the
  declaration. Optional unavailable entries must remain accessible as `null`.
- History and transient descriptor conflicts must fail planning.
- `PostProcessSubgraphBuilder` must expose named imports and a named `color`
  export. GPU backends must compose it under `"postprocess"` and flatten each
  retained pass to one always-retained `"post-process-pass"` outer node.
- The whole-frame compiler must be the only shared GPU compiler invocation.
- Software must consume `PostProcessPlan` directly without constructing or
  compiling a GPU Render Graph.

#### Resource Binding and Lifecycle

- The runtime must prepare only descriptors retained in the current plan.
- Backend managers and post-process pools must retain allocation, aliasing,
  native-handle, resize, device-loss, and destruction ownership.
- Before execution, the backend binding must create one fixed execution context
  with a declaration-checked resource accessor.
- For `"new-version"`, `color.input` and `color.output` must be different
  physical resources. For `"preserve"`, `color.output` must be `null`.
- A successful result must advance the backend color target automatically.
  A skipped result must retain the previous physical target and record the
  planned-to-resolved logical alias.
- History writes must remain pending until the enclosing backend frame commits.
  Abort, device loss, execution failure, and `{ ran: false }` must not commit
  them.
- Camera jitter and previous transform state must use the same enclosing frame
  transaction boundary. A failed or aborted frame must not advance either
  state.
- Software, WebGL, and WebGPU temporal camera services must delegate that
  transaction to `TemporalFrameState`. Backend binding caches must not
  duplicate jitter checkpoints or pending previous-view-projection ownership.
- Warmup must use the same planner and declaration validation with synthetic
  availability. It must not allocate frame resources.
- `PostProcessPlanner` must emit planning warnings directly through
  `Logger.warn` with scope `"PostProcessPlanner"`, retaining the existing warning
  keys and global once-key deduplication. Its declaration and finalization
  requests must emit warnings by default and may set `emitWarnings: false` to
  suppress log output without changing validation or pass eligibility.
- `BackendPostProcessRuntime.planWarmup()` must suppress planner warnings in
  both declaration and finalization. Suppression must not change global Logger
  configuration or consume once keys, so a later render can emit the warning.
- Built-in backend pass implementations must emit log-only execution warnings
  directly through `Logger.warn`. Execution contexts and shared post-process
  services must not relay warning callbacks.

#### WebGPU

- The fixed WebGPU context must expose the command encoder, frame services,
  shared post-process services, and a typed resource accessor.
- `WebGPUPostProcessRuntime` must directly own common sampler, bind-group cache,
  Hi-Z service access, and one lazy `WebGPUDenoiser`. A second shared-context
  lifecycle owner must not exist.
- `WebGPUDenoiser` must own its shader modules, compute pipelines, uniform
  buffers, and binding cache. It must invalidate texture bindings on resize,
  invalidate shader-owned resources on shader runtime changes, and release all
  owned resources with `WebGPUPostProcessRuntime`.
- WebGPU parameter writers and buffer allocations must use the compact uniform
  sizes in the [WebGPU contract](webgpu.md). Denoising and trace buffers must not
  retain unused trailing vectors. Scalar-only display parameter blocks must not
  be rounded up to 16 bytes solely because they are uniforms.
- SSGI must use the shared WebGPU denoiser and must not expose a separate legacy
  denoise parameter-packing API. Tools inspecting SSGI settings should use
  `resolveSSGIOptions()`.
- `WebGPUDenoiser` must not allocate graph textures, submit command buffers, or
  advance the color target. A consuming pass must declare every denoise source,
  scratch, and output use and pass the graph-owned textures to the service.
- A consuming pass may denoise back into its source only when it provides a
  distinct scratch texture and declares the source for both storage write and
  sampled read.
- Pass implementations should write final temporal results directly to their
  declared history write resource when that resource is also consumed later in
  the same pass. They must declare every storage-write and sampled-read use and
  must not introduce a shared copy service for pass-local transfers.
- Hi-Z must be declared as required shared resource
  `"backend:frame-hiz"` and obtained through `getShared()`.
- Frame bindings, lighting state, and prepared volumetric lighting are backend
  services, not graph-resource metadata. The fixed WebGPU execution context
  must expose typed nullable `volumetricLightingData` directly. Warmup must
  supply `null` without preparing scene lights.
- Built-in shared-resource IDs must be resolved through one WebGPU catalog that
  defines graph bindings, allocation groups, availability, and execution-time
  texture access. Unknown custom IDs must remain unavailable.
- WebGPU frame-target requirements must be derived from retained execution
  declarations. Feature analysis must not infer consumers from built-in pass
  IDs. An optional planar-reflection-mask declaration must still request mask
  allocation so the pass may consume it when available.
- Motion history copies must use
  `copyGBufferToHistory("motion", historyId)` and must validate both the source
  read and history write declarations.
- SSR traversal must retain a front-to-back depth crossing as a candidate
  intersection before advancing beyond it. Refined intersections must have a
  positive mip-zero scene depth and a depth error within the configured
  thickness; a depth discontinuity alone must not establish a hit.
- An SSR ray miss on eligible geometry must contribute zero radiance and
  confidence to the same temporal blend used for a hit. Valid reprojected
  history must decay through that blend rather than being discarded immediately
  or retained indefinitely. Invalid history, background pixels, disabled
  intensity, and surfaces outside the roughness limit must produce zero when
  there is no current contribution.
- Rough-surface SSR must average the configured `SSROptions.raysPerPixel`
  samples, including zero-valued misses. The option must default to `4` and
  resolve to an integer in `[1, 8]`. Mirror-smooth surfaces may trace one ray.
- SSR must keep temporal radiance history independent of spatial reconstruction.
  Spatial filtering must write a distinct transient display result and must not
  overwrite the radiance history sampled by the next frame.
- SSR must retain temporal log-luminance moments and an effective frame count
  under the same validity, reset, and commit rules as radiance history. Spatial
  reconstruction must use that noise estimate and receiver roughness to bound
  its footprint and protect reliable reflected image edges. Stable low-noise
  radiance must not acquire additional blur merely because more frames elapse.
- SSR reconstruction must bypass spatial filtering on mirror-smooth surfaces
  with roughness below `0.05` and must reduce mixing across roughness boundaries,
  so noise reduction on rough surfaces does not blur neighboring mirrors.

#### WebGL

- The fixed WebGL context must expose GL, fullscreen draw helpers, and a typed
  resource accessor.
- Built-in fullscreen effects must pass their own fragment file definition to
  `createFullscreenSlot()` and await the slot's `warmupAsync()` or
  `tryGetAsync()` before using the program.
- G-buffer, history, transient, and shared textures must be obtained through
  the accessor, never through dynamically injected properties.
- The graph-assigned color output must be bound as the final framebuffer target
  and committed automatically when the implementation reports success.

#### Software

- The fixed Software context must expose frame attachments and a CPU resource
  accessor. It must not synthesize pass-specific canvas or shadow-sampling
  services.
- The Software executor must not switch on `passId` to construct different
  context shapes.
- The built-in volumetric lighting pass provides a WebGPU implementation only;
  Software and WebGL runtimes must skip it as a missing implementation and emit
  `postprocess-implementation-missing-volumetric`.
- In-place CPU effects must declare color `{ access: "read-write", output:
  "preserve" }`.

## Usage

### Cross-backend declarations

Logical passes are registered only with the post-process registry. Scene
incremental rendering does not require a second pass registration:

```ts
const postProcess = new PostProcessPassRegistry();
postProcess.registerPass(new ToneMappingPass({ enabled: true }));
postProcess.registerPass(new GammaPass({ enabled: true }));
```

```ts
class CustomWebGPUImplementation {
	public describeExecution(): PostProcessExecutionDeclaration {
		return {
			color: { access: "read", output: "new-version" },
			transients: [{
				descriptor: { id: "custom:scratch", format: "rgba16float" },
				uses: [{ access: "write", usage: "storage" }],
			}],
		};
	}

	public execute(request, context): PostProcessPassResult {
		const source = context.resources.color.input;
		const target = context.resources.color.output;
		const scratch = context.resources.getTransient("custom:scratch");
		// Record commands from source through scratch into target.
		return { ran: true };
	}
}
```

### Backend execution

```ts
class CustomPass extends PostProcessPass {
	public constructor() {
		super({
			id: "custom",
			schedule: { placement: "ldr", order: 5 },
			enabled: true,
			implementations: {
				webgpu: () => new CustomWebGPUImplementation(),
			},
		});
	}
}
```

## Diagnostics

### Cross-backend declarations

- Malformed declarations must fail planning and identify the backend, pass ID,
  resource ID, and every detected violation.
- Duplicate history or transient IDs with incompatible descriptors must fail
  planning; the runtime must not select the first descriptor.
- Missing required G-buffer channels must retain the
  `postprocess-requirement-missing-<passId>` diagnostic.
- Missing required backend-shared resources must retain the
  `postprocess-backend-shared-unavailable-<passId>` diagnostic.
- Exceptions during execution must abort the active post-process transaction.
- Temporal camera state derived from frame requirements must remain tentative
  until the enclosing backend frame commits. Abort must restore the previous
  jitter sequence and view-projection state.

### Backend execution

- Undeclared accessor calls must throw and identify the pass and resource.
- `{ ran: false, updatedHistoryIds: [...] }` must abort the transaction.
- A history update not declared with a write use must abort the transaction.
- A missing required physical binding after successful planning is a backend
  invariant violation and must abort the frame.
- Runtime attempts must preserve `lastAttempt` and `lastSuccessful`; only a
  committed enclosing frame may update `lastSuccessful`.

## Verification

```bash
bun tests/static/pipeline/test_incremental_frame_planner.mjs
bun tests/static/postprocess/test_renderer_postprocess_registry.mjs
bun tests/static/webgpu/test_webgpu_post_graph.mjs
bun tests/static/webgpu/test_webgpu_ssr_intersections.mjs
bun tests/static/postprocess/test_postprocess_execution_declarations.mjs
bun tests/static/postprocess/test_lens_flare_pass.mjs
bunx tsc --noEmit
```

`tests/browser/playwright/webgpu_ssr.spec.ts` executes the actual SSR shader
against controlled depth and history textures. It covers jittered depth
crossings, depth-edge rejection, temporal miss decay, and ineligible pixels.
It also checks roughness- and variance-guided reconstruction of fine reflected
edges, convergence, noise suppression, and emitter chromaticity.
`tests/browser/playwright/webgpu_ssao.spec.ts` checks actual AO contacts across
perspective and orthographic projections, resolutions, and downsample factors.
Flat surfaces, disabled intensity, and samples inside the bias remain unoccluded.

## Related Documents

- [Rendering architecture](../architecture/rendering.md)
- [Render Graph architecture](../architecture/render-graph.md)
- [WebGPU contract](webgpu.md)
- [WebGL contract](webgl.md)
- [Software backend contract](software.md)
