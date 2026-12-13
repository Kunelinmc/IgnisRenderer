# Renderer

Use `Renderer` to display a `Scene`, manage frame execution, configure post-processing, handle backend events, and release resources.

## Overview

Use `Renderer` as the main entry point for displaying a `Scene` on an
`HTMLCanvasElement`. This guide covers the public application workflow:
choosing a backend, configuring a scene and camera, rendering frames, handling
canvas resizing and device events, and releasing resources.

The examples use only exports from the package root. Backend implementation,
frame pipeline internals, and native graphics handles are outside the scope of
this document.

A renderer needs a canvas and one rendering backend. IgnisRenderer provides
`WebGPUBackend`, `WebGLBackend`, and `SoftwareBackend`; choose the backend that
matches the environments your application supports.

WebGPU and WebGL use forward scene lighting and can write additional surface
attachments for post-processing. Projected `Decal` objects are supported only
by `SoftwareBackend`; WebGPU and WebGL ignore them.

Each backend instance belongs to one `Renderer` for its entire lifetime. Create
a new backend instance when creating another renderer, even after the first
renderer has been destroyed.

`Renderer` creates a default `Scene` and, if you omit the initial camera, a
default `Camera`. Read them through `renderer.scene` and `renderer.camera`, or
bind your own objects with `setScene()` and `setCamera()`.

For unlit rendering, use `UnlitMaterial` or set a material's `shading` to
`ShadingModel.Unlit`. Both are exported from the package root.

This guide describes the WebGPU screen-space global illumination pass exposed
by `ScreenSpaceGlobalIlluminationPass`.

SSGI traces a small number of diffuse rays through the visible frame depth
hierarchy. It reuses temporal history and depth/normal-aware filtering to keep
the default cost suitable for real-time rendering.

SSGI is limited to geometry and radiance already visible on screen. It must not
be treated as a replacement for probes, baked lighting, or path tracing.

## API

### Renderer workflow

#### Creating a renderer

Use `new Renderer(canvas, backend, camera?, options?)`. The first two arguments
are required. Pass `null` for `camera` to use the default camera with custom
options.

- `canvas`: the `HTMLCanvasElement` that receives rendered output.
- `backend`: a new backend instance dedicated to this renderer.
- `camera`: an optional initial `Camera`. If it has no parent, the renderer
  adds it to the default scene.
- `options.displayOutput`: optional display settings. SDR is the default. Use
  `mode: "auto"` to activate HDR when the backend, browser, and display support
  it, or `mode: "hdr"` to request HDR with observable fallback.
- `options.transparentOutput`: set to `true` for a premultiplied-alpha canvas.
  The default is opaque.

Call `initialize()` before performing optional setup that needs an initialized
graphics device. Although the first `renderFrame()` can initialize the renderer
automatically, explicit initialization makes startup failures easier to handle.

#### Scene and camera

Read the active objects from `renderer.scene` and `renderer.camera`.

Use `setScene(scene)` to switch scenes and `setCamera(camera)` to switch the
active view. Each call checks that the active camera belongs to the active
scene. To replace both, add the new camera to the current scene, call
`setCamera(newCamera)`, move that camera to the new scene, then call
`setScene(newScene)` before rendering again.

`Camera.inverseViewMatrix` and `inverseProjectionMatrix` compute inverses of
the current camera matrices on every access, including after matrix replacement
or direct element edits and for custom capture projections. The getters reuse
their output matrices. Treat the returned matrices as read-only; clone them
when an independent copy is needed. Access throws when
the source matrix is non-finite or singular, or its inverse is non-finite.

Changes to the active scene normally make a future frame eligible for
rendering. Call `requestRender()` after application state changes that are not
represented by the scene, camera, textures, or other renderer-managed objects.

For static hierarchies, initialize transforms with the `Node` constructor or
use `setPosition()`, `setRotation()` and `setScale()`. The engine can skip
unchanged branches during world-matrix synchronization. Direct edits such as
`node.position.x = 5` still work. Reading or replacing a mutable transform
object keeps that data eligible for checks because a retained reference can
change later. Synchronization does not itself schedule an on-demand frame.

#### Rendering frames

Choose one frame scheduling style:

- `renderLoop()` schedules serialized animation frames and returns an
  idempotent function that stops the loop. Repeated calls while the loop is
  active return the same stop function.
- `renderFrame(nowMs)` renders at most one frame and does not schedule another
  frame. Pass a timestamp from the same time base as `performance.now()` or
  `requestAnimationFrame`.

Do not call `renderFrame()` concurrently. Its result reports whether work was
rendered or skipped because an on-demand renderer was already clean:

```ts
const result = await renderer.renderFrame(performance.now());
if (result.rendered === false) {
	console.log(result.reason);
}
```

A rejected frame remains eligible for retry. Call `renderFrame()` again after
handling the error; the next attempt reconstructs the complete frame before
partial reuse resumes.

Incremental rendering preserves local updates when post-processing is disabled
and their effects can be bounded. Enabling any post-process pass causes each
rendered frame to reconstruct the complete scene and run the enabled effect
chain. Scene edits with active shadows
or visible planar reflections conservatively redraw the full frame as well.

Use `requestRender("postfx")` for application-owned post-process invalidation.
It redraws the complete scene and post-process chain and resets temporal
history. Ordinary full-frame rendering for enabled effects preserves valid
temporal history.

After `renderFrame()` completes, read `result.incremental.plan` for the
frame's reason mask, first pass, and temporal-history reset decision.

Register renderer-specific pipeline stages through `renderer.pipeline`. Each
renderer owns its stage registration state; changing another renderer's frame
stages cannot affect this renderer.

#### Canvas size

`initialize()` calls `resizeCanvas()` once. Call it again whenever the canvas
element's displayed size changes. It updates the drawing buffer for the current
device pixel ratio and refreshes the camera aspect ratio.

For layouts that can resize without a window resize, prefer `ResizeObserver`.

#### Events and diagnostics

Subscribe with `renderer.on()` to observe commonly useful lifecycle events:

- `tick`: emitted when a frame attempt begins, with `now` and `deltaTime` in
  milliseconds.
- `framestart` and `frameend`: emitted around a rendered frame.
- `devicelost`: reports that the active graphics device or context was lost.
- `devicerestored`: reports that restoration completed.
- `displayoutputchange`: reports runtime HDR/SDR transitions and their resolved
  state.

Use `getDisplayOutputState()` after initialization to inspect the active
dynamic range, color space, and fallback reason. Use
`setDisplayOutput({ mode, exposure, hdrHeadroom })` to switch modes without
recreating the renderer. Reconfiguration waits for an active frame to finish.

`getBackendDebugInfo()` returns a best-effort diagnostic snapshot. Check its
`available` property before reading optional device, limit, or feature fields.
Diagnostic identifiers can be absent or redacted and should not be used for
feature decisions.

#### Cleanup

Keep the stop function returned by `renderLoop()` when the application needs to
pause rendering. Call `destroy()` when the renderer is no longer needed.
Destruction stops the active loop, waits for an in-progress frame, and releases
renderer resources. A destroyed renderer cannot be reused; create a new
renderer and backend instead.

### Screen-space global illumination

- The built-in implementation supports WebGPU perspective cameras.
- The default trace runs at half resolution with one ray per pixel.
- The pass owns its temporal history and does not require TAA.
- `maxDistance`, `thickness`, and `normalBias` use world-space units.
- `downsample`, `raysPerPixel`, and `maxSteps` control the primary performance
  cost.
- Orthographic cameras must skip the pass and preserve the input color.

### Vertex formats

Advanced backend pipeline descriptors may use the exported `VertexFormat`
type. In addition to the existing 32-bit and `unorm8x4` formats, it supports
`"float16x2"`, `"snorm16x4"`, and `"unorm16x4"`. These formats preserve
floating-point shader inputs while reducing vertex-buffer bandwidth.

## Usage

### Renderer workflow

The following example creates a renderer, uses its default scene and camera,
keeps the canvas resolution synchronized with its displayed size, and cleans
up all renderer-owned resources:

```ts
import {
	Renderer,
	WebGPUBackend,
	type RenderBackendDeviceLostInfo,
} from "ignisrenderer";

const canvas = document.querySelector<HTMLCanvasElement>("#viewport");
if (!canvas) {
	throw new Error("Canvas #viewport was not found.");
}

const renderer = new Renderer(canvas, new WebGPUBackend(), null, {
	displayOutput: { mode: "auto" },
});

await renderer.initialize();

const output = renderer.getDisplayOutputState();
if (output?.fallbackReason) {
	console.warn("Display HDR fallback:", output.fallbackReason);
}

const resizeObserver = new ResizeObserver(() => {
	renderer.resizeCanvas();
});
resizeObserver.observe(canvas);

const handleDeviceLost = ({ info }: {
	info?: RenderBackendDeviceLostInfo;
}): void => {
	console.warn("Rendering device lost.", info?.message);
};
renderer.on("devicelost", handleDeviceLost);

const stopRenderLoop = renderer.renderLoop();

async function dispose(): Promise<void> {
	stopRenderLoop();
	resizeObserver.disconnect();
	renderer.off("devicelost", handleDeviceLost);
	await renderer.destroy();
}
```

To use an application-created scene and camera:

```ts
import {
	Camera,
	Renderer,
	Scene,
	WebGLBackend,
} from "ignisrenderer";

const scene = new Scene();
const camera = scene.add(new Camera({
	fov: 60,
	near: 0.1,
	far: 5000,
}));
camera.position.set(0, 2, 5);

const renderer = new Renderer(canvas, new WebGLBackend(), camera);
renderer.setScene(scene);

await renderer.initialize();
await renderer.renderFrame(performance.now());
await renderer.destroy();
```

### Screen-space global illumination

```ts
import { ScreenSpaceGlobalIlluminationPass } from "ignisrenderer";

renderer.postProcess.registerPass(new ScreenSpaceGlobalIlluminationPass({
	enabled: true,
	options: {
		downsample: 2,
		raysPerPixel: 1,
		maxSteps: 24,
		maxDistance: 8,
		historyWeight: 0.9,
	},
}));
```

Applications should lower `maxSteps` before increasing `downsample` when SSGI
exceeds the desired GPU budget. Increasing `raysPerPixel` improves convergence
but multiplies the trace work directly.

### Screen-space lens flare

`LensFlarePass` generates soft hexagonal ghosts and circular halos from visible
HDR highlights on WebGPU. Larger ghosts fade with their magnified area, and
their magnification stays below `maxGhostScale` even near the image center.
It runs before bloom and tone mapping by default, so bloom also softens its
features. It does not require bloom to be enabled. Sources outside the image or
lights without a visible bright surface do not generate flares. WebGL and
Software skip this pass with a missing-implementation warning.

```ts
import { LensFlarePass } from "ignisrenderer";

const lensFlare = new LensFlarePass({
	enabled: true,
	options: {
		threshold: 1,
		intensity: 0.22,
		ghostCount: 4,
		downsample: 4,
	},
});
renderer.postProcess.registerPass(lensFlare);
```

| Option | Default | Range and units |
| --- | --- | --- |
| `threshold` | `1` | HDR luminance, `[0, 65504]` |
| `softKnee` | `0.5` | Soft threshold width in luminance units, `[0, 65504]` |
| `intensity` | `0.22` | Overall contribution, `[0, 10]`; zero skips the pass |
| `ghostIntensity` | `0.75` | Ghost contribution, `[0, 4]` |
| `ghostCount` | `4` | Integer in `[1, 8]` |
| `ghostSpacing` | `0.3` | Spacing along the image-center vector, `[0, 1]` |
| `ghostRadius` | `0.035` | Hexagonal aperture circumradius in image-height units, `[0.005, 0.08]` |
| `maxGhostScale` | `2` | Upper bound on ghost magnification, `[1, 4]` |
| `haloIntensity` | `0.08` | Halo contribution, `[0, 4]` |
| `haloRadius` | `0.32` | Fraction of image height, `[0, 1]` |
| `haloWidth` | `0.04` | Radial sampling spread in image-height units, `[0, 0.25]` |
| `chromaticAberration` | `0.0007` | RGB sampling separation in image-height units, `[0, 0.05]` |
| `blurRadius` | `0.75` | Low-resolution blur tap spacing in pixels, `[0, 8]` |
| `edgeFade` | `0.1` | Source fade distance from an image edge in UV units, `[0, 0.5]` |
| `downsample` | `4` | Integer divisor of width and height in `[1, 4]` |

Increasing `downsample` reduces the feature-generation and blur cost. Lower it
when small highlights or sharp flare shapes need more detail. Thresholding uses
scene radiance before display exposure. Non-finite options use their defaults.
The hexagonal aperture spreads each highlight, so small sources show its shape
most clearly. `ghostRadius` controls that footprint; `maxGhostScale` applies a
smooth bound rather than clipping several ghosts to an identical size. Large
bright surfaces produce softer shapes. This is an artistic screen-space lens
approximation rather than a simulation of a measured optical system.
The aperture and halo filters increase their sample counts with their projected
radius to avoid dotted or banded shapes. High resolutions, small `downsample`,
and large radii therefore increase filtering cost together.

## Troubleshooting

### Renderer workflow

- `Renderer.initialize(): already initialized.`: call `initialize()` only once.
  Rendering methods can be used after that promise resolves.
- A method reports that it cannot run after `destroy()`: create a new
  `Renderer` with a new backend instance.
- `Renderer.renderFrame() cannot run concurrently.`: await the current frame
  before requesting another manual frame.
- Scene or camera binding reports that the camera is not in the scene: add the
  camera to that scene before calling `setScene()` or `setCamera()`.
- The output size does not match the layout: ensure the canvas has a non-zero
  displayed size and call `resizeCanvas()` after the layout changes.
- `getBackendDebugInfo().available` is `false`: initialize the renderer first.
  Some environments may still withhold optional diagnostics.
- A backend is unavailable in the current browser: select a supported backend
  and create a new renderer. Do not attach the existing backend instance to a
  replacement renderer.
- An explicit HDR request resolves to SDR: inspect `fallbackReason`. Rendering
  remains usable, so this condition does not reject initialization.
- `DisplayOutputOptions.exposure` or `hdrHeadroom` is outside its documented
  range: provide exposure in `[0, 64]` and headroom in `[1, 16]`.

### Screen-space global illumination

- `webgpu-ssgi-orthographic-disabled` means the active camera is not supported.
- A missing `depth`, `normal`, `albedo`, `metallic`, or `motion` G-buffer
  semantic makes the pass ineligible.
- A missing `backend:frame-hiz` shared resource makes the pass ineligible.
- History is discarded after resize, camera reset, declaration changes, or
  option changes.

## Compatibility

### Renderer workflow

`Renderer` uses `new Renderer(canvas, backend, camera?, options?)`.
`RendererOptions` contains only optional renderer configuration such as
`displayOutput` and `transparentOutput`.

`renderer.alphaMode` reports `"opaque"` by default or `"premultiplied"` when
constructed with `transparentOutput: true`. It is readonly for the renderer's
lifetime.

Backend instances are single-use renderer dependencies. Code that replaces or
recreates a renderer must also construct a new backend instance.

Display HDR is implemented by WebGPU and Software, and by WebGL when Chromium
exposes a verified `RGBA16F` Display-P3 drawing buffer. Unsupported WebGL
browsers and devices continue rendering through SDR and report a fallback
reason for explicit HDR requests. Existing code remains SDR unless it opts into
`"auto"` or `"hdr"`.

SDR tone mapping applies the fitted ACES curve to the brightest exposed RGB
channel and scales all channels together. Bright emissive surfaces and their
attenuated reflections retain the same scene-linear color ratios instead of
shifting toward white at different intensities. Neutral colors retain the
fitted ACES grayscale response. Display HDR keeps its soft-shoulder mapping.

`Renderer` registers enabled `ToneMappingPass` and `GammaPass` instances by
default. Register additional effects only with `renderer.postProcess`.
Post-process passes have no incremental schedule or secondary registration
with the frame pipeline.

Post-process implementation instances belong to the active backend. Register
logical passes with the renderer and let its backend manage their resources.
Pass `invalidate()` and `destroy()` methods publish lifecycle change
notifications; they do not release backend implementation resources directly.
The former test-oriented `PostProcessPass.getImplementation()` method is
removed. See the [migration guidance](../migrations/README.md) for direct
implementation integrations.

Tone mapping and display encoding require enabled post-process passes (or
equivalent custom passes with matching color contracts) on all three backends.
Disabling `ToneMappingPass` or `GammaPass` no longer triggers automatic
presentation conversion. Incomplete color domains produce a deduplicated
warning that display results may not match expectations; presentation copies
the current color with output-range and alpha handling only. Passes whose input
color domain does not match still skip execution. HDR capability fallback to
SDR remains independent of this behavior.

### Screen-space ambient occlusion

SSAO radius and depth bias use view-space distance units on every backend.
The defaults are `radius: 0.65` and `bias: 0.025`; GPU sampling projects that
radius using camera depth and projection, so its physical reach remains stable
when resolution changes. Keep bias well below the radius to preserve contact
occlusion.

### Screen-space reflections

SSR averages four reflection rays per rough pixel by default and accumulates
radiance and noise statistics between frames. Display reconstruction is filtered
separately, with a footprint adapted to roughness and estimated noise.
`SSROptions.raysPerPixel` accepts `1` through `8`; higher values reduce sampling
noise at higher tracing cost. Mirror-smooth surfaces use one ray.

## Related Documents

- [Interaction](interaction.md)
- [Compute runtime](compute-runtime.md)
- [Renderer contract](../contracts/renderer.md)
- [Migration guidance](../migrations/README.md)
