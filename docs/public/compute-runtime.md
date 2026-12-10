# Compute Runtime

Use `ComputeRuntime` to create GPU resources, dispatch application-defined WGSL kernels, and read results through the WebGPU backend.

## Overview

Use `ComputeRuntime` to run application-defined WGSL compute work on the WebGPU
backend. It provides a compact API for creating GPU resources, uploading data,
dispatching kernels, and reading results back into JavaScript.

This guide covers the public `ComputeRuntime` workflow. It is intended for
WebGPU applications that need general-purpose GPU work alongside rendering.

A compute job usually follows this lifecycle:

1. Initialize a `WebGPUBackend`.
2. Create a `ComputeRuntime` from that backend.
3. Create the buffers, textures, and samplers needed by the job.
4. Compile a kernel with `createKernel()`.
5. Dispatch the kernel and await its completion ticket.
6. Read back any CPU-visible results.
7. Destroy the runtime when the compute resources are no longer needed.

`ComputeRuntime` implements `IComputeRuntime`, so application code can depend
on the interface while using the WebGPU implementation today.

Buffers, textures, samplers, shader modules, pipelines, and binding groups are
opaque renderer resources. Their readonly `kind` identifies the resource type;
native handles and backing storage are private. Keep application source data
separately, pass the original resource facades to bindings and commands, and
call `destroy()` when finished. Repeated destruction is harmless. Resources
from another backend or a retired device/context generation cannot be reused;
create replacement resources after restoration.

WebGL applications may use `WEBGL_AUXILIARY_RASTER_EXTENSION` for scheduled
offscreen raster work. The facade supplies scope-owned resources and a safe
encoder without exposing `WebGL2RenderingContext` or native WebGL resources.

## API

### WebGL auxiliary raster

Resolve `WEBGL_AUXILIARY_RASTER_EXTENSION` from an initialized WebGL backend or
renderer. `execute()` schedules one scoped task. Resources created by the task
are valid only until its callback settles and are then destroyed automatically.

Requests default to `idle-only` frame scheduling and reject on context loss.
Use `between-passes` only for work that may safely run at an active frame
boundary, and use `retain-pending` only when replay against a restored context
generation is valid. Required WebGL extensions are revalidated immediately
before execution.

```ts
import {
	Renderer,
	WEBGL_AUXILIARY_RASTER_EXTENSION,
	WebGLBackend,
} from "ignisrenderer";

const backend = new WebGLBackend();
const renderer = new Renderer(canvas, backend);
await renderer.initialize();

const raster = renderer.requireBackendExtension(
	WEBGL_AUXILIARY_RASTER_EXTENSION,
);
await raster.execute({
	label: "offscreen-raster",
	task: async ({ encoder, resources }) => {
		// Create scoped resources, encode raster work, and return CPU data.
	},
});
```

### Compute workflow

#### Creating a runtime

Construct `ComputeRuntime` with an initialized `WebGPUBackend` or an
`IWebGPUComputeFacade`. Keep a reference to the backend when you create your
`Renderer`; the renderer itself is not a compute source.

```ts
import {
	ComputeRuntime,
	Renderer,
	WebGPUBackend,
} from "ignisrenderer";

const backend = new WebGPUBackend();
const renderer = new Renderer(canvas, backend);
await renderer.initialize();

const runtime = new ComputeRuntime(backend);
```

The backend must finish initialization before the runtime is created, because
compute submission and readback require an active WebGPU device and queue.

#### Resources and uploads

- `createBuffer()`, `createTexture()`, and `createSampler()` create resources
  owned by the runtime.
- `writeBuffer()` uploads bytes to a buffer and supports an optional byte
  offset.
- `writeTexture()` uploads texture data. Supply a positive `bytesPerRow` that
  matches the uploaded layout.

To upload an existing engine `Texture`, pass a source descriptor to the concrete
WebGPU runtime's `createTexture()` method:

```ts
const inputTexture = runtime.createTexture({
	source: sourceTexture,
	label: "ComputeInput",
	usage: TextureUsage.CopySrc,
});
```

Here `sourceTexture` is an engine `Texture`, and `TextureUsage` is imported from
`ignisrenderer`. The runtime derives the sampling format, dimensions, and authored
mips, then uploads them using their source layout. Source descriptors accept only
`source`, `usage`, and `label`; allocation fields such as `width` or `format`
cannot be combined with `source`. Source initialization supports single-layer 2D
textures.

Omitting `usage` defaults to sampling. Explicit `usage` selects the requested
uses instead; the example requests readback without sampling. Copy-destination
usage is always added for initialization. External canvas and video sources also
add render-attachment usage and use native image copying when available.
Unsupported format/usage combinations throw before allocation. If the allocated
format differs, tightly packed native raw float16 and float32 data can be
converted between R, RG, and RGBA floating-point formats. Unsupported raw
conversions, including cross-format conversions with explicit row strides,
throw instead of reinterpreting the source bytes.
Depth/stencil source initialization supports `depth16unorm` and `stencil8`;
other depth/stencil formats throw before allocation. External sources targeting
integer or signed-normalized formats use CPU pixel fallback.

The result is an independent snapshot. Later source changes do not update it,
and additional mips are not generated automatically. Destroy the resource or its
runtime when finished. A failed upload releases the new allocation. This
source descriptor is supported by concrete `ComputeRuntime`; `IComputeRuntime`
continues to accept allocation descriptors with explicit dimensions and format.

Choose usage flags for every operation you plan to perform. For example, a
texture written by a kernel and later read by JavaScript needs both
storage-binding and copy-source usage.

#### Kernels and dispatch

`createKernel()` compiles WGSL asynchronously and returns an `IComputeKernel`.
Its binding schema describes the resources managed in bind group 0:

- Every `key` and binding index is unique.
- Each binding type is `"buffer"`, `"texture"`, or `"sampler"`.
- The resources passed to `dispatch()` use the same keys and compatible types.
- Resources and binding overrides must be live facades from the same backend.
  Their `kind` determines the binding type; native objects and fabricated
  resource-shaped objects are rejected.
- The default WGSL entry point is `csMain`.
- `workgroupSize` should match the shader's `@workgroup_size`.

A `"buffer"` binding also accepts `{ buffer, offset, size }`, where `buffer`
is an `IRenderBuffer` from the same backend and `offset` and `size` are optional.
The range is forwarded to binding creation without changing those values. A
range over a runtime-owned buffer retains that buffer while the dispatch is
in flight, including when another range references the same buffer.

Choose one dispatch form:

- `dispatch: { x, y, z }` supplies workgroup counts directly.
- `dispatch2D: { width, height, depth? }` supplies logical dimensions.
  `ComputeRuntime` converts width and height to workgroup counts using the
  kernel's `workgroupSize`.

`dispatch()` returns a `ComputeDispatchTicket`. Await `ticket.done` before
reading results. Calling `destroy()` on a runtime-owned resource immediately
prevents further use; native disposal waits for dispatches that retain it.

#### Readback and cleanup

`readBuffer()` returns raw bytes and a `toFloat32()` helper.

`readTexture()` returns the raw WebGPU copy layout together with image
dimensions and conversion helpers. Prefer `toRGBAFloat32()` when you need a
tightly packed RGBA array; it removes row padding and supports
`RGBA8Unorm`, `BGRA8Unorm`, and `RGBA16Float`.

`toNormalizedRGBA8Float32()` is available for `RGBA8Unorm` and `BGRA8Unorm`
when all channels should be normalized to the 0–1 range.

Call `destroy()` on short-lived kernels, buffers, or textures when they are no
longer needed. Calling `runtime.destroy()` releases everything still owned by
the runtime, including samplers, and makes the runtime unavailable for further
work.

## Usage

### Compute workflow

This job writes one value to a storage buffer and reads it back after the
dispatch completes. WebGPU derives the binding layout from the resources the
entry point uses, so the shader must access the buffer declared in the schema.

```ts
import {
	BufferUsage,
	ComputeRuntime,
	Renderer,
	WebGPUBackend,
	type IComputeRuntime,
} from "ignisrenderer";

async function runKernel(runtime: IComputeRuntime): Promise<void> {
	const result = runtime.createBuffer({
		size: Float32Array.BYTES_PER_ELEMENT,
		usage: BufferUsage.Storage | BufferUsage.CopySrc,
	});

	const kernel = await runtime.createKernel({
		label: "ComputeExample",
		code: `
@group(0) @binding(0) var<storage, read_write> result: f32;

@compute @workgroup_size(1, 1, 1)
fn csMain() {
	result = 42.0;
}
`,
		bindings: [{ key: "result", binding: 0, type: "buffer" }],
		workgroupSize: { x: 1, y: 1, z: 1 },
	});

	const ticket = kernel.dispatch({
		resources: { result },
		dispatch: { x: 1, y: 1, z: 1 },
	});
	await ticket.done;
	const readback = await runtime.readBuffer({ buffer: result });
	console.log(readback.toFloat32()[0]); // 42
	kernel.destroy();
	result.destroy();
}

const backend = new WebGPUBackend();
const renderer = new Renderer(canvas, backend);
await renderer.initialize();

const runtime = new ComputeRuntime(backend);
try {
	await runKernel(runtime);
} finally {
	runtime.destroy();
	await renderer.destroy();
}
```

## Troubleshooting

### Compute workflow

- The runtime reports that it needs an initialized device and queue: call
  `renderer.initialize()` before constructing the runtime, and pass the
  initialized backend rather than the renderer.
- Kernel creation reports a duplicate key or binding: make every schema key and
  binding index unique, and match the WGSL declarations.
- Dispatch reports a missing or mismatched resource: compare each
  `resources` entry with the kernel's binding schema.
- Dispatch rejects its dimensions: provide exactly one of `dispatch` or
  `dispatch2D`, using positive integers.
- Texture upload rejects `bytesPerRow`: provide a positive row stride that
  matches the source data and WebGPU's requirements for the copy.
- Texture conversion rejects the format: use `toRGBAFloat32()` only with a
  supported format, or inspect `readback.bytes` and `bytesPerRow` directly.
- A method reports that the runtime or kernel is destroyed: create a new
  runtime or kernel instead of reusing a released instance.

## Compatibility

### Compute workflow

`ComputeRuntime` accepts direct WebGPU compute sources. Keep the
`WebGPUBackend` reference used to construct the renderer and pass that backend
to `ComputeRuntime`.

Custom `IWebGPUComputeFacade` implementations return
`Promise<IComputePipeline>` from `createComputePipeline()`. Await pipeline
creation before using pipeline-dependent resources.

Existing `toNormalizedRGBA8Float32()` calls remain supported for
`RGBA8Unorm` and `BGRA8Unorm`. Use `toRGBAFloat32()` when code also needs
`RGBA16Float` readback or a single format-aware RGBA conversion path.

## Related Documents

- [Renderer](renderer.md)
- [Compute contract](../contracts/compute.md)
- [WebGPU contract](../contracts/webgpu.md)
- [Migration guidance](../migrations/README.md#compute-runtime-sources)
