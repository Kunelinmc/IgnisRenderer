# Engine Architecture

This document explains the major engine layers, their ownership boundaries,
and the paths through which application state becomes simulation and rendering
work. Normative requirements live in the subsystem contracts.

## System Model

IgnisRenderer exposes scene, camera, material, simulation, and renderer
facades while delegating execution to one attached rendering backend.

```mermaid
flowchart TD
	A["Application facades"] --> S["Scene graph"]
	S --> I["Scene-native indexes"]
	I --> F["FrameCoordinator"]
	S <-. "optional projection" .-> E["User-owned ECS world"]
	F --> P["RenderPipelineRegistry stage ordering"]
	P --> B["Attached backend runtime"]
	B --> R["Backend resources and native API"]

	F --> A1["Animation runtime"]
	F --> P1["Physics system"]
	F --> X1["Particle simulation"]
```

`Renderer` is the public frame facade. `FrameCoordinator` translates renderer
requests into simulation stages, prepared scene data, and ordered backend
passes. Backend instances own device or context state and are attached to one
renderer for their lifetime. ECS projection is optional and is not part of the
renderer frame lifecycle.

## Responsibility Boundaries

| Layer | Primary responsibility |
| --- | --- |
| Public facades | Application configuration, scene composition, and lifecycle entrypoints |
| Scene graph | Hierarchical authoring state and application-facing node identity |
| ECS | Optional, user-owned projection for component state and queries |
| Simulation runtimes | Animation, physics, and particle state transitions |
| Frame coordinator | Synchronization, stage scheduling, prepared scene construction, and backend dispatch |
| Backend runtime | Device lifecycle, frame transactions, resources, backend passes, and presentation |
| Foundation | Errors, colors, logging, platform checks, and shared identifiers |
| Workers | Parallel task scheduling and transferable or shared payload transport |

Definition layers remain separate from logic layers. Interfaces and data
contracts describe cross-layer communication; systems and runtime owners
perform state transitions.

`Camera` owns its view and projection matrices and computes their inverses on access.
Backends consume these derived matrices and own buffer-format validation,
packing, and temporal history. Probe capture configures ordinary cameras for
the six cubemap views.

## Scene and Optional ECS Projection

`Node` and related scene objects are application-facing and remain the
authoritative rendering state. Scene-native typed indexes provide meshes,
lights, cameras, decals, and particle systems to preparation stages without an
ECS dependency. Render preparation and interaction picking share the scene's
spatial index. Each query applies the visibility rules of its caller while
scene membership remains shared.

Applications that need entity/component queries explicitly construct
`experimentalECS.ECSWorld` with a `Scene`. The world creates an initial
projection, subscribes to generic scene change batches, and incrementally
maintains world-local entity mappings. Renderer and `FrameCoordinator` do not
create, retain, discover, or synchronize that world.

Nodes record resolved transform changes in a scene-owned journal independently
of matrix evaluation. Scene synchronization publishes those changes to optional
listeners, so directly evaluating a node does not discard pending projection
work. Scene-derived ECS components expose stable read-only views while the
underlying scene nodes remain the authoring boundary.

Nodes track which branches need transform synchronization. A changed world
transform propagates down the tree, while local edits and hierarchy changes
flag the path back to the root. Mutable references handed to callers can
change between updates, so those paths retain snapshot checks. This tracking
is separate from the scene journal and frame scheduling.

## Backend Ownership

The engine supports Software, WebGPU, and WebGL backend families. They share
the renderer lifecycle and frame-pass vocabulary but retain different internal
execution structures:

- Software performs CPU rasterization and post-processing.
- WebGPU expands renderer passes into an internal whole-frame graph and records
  GPU commands through device-scoped services.
- WebGL uses a context-scoped frame runtime and serializes context work through
  backend-owned coordination.

Native handles, resource lifetime, device loss, context restoration, and
presentation stay within the backend. Optional capabilities cross the boundary
through typed extensions rather than native resource forwarding.

Renderer resources are opaque facades with portable metadata and distinct
resource kinds. Each backend keeps native allocations and binding state in its
own typed weak maps. Command encoders, upload services, binding caches, and
backend-native pass owners resolve facades through their own resource owner.
Other callers pass facades through the existing renderer operations. Public
resource objects do not transport native state. Existing allocation owners and
caches retain responsibility for disposal and shared lifetimes.

WebGPU uses one `WebGPUResourceManager` for native allocation, registration,
resolution, uploads, and device-generation retirement. `create*()` operations
allocate resources; `register*()` operations record existing native objects.
Pipeline and binding caches register their acquired references with that manager
while retaining their own cache policy and reference counts.

## Simulation and Workers

`MeshAsset` holds shared primitive geometry and morph target deltas.
`MeshInstance` holds the current morph weights for one use of that geometry.
Loaders resolve source-format initial weights when constructing instances;
cloning instances and prefabs preserves those weights independently of the
shared asset. The [geometry contract](../contracts/geometry.md) defines the
initialization and ownership rules.

Animation, physics, and particles are scheduled as explicit simulation stages.
Their runtime state remains owned by the corresponding subsystem rather than
the backend facade. Worker infrastructure supports parallel tasks such as
physics adapters and environment-map processing without introducing
backend-specific types into public contracts.

## Foundation Services

Cross-cutting utilities live under `src/foundation/`. Custom error subclasses
are centralized in `src/foundation/Error.ts`; platform detection, color
conversion, logging, deterministic identifiers, and shared type utilities have
similarly narrow owners. This keeps low-level dependencies consistent across
public facades, simulation, workers, and backends.

Runtime modules emit log-only warnings directly through `Logger` at the point
where the condition is handled. Renderer and backend composition do not relay
logging callbacks. Structured diagnostics remain subsystem outputs when they
also support validation, inspection, or execution decisions.

## Related Documents

- [Rendering architecture](rendering.md)
- [Render Graph architecture](render-graph.md)
- [WebGPU architecture](webgpu.md)
- [Renderer contract](../contracts/renderer.md)
- [Software backend contract](../contracts/software.md)
- [Physics contract](../contracts/physics.md)
