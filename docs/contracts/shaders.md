# Shader Contract

This document defines shader source ownership, composition, diagnostics, and custom material uniform behavior.

## Contract

### Shader source

- `ShaderSource.load(definition, params?)` must resolve a named file or
  composition. `ShaderSource.loadFile(path)` must load a standalone file
  by its canonical path. Paths start with `./webgpu/` or `./webgl/`,
  relative to `src/shaders/`, and use the matching `.wgsl` or `.glsl` extension.
  The path identifies both the module and its source-map locations.
- Browser builds must transform literal file loads into lazy raw imports at
  their call sites, so unused passes contribute no shader assets. Node and Bun
  must read the same path directly. New single-file shaders require no registry.
  Reusable `shaderFile()` definitions may provide named identities for preload,
  directive profiles, or synchronous access to prepared artifacts.
- Composed shaders must supply their authored manifest, source key, and
  explicit imports for their shader assets through `shaderComposition()`.
  Browser builds must recognize `?raw` imports as text. The package type entry
  must supply declarations for these imports. Node must be able to import the
  engine and read shader files from disk using a TypeScript loader alone.
  Node/Bun source loading must resolve assets from the original paths.
- Loading a composition directly must validate its source graph before reading
  assets. Cycles, missing references, and programs with no stages must fail.
- An in-flight or cached identity must belong to a single compatible definition.
  Repeated requests for the same file may share work. A load or synchronous
  read using a conflicting file or composition must report the conflict.
  `ShaderSource.has()` must return `false` for that definition.
- A module artifact must expose one `CompositeShaderSource` as `source`. A
  program artifact must expose its composite sources through `stages`.
- Every artifact must expose `kind`, `key`, stable `identity`, `language`, and
  `sourceKind` metadata.
- `ShaderSource.prepare(source, params)` and `ShaderSource.prepareMany(requests)`
  must populate the prepared cache without cloning artifacts for the caller.
  Both must resolve to `undefined`. Batch requests may run concurrently.
- `ShaderSource.get(source, params)` must synchronously return a prepared source and
  must throw when the source is not prepared.
- All shader file reads must be asynchronous. WebGL must load its animation
  include during directive profile preparation. WebGPU must load
  `./webgpu/utility/mipmapBlit.wgsl` on demand for mipmap generation.
- `ShaderSource.has(source, params)` must report whether `ShaderSource.get()` can
  return the requested source without asynchronous work.
- Backend source consumers may retain a canonical artifact identity and use
  `ShaderSource.hasIdentity(source, identity)` to check its definition and
  prepared state without resolving the same parameters again. This lookup
  must observe scoped cache clearing and source-loader reconfiguration immediately.
- `ShaderSource.clearCache(scope)` must clear raw, composite, assembled, and
  prepared source caches for `scope`. `scope` may be `all`, `webgpu`, or `webgl`.
- `ShaderSource.configure({})` must restore the default loaders and clear both
  backend caches.
- `ShaderSource.getCacheStats()` must report cache hit, miss, and size counters
  for raw files, file composites, assembled results, and prepared results.
- `webgl.scene` may receive an internal `params.specialization` descriptor.
  Renderer and material public APIs must not
  expose this descriptor; WebGL frame execution derives it from current
  frame, light, target, and built-in material state.
- `webgpu.scene` must use one built-in source artifact. Frame shadow state
  must remain runtime uniform data and must not specialize this source or
  participate in artifact identity.
  Manifest composition must preserve original asset paths and line numbers,
  including those of the shared shadow visibility asset.
- The WebGPU scene composition must include the complete Phong and PBR shading
  functions from `fragmentPhong.wgsl` and `fragmentPbr.wgsl`. These functions
  must receive the shared fragment shading data explicitly from the scene shading function.
  Each material source must own its direct-light evaluators and material-specific
  surface input types.
- Light and device limits must be owned by the backend directive profile and
  must not participate in shader source artifact identity.
- Optional WebGL scene shader blocks must be selected solely by the normalized
  scene variant. Device texture-unit limits must be validated by the resulting
  exact sampler layout rather than by shader-source capability flags.
- WebGL scene fragment source must be assembled from the internal GLSL assets
  declared by the WebGL shader manifest.
  `webgl.scene` fragment source-map segments may contain one segment
  per internal part plus generated define or fallback segments.
- WebGL scene sources must leave light-count placeholders in source text using
  `__WEBGL_MAX_DIRECTIONAL_LIGHTS__`, `__WEBGL_MAX_POINT_LIGHTS__`, and
  `__WEBGL_MAX_SPOT_LIGHTS__`. Clustered fragment loops must use
  `__WEBGL_MAX_CLUSTER_LIGHTS_PER_FRAGMENT__`. `ShaderRuntime` directive
  profiles own replacement with concrete backend constants.
- The WebGL directive profile must provide
  `#import <ignis/webgl/animation>`. The include is the shader-facing animation
  ABI for `ShaderMaterial` and built-in vertex shaders. It must declare the
  reserved `uAnimationPayload`, `uMorphPositionDeltas`, and
  `uMorphNormalDeltas` samplers; the `uAnimationCounts`, `uAnimationOffsets`,
  and `uAnimationTextureWidths` metadata uniforms;
  `IgnisAnimationVertex`, `ignisApplyAnimationVertex(...)`, and
  `ignisApplyAnimationPosition(...)`.
- WebGL animation helpers must expose current and previous deformation, apply
  morph before skinning, and use the fixed scene joint and weight attribute
  locations. Importing the ABI does not automatically rewrite a custom vertex
  entry point; `ShaderMaterial` authors must call the appropriate helper.
- The WebGL directive profile must provide
  `#import <ignis/webgl/constants>`. Its general numerical constants must match
  the equivalent WebGPU include.
- The WebGPU directive profile must provide
  `#import <ignis/webgpu/constants>`. The include owns general numerical
  constants, including circular, Gaussian-normalization, golden-ratio, and
  Stefan–Boltzmann constants. Effect-specific parameters, such as a blur
  kernel's sigma, must remain owned by their effect.
- Composite results returned from `ShaderSource` must be cloned so callers cannot
  mutate cached source maps.
- Backend manifests must declare composition inputs, specialization rules and
  directive-profile inputs. Standalone files must be loaded from their file
  definitions or imports. WebGL initialization and its fixtures must use the
  same `backendPreload` definitions for fixed shaders. An effect that uses
  only standalone files, such as `BloomPass`, must allow bundlers to omit
  unrelated shader assets and scene manifest initialization code.
- Built-in backend code must not perform ad hoc shader-text replacement.
- Custom WebGPU scene shaders must use `single` or `mrt` target modes as defined
  by the [WebGPU contract](webgpu.md#forward-scene-rendering).
- Manifest source expressions are closed to the built-in `asset`, `source`,
  `concat`, `when`, `defines`, and `template` nodes. Manifests must not contain callbacks
  or register custom operations.
- `ShaderBackendCompileStage` must apply backend-provided generated source
  blocks after directive preprocessing and before backend runtime validation.
  Generated blocks must use the shared language-specific source-injection
  anchors and must preserve generated source-map segments.
- One source-injection operation should reuse its source lines and expanded
  line origins across insertion ranges. It must preserve block ordering,
  newline normalization, and original and generated diagnostic locations.
- Generated source block contents must participate in backend runtime cache
  identity. They must not participate in directive-stage cache identity.

### Directive profiles

- Manifest profile includes must reference module sources declared by the same
  manifest. The manifest entries and their loaders must derive from the same
  directive file definitions. Profile preparation callbacks must receive the
  declared include keys and return module artifacts. Backend preload entries
  must explicitly reference their source assets.
- Each GPU backend instance must own one composed `ShaderDirectiveProfile`.
  Shader runtime code must not construct a cross-backend default profile or
  import backend constants and built-in shader assets.
- A directive profile must be composed from a prepared static base and an
  instance overlay resolved after backend capability probing. Profile
  composition must reject duplicate include-module `(language, id)` pairs.
- `ShaderDirectiveProfile.fingerprint` must be derived from the backend, static
  base id and revision, include-module contents, and instance overlay contents.
  Shader and program cache identities must include this fingerprint.
- Built-in directive include modules must be stored as shader assets. Instance
  overlays may generate only short constant or define modules from resolved
  backend limits and ABI values.
- `ShaderInjectionScript` argument schemas must be validated after macro
  expansion and before `run()` executes. Invalid invocations must not execute.
  Strict mode must report an error, warn mode must report a warning, and silent
  mode must skip the invocation without publishing a diagnostic.
- Backend directive hooks may add namespaced include modules and injection
  scripts. A hook patch must not replace a profile module; a module collision
  must disable the entire patch for that invocation context.
- Directive stages must emit log-only warnings directly through `Logger.warn`
  without injected warning callbacks. Strict and silent modes must retain
  their existing error and diagnostic suppression behavior.

### ShaderMaterial custom chunks

- `ShaderMaterialParams.transparentOutputCompatible` must default to `false`.
  Transparent presentation must reject a visible custom material that has not
  explicitly opted in before backend command recording.
- An opted-in opaque or mask custom fragment must output alpha `1.0`. An
  opted-in blend custom fragment must output straight RGBA; the backend blend
  state owns conversion into premultiplied scene color.
- Every `ShaderChunk` passed through `ShaderMaterialParams.chunks`,
  `ShaderMaterial.setChunks()`, `ShaderMaterial.upsertChunk()`, or
  `ShaderMaterial.removeChunk()` must explicitly declare `backend` as
  `"webgpu"` or `"webgl"`. Missing or unsupported backend values must throw.
- WebGPU chunks must use WGSL. WebGL chunks must use GLSL.
- WebGPU custom chunks that consume scene camera data must import
  `#import <ignis/webgpu/frame-camera>` and bind `FrameCameraUniforms` at
  `@group(0) @binding(0)`. Camera position must be read through
  `cameraPosition(frame.inverseView)` rather than a separate uniform field.
- Chunk construction and updates must reject a language that does not match
  the declared backend before changing material state.
- WebGPU and WebGL program resolution must use only chunks declared for that
  backend. Shader materials must not convert GLSL to WGSL or borrow source
  from the other backend.

### ShaderMaterial custom textures

- WebGL sampler names must be generated as `uShaderTex_<token>` from each
  texture binding's `name`. `<token>` must replace characters outside
  `[A-Za-z0-9_]` with `_` and must be prefixed with `x_` if it does not start
  with a letter or underscore. Texture bindings must not override this name.
- Distinct texture names that resolve to the same token must be rejected during
  shader source generation.
- Fragment source augmentation must generate `ignisSampleTexture_<token>` and
  `ignisSampleTextureLevel_<token>` for every resolved texture binding.
- Both sampling functions must accept `uv0`, `uv1`, `uv2`, and `uv3` in that
  order. The explicit-level function must additionally accept `level: f32` in
  WGSL or `float lod` in GLSL.
- Source generation must select the UV parameter directly from the binding's
  normalized `uvSet` in the range `0` through `3`. Changing `uvSet` must update
  shader/program cache identity.
- Generated `IGNIS_TEXTURE_SLOT_<TOKEN>` and `IGNIS_TEXTURE_UVSET_<TOKEN>`
  constants must retain the resolved binding metadata.
- Sampling functions must follow the native texture sampling encoding contract
  in [Materials Contract](materials.md).
- GLSL chunks may call generated sampling helpers and declare matching forward
  prototypes. They must not define these helpers. Source generation must reject
  helper definitions without treating calls or forward prototypes as definitions.

### ShaderMaterial custom uniforms

- `ShaderMaterialParams.uniformBindings` may declare custom numeric uniforms.
- `ShaderMaterial.setUniformBindings(bindings)` must replace the complete
  custom uniform schema.
- `ShaderMaterial.setUniformBinding(binding)` must add or replace one custom
  uniform binding.
- `ShaderMaterial.setUniform(name, value)` must update only the value of an
  existing binding and must not increment `shaderRevision`.
- `ShaderMaterial.getUniformBindings()` must return resolved copies in
  declaration order.
- `ShaderMaterial.removeUniformBinding(name)` and
  `ShaderMaterial.clearUniformBindings()` must remove schema entries and must
  increment `shaderRevision` when a schema entry is removed.
- `ShaderMaterialUniformBinding.type` must be one of `f32`, `i32`, `u32`,
  `vec2f`, `vec3f`, `vec4f`, `vec2i`, `vec3i`, `vec4i`, `vec2u`, `vec3u`,
  `vec4u`, or `mat4x4f`.
- `mat4x4f` values must be `Matrix4` or row-major `number[4][4]`; flat
  16-element arrays are invalid.
- `ShaderMaterialUniformBinding.stage` may be `vertex`, `fragment`, or `both`
  and must default to `both`.
- WebGPU uniform block layout must remain material-wide. Stage-restricted
  fields may be represented as internal padding fields in inactive stages to
  preserve buffer offsets.
- WebGPU shaders must access values through `ignisShaderUniforms.<wgslField>`.
- WebGL shaders must access values through the resolved `webglUniform` name.
- WebGPU must bind the custom uniform buffer at `@group(1) @binding(39)`.
- WebGPU custom scene programs must follow shader material ABI revision `2`.
  Engine object data is `ObjectUniforms` at `group(1)` binding `0`, common
  material data is `MaterialCommonUniforms` at binding `41`, and the material's
  resolved shading family selects binding `42`, `43`, `44`, or no lighting
  buffer for PBR, Phong, Flat, or Unlit respectively. The former
  combined `model: ModelUniforms` declaration is not supported.
- Backend material source augmentation exclusively owns declarations generated
  from `uniformBindings` and `textureBindings`. Custom shader chunks must not
  redeclare their reserved bindings, uniforms, samplers, or helper definitions.
- WebGPU binding `36` remains reserved for morph weights. Binding `39` is owned
  by generated `ShaderMaterial` uniform declarations.
- Schema changes must affect shader/program caches. Value-only changes must
  update backend uniform data without rebuilding shader modules or pipelines.
- Built-in engine shader composition must not depend on injection scripts.
  Generic `#inject` support remains available to backend directive hooks; the
  removed built-in script ids are listed in the migration guide.

## Usage

### Shader source

```ts
import { ShaderSource } from "./shaders/ShaderSource";

const toneMapping = await ShaderSource.loadFile("./webgpu/postprocess/toneMapping.wgsl");

console.log(toneMapping.source.code);
```

### ShaderMaterial custom uniforms

```ts
import { ShaderMaterial } from "../src/materials/ShaderMaterial";

const material = new ShaderMaterial({
	uniformBindings: [
		{ name: "time", type: "f32", value: 0 },
		{
			name: "tint",
			type: "vec4f",
			value: [1, 0.8, 0.6, 1],
			wgslField: "tint",
			webglUniform: "uTint",
		},
	],
});

material.setUniform("time", 1.25);
```

```wgsl
@fragment
fn fsMain() -> @location(0) vec4<f32> {
	return ignisShaderUniforms.tint * ignisShaderUniforms.time;
}
```

```glsl
#version 300 es
precision highp float;
out vec4 outColor;

void main() {
	outColor = uTint * uTime;
}
```

```bash
bun tests/static/shaders/test_shader_material.mjs
bun tests/static/shaders/test_shader_runtime.mjs
bun tests/static/webgpu/test_webgpu_bridge_shader_contracts.mjs
bun tests/static/webgl/test_webgl_scene_program_repository.mjs
bun tests/static/webgl/test_webgl_backend_scene_shadow_contracts.mjs
```

## Diagnostics

### Shader source

- `ShaderSource.get(definition, params?)` must throw when the requested
  definition and variant have not been prepared.
- WebGL scene keys must normalize missing `params.specialization` to the full
  compatibility variant.
- Browser loading must reject when the consumer's shader import fails or a
  composition references an asset without a supplied import.
- The browser build transform must reject a `loadFile()` call with a runtime
  path expression. `loadFile()` must reject invalid asset paths before
  passing them to a configured loader.
- Node loading must throw if `fs/promises` cannot read the resolved shader file.
- `getCacheStats()` should be used for source cache diagnostics only; runtime
  and GPU compilation cache diagnostics are reported by their owning systems.

### ShaderMaterial custom uniforms

- `setUniform(name, value)` must throw when `name` has not been declared.
- Uniform declarations must throw when `webglUniform` or `wgslField` is not a
  shader identifier.
- Uniform declarations must throw when two bindings use the same `name`, or
  resolve to the same `webglUniform` or `wgslField`.
- Uniform value updates must throw when scalar, vector, matrix, signed integer,
  or unsigned integer constraints are violated.
- Shader compile diagnostics for custom chunks must follow the existing
  `ShaderMaterial` strict, warn, and silent runtime behavior.

## Verification

```bash
bun tests/static/shaders/test_shader_source.mjs
bun tests/static/shaders/test_shader_tree_shaking.mjs
bun tests/static/shaders/test_shader_material.mjs
bun tests/static/webgpu/test_webgpu_mipmap_generator.mjs
bun run typecheck
bun run typecheck:browser
```

## Related Documents

- [Rendering architecture](../architecture/rendering.md)
- [Materials contract](materials.md)
- [Migration guidance](../migrations/README.md)
