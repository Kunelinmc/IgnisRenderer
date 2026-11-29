import { ShaderSource } from "../../../../src/shaders/ShaderSource.ts";
import type { WebGLProgramCompiler } from "../../../../src/backends/webgl/WebGLProgramCompiler.ts";
import { WEBGL_SHADER_MANIFEST } from "../../../../src/shaders/webgl/sources.ts";
import {
	WEBGL_ALPHA_MAP_DEPTH_VARIANT,
	WEBGL_FULL_SCENE_VARIANT,
} from "../../../../src/shaders/webgl/sceneVariants.ts";
import {
	prepareShaderDirectiveProfileBase,
	type ShaderBackendManifest,
} from "../../../../src/shaders/ShaderManifest.ts";

import {
	webgpuDirectiveSrgbShader as srgb,
	webgpuSceneShader as scene,
	webgpuUtilityMipmapBlitShader as blit,
} from "../../../../src/shaders/webgpu/sources.ts";
import {
	webglSceneShader as glScene,
	webglSceneDepthShader as glDepth,
	webglShadowDepthShader as glShadow,
	webglDirectiveAnimationShader as animation,
} from "../../../../src/shaders/webgl/sources.ts";

const invalidProfileSource: ShaderBackendManifest<typeof WEBGL_SHADER_MANIFEST.sources> = {
	...WEBGL_SHADER_MANIFEST,
	profile: {
		...WEBGL_SHADER_MANIFEST.profile,
		includes: [{
			id: "unknown-source",
			// @ts-expect-error Profile references must exist in the owning manifest.
			source: "webgl.directive.typo",
		}],
	},
};
const invalidProfileProgram: ShaderBackendManifest<typeof WEBGL_SHADER_MANIFEST.sources> = {
	...WEBGL_SHADER_MANIFEST,
	profile: {
		...WEBGL_SHADER_MANIFEST.profile,
		includes: [{
			id: "program-source",
			// @ts-expect-error Profiles can include modules, not multi-stage programs.
			source: "webgl.scene",
		}],
	},
};
await prepareShaderDirectiveProfileBase(WEBGL_SHADER_MANIFEST,
	// @ts-expect-error The include loader must return module artifacts.
	() => ShaderSource.load(glScene));

const unknownIncludeManifest = {
	...WEBGL_SHADER_MANIFEST,
	profile: {
		...WEBGL_SHADER_MANIFEST.profile,
		includes: [{ id: "unknown-source", source: "webgl.directive.typo" }],
	},
} as const;
await prepareShaderDirectiveProfileBase(
	// @ts-expect-error Profile preparation must not widen the source map to accept a typo.
	unknownIncludeManifest,
	() => ShaderSource.load(animation),
);

await ShaderSource.load(srgb);
await ShaderSource.prepareMany([
	{ source: glScene, params: { specialization: WEBGL_FULL_SCENE_VARIANT } },
	{ source: scene },
]);
const moduleSource = await ShaderSource.load(scene);
moduleSource.source.code;
// @ts-expect-error Module artifacts do not contain program stages.
moduleSource.stages;

const programSource = await ShaderSource.load(glScene, {
	specialization: WEBGL_FULL_SCENE_VARIANT,
});
programSource.stages.vertex?.code;
// @ts-expect-error Program artifacts do not contain a single module source.
programSource.source;

await ShaderSource.load(glDepth, { specialization: WEBGL_ALPHA_MAP_DEPTH_VARIANT });
await ShaderSource.load(glShadow, { specialization: { skinProfile: "skin4", morphPosition: true } });
ShaderSource.getSync(blit).source.code;
ShaderSource.getSync(animation).source.code;

// @ts-expect-error A shader is selected with an importer, not a string key.
await ShaderSource.load("webgpu.scene");
// @ts-expect-error Fixed WebGPU modules do not accept specialization parameters.
await ShaderSource.load(scene, { specialization: WEBGL_FULL_SCENE_VARIANT });
// @ts-expect-error Scene parameters must use the scene schema, not the depth schema.
await ShaderSource.load(glScene, { specialization: WEBGL_ALPHA_MAP_DEPTH_VARIANT });
// @ts-expect-error Enum values must stay restricted to the schema literals.
await ShaderSource.load(glShadow, { specialization: { skinProfile: "skin16", morphPosition: false } });
// @ts-expect-error Nested parameters must reject unknown properties.
await ShaderSource.load(glShadow, { specialization: { skinProfile: "static", morphPosition: false, typo: true } });
// @ts-expect-error Sources without a direct synchronous asset require preparation.
ShaderSource.getSync(scene);
// @ts-expect-error An asynchronous direct asset must not become a sync source.
ShaderSource.getSync(srgb);
// @ts-expect-error Batch requests must preserve the relationship between source and params.
await ShaderSource.prepareMany([{ source: scene, params: { specialization: WEBGL_FULL_SCENE_VARIANT } }]);

declare const compiler: WebGLProgramCompiler;
const slot = { label: "fullscreen", reflect: (_gl: WebGL2RenderingContext, program: WebGLProgram) => ({ program }) };
// @ts-expect-error Every fullscreen slot must supply a fragment.
compiler.createFullscreenSlot(slot);
// @ts-expect-error A WGSL file cannot be used as a WebGL fragment.
compiler.createFullscreenSlot({ ...slot, fragment: srgb });
// @ts-expect-error A multi-stage program is not a single fragment file.
compiler.createFullscreenSlot({ ...slot, fragment: glScene });
// @ts-expect-error General program slots must supply their own vertex stage.
compiler.createSlot({ ...slot, fragment: () => "" });
