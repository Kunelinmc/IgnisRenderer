import readMipmapBlitSource from "#sync-shader/webgpu/mipmapBlit";

import { shaderComposition, shaderFile, syncShaderFile } from "../ShaderSource";
import {
	createShaderDirectiveModules,
	indexShaderDirectiveFiles,
	mapShaderManifestEntries,
	type ShaderBackendManifest,
	type ShaderSourceNode,
} from "../ShaderManifest";

const WEBGPU_SCENE_SHADER_FILES = {
	lightData: "./webgpu/common/lightData.wgsl",
	constants: "./webgpu/common/constants.wgsl",
	definitions: "./webgpu/common/definitions.wgsl",
	utils: "./webgpu/common/utils.wgsl",
	vertexStage: "./webgpu/scene/vertexStage.wgsl",
	fragmentPrelude: "./webgpu/scene/fragmentPrelude.wgsl",
	fragmentPhong: "./webgpu/scene/fragmentPhong.wgsl",
	fragmentPbr: "./webgpu/scene/fragmentPbr.wgsl",
	fragmentSingleTarget: "./webgpu/scene/fragmentSingleTarget.wgsl",
} as const satisfies Record<string, string>;

const concat = (
	ids: readonly string[],
	fallbackSourcePath: string,
): ShaderSourceNode => ({
	concat: ids.map((asset) => ({ asset })),
	fallbackSourcePath,
});

function createWebGPUCompositions() {
	const sceneAssets = mapShaderManifestEntries(
		WEBGPU_SCENE_SHADER_FILES, "scene.", (path) => ({ path }),
	);

	const assets = {
		...sceneAssets,
		"scene.shadowVisibility": { path: "./webgpu/common/shadowVisibility.wgsl" },
		"fixed.environment": { path: "./webgpu/environment/background.wgsl" },
		"fixed.clusteredLightingCull": { path: "./webgpu/lighting/clusteredLightingCull.wgsl" },
		"postprocess.ssr": { path: "./webgpu/postprocess/ssr.wgsl" },
		"postprocess.volumetric": { path: "./webgpu/postprocess/volumetric.wgsl" },
	} as const;

	const sources = {
		"webgpu.postprocess.ssr": {
			kind: "module",
			sourceKind: "postprocess",
			source: concat(["scene.lightData", "postprocess.ssr"], "<webgpu-postprocess-part>"),
		},
		"webgpu.postprocess.volumetric": {
			kind: "module",
			sourceKind: "postprocess",
			source: concat(["scene.lightData", "postprocess.volumetric"], "<webgpu-postprocess-part>"),
		},
		"webgpu.scene": {
			kind: "module",
			sourceKind: "builtin-scene",
			source: concat(
				[...Object.keys(sceneAssets), "scene.shadowVisibility"],
				"<webgpu-scene-part>",
			),
		},
		"webgpu.environment": {
			kind: "module",
			sourceKind: "builtin-environment",
			source: concat(["scene.lightData", "fixed.environment"], "<webgpu-shared-light-data-part>"),
		},
		"webgpu.clusteredLightingCull": {
			kind: "module",
			sourceKind: "clustered",
			source: concat(
				["scene.lightData", "fixed.clusteredLightingCull"],
				"<webgpu-shared-light-data-part>",
			),
		},
	} as const;

	return { backend: "webgpu", language: "wgsl", assets, sources } as const;
}

const WEBGPU_COMPOSITION_MANIFEST = /* @__PURE__ */ createWebGPUCompositions();

export const webgpuDirectiveAnimationShader = /* @__PURE__ */ shaderFile(
	"webgpu.directive.animation", "./webgpu/common/animation.wgsl",
	() => import("./common/animation.wgsl?raw"),
);

export const webgpuDirectiveConstantsShader = /* @__PURE__ */ shaderFile(
	"webgpu.directive.constants", "./webgpu/directives/constants.wgsl",
	() => import("./directives/constants.wgsl?raw"),
);

export const webgpuDirectiveFrameCameraShader = /* @__PURE__ */ shaderFile(
	"webgpu.directive.frameCamera", "./webgpu/common/frameCamera.wgsl",
	() => import("./common/frameCamera.wgsl?raw"),
);

export const webgpuDirectiveFrameUniformsShader = /* @__PURE__ */ shaderFile(
	"webgpu.directive.frameUniforms", "./webgpu/common/frameUniforms.wgsl",
	() => import("./common/frameUniforms.wgsl?raw"),
);

export const webgpuDirectiveLumaCommonShader = /* @__PURE__ */ shaderFile(
	"webgpu.directive.lumaCommon", "./webgpu/directives/lumaCommon.wgsl",
	() => import("./directives/lumaCommon.wgsl?raw"),
);

export const webgpuDirectiveLumaWeightsShader = /* @__PURE__ */ shaderFile(
	"webgpu.directive.lumaWeights", "./webgpu/directives/lumaWeights.wgsl",
	() => import("./directives/lumaWeights.wgsl?raw"),
);

export const webgpuDirectiveSrgbShader = /* @__PURE__ */ shaderFile(
	"webgpu.directive.srgb", "./webgpu/directives/srgb.wgsl",
	() => import("./directives/srgb.wgsl?raw"),
);

const directiveEntries = [
	{ id: "ignis/webgpu/animation.wgsl", file: webgpuDirectiveAnimationShader },
	{ id: "ignis/webgpu/frame-camera.wgsl", file: webgpuDirectiveFrameCameraShader },
	{ id: "ignis/webgpu/frame-uniforms.wgsl", file: webgpuDirectiveFrameUniformsShader },
	{ id: "ignis/webgpu/constants-base.wgsl", file: webgpuDirectiveConstantsShader },
	{ id: "ignis/color/srgb.wgsl", file: webgpuDirectiveSrgbShader },
	{ id: "ignis/postprocess/luma-weights.wgsl", file: webgpuDirectiveLumaWeightsShader },
	{ id: "ignis/postprocess/luma-common.wgsl", file: webgpuDirectiveLumaCommonShader },
] as const;

export const profileSources = /* @__PURE__ */ indexShaderDirectiveFiles(directiveEntries);

function createWebGPUShaderManifest() {
	const directives = createShaderDirectiveModules(directiveEntries);
	const sources = { ...WEBGPU_COMPOSITION_MANIFEST.sources, ...directives.sources };
	return {
		...WEBGPU_COMPOSITION_MANIFEST,
		assets: { ...WEBGPU_COMPOSITION_MANIFEST.assets, ...directives.assets },
		sources,
		profile: {
			baseId: "ignis/webgpu-profile-base",
			revision: 1,
			includes: directives.includes,
			overlay: {
				id: "ignis/webgpu-instance-overlay",
				includeId: "ignis/webgpu/constants.wgsl",
				sourcePath: "runtime://ignis/includes/wgsl/webgpu/constants.wgsl",
				baseInclude: "ignis/webgpu/constants-base",
				parameters: {
					type: "record",
					fields: Object.fromEntries(
						[
							"maxDirectionalLights", "maxPointLights", "maxSpotLights",
							"maxAreaLights", "maxLocalLightProbes", "maxReflectionProbes",
							"shCoefficientCount", "textureSlotCount",
						].map((name) => [name, { type: "integer", required: true, min: 0 }]),
					),
				},
				defines: {
					__WEBGPU_MAX_DIRECTIONAL_LIGHTS__: { parameter: "maxDirectionalLights" },
					__WEBGPU_MAX_POINT_LIGHTS__: { parameter: "maxPointLights" },
					__WEBGPU_MAX_SPOT_LIGHTS__: { parameter: "maxSpotLights" },
					__WEBGPU_MAX_AREA_LIGHTS__: { parameter: "maxAreaLights" },
					__WEBGPU_MAX_LOCAL_LIGHT_PROBES__: { parameter: "maxLocalLightProbes" },
					__WEBGPU_MAX_LOCAL_LIGHT_PROBES__u: { parameter: "maxLocalLightProbes" },
					__WEBGPU_MAX_REFLECTION_PROBES__: { parameter: "maxReflectionProbes" },
					__WEBGPU_SH_COEFFICIENT_COUNT__: { parameter: "shCoefficientCount" },
					__WEBGPU_LOCAL_LIGHT_PROBE_COEFFICIENT_COUNT__: {
						multiply: [{ parameter: "maxLocalLightProbes" }, { parameter: "shCoefficientCount" }],
					},
					__WEBGPU_TEXTURE_SLOT_COUNT__: { parameter: "textureSlotCount" },
					__WEBGPU_FRAME_DIRECTIONAL_LIGHT_VEC4_COUNT__: {
						multiply: [{ parameter: "maxDirectionalLights" }, { literal: 2 }],
					},
					__WEBGPU_FRAME_POINT_LIGHT_VEC4_COUNT__: {
						multiply: [{ parameter: "maxPointLights" }, { literal: 2 }],
					},
					__WEBGPU_FRAME_SPOT_LIGHT_VEC4_COUNT__: {
						multiply: [{ parameter: "maxSpotLights" }, { literal: 3 }],
					},
				},
			},
		},
	} as const satisfies ShaderBackendManifest<typeof sources>;
}

export const WEBGPU_SHADER_MANIFEST = /* @__PURE__ */ createWebGPUShaderManifest();

const loadSceneLightData = () => import("./common/lightData.wgsl?raw");

export const webgpuClusteredLightingCullShader = /* @__PURE__ */ shaderComposition(
	WEBGPU_COMPOSITION_MANIFEST, "webgpu.clusteredLightingCull", {
		"scene.lightData": loadSceneLightData,
		"fixed.clusteredLightingCull": () => import("./lighting/clusteredLightingCull.wgsl?raw"),
	},
);

export const webgpuEnvironmentShader = /* @__PURE__ */ shaderComposition(
	WEBGPU_COMPOSITION_MANIFEST, "webgpu.environment", {
		"scene.lightData": loadSceneLightData,
		"fixed.environment": () => import("./environment/background.wgsl?raw"),
	},
);

export const webgpuPostprocessSsrShader = /* @__PURE__ */ shaderComposition(
	WEBGPU_COMPOSITION_MANIFEST, "webgpu.postprocess.ssr", {
		"scene.lightData": loadSceneLightData,
		"postprocess.ssr": () => import("./postprocess/ssr.wgsl?raw"),
	},
);

export const webgpuPostprocessVolumetricShader = /* @__PURE__ */ shaderComposition(
	WEBGPU_COMPOSITION_MANIFEST, "webgpu.postprocess.volumetric", {
		"scene.lightData": loadSceneLightData,
		"postprocess.volumetric": () => import("./postprocess/volumetric.wgsl?raw"),
	},
);

export const webgpuSceneShader = /* @__PURE__ */ shaderComposition(
	WEBGPU_COMPOSITION_MANIFEST, "webgpu.scene", {
		"scene.lightData": loadSceneLightData,
		"scene.constants": () => import("./common/constants.wgsl?raw"),
		"scene.definitions": () => import("./common/definitions.wgsl?raw"),
		"scene.utils": () => import("./common/utils.wgsl?raw"),
		"scene.vertexStage": () => import("./scene/vertexStage.wgsl?raw"),
		"scene.fragmentPrelude": () => import("./scene/fragmentPrelude.wgsl?raw"),
		"scene.fragmentPhong": () => import("./scene/fragmentPhong.wgsl?raw"),
		"scene.fragmentPbr": () => import("./scene/fragmentPbr.wgsl?raw"),
		"scene.fragmentSingleTarget": () => import("./scene/fragmentSingleTarget.wgsl?raw"),
		"scene.shadowVisibility": () => import("./common/shadowVisibility.wgsl?raw"),
	},
);

export const webgpuUtilityMipmapBlitShader = /* @__PURE__ */ syncShaderFile(
	"webgpu.utility.mipmapBlit", "./webgpu/utility/mipmapBlit.wgsl", readMipmapBlitSource,
);

export const backendPreload = [
	{ source: webgpuUtilityMipmapBlitShader },
] as const;
