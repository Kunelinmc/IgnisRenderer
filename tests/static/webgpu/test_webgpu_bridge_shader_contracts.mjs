import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

import {
	webgpuClusteredLightingCullShader,
	webgpuEnvironmentShader,
	webgpuPostprocessSsrShader,
	webgpuPostprocessVolumetricShader,
	webgpuSceneShader,
} from "../../../src/shaders/webgpu/sources.ts";
import particleRender from "../../../src/shaders/webgpu/particles/render.wgsl?raw";
import ssao from "../../../src/shaders/webgpu/postprocess/ssao.wgsl?raw";
import ssgi from "../../../src/shaders/webgpu/postprocess/ssgi.wgsl?raw";
import ssrf from "../../../src/shaders/webgpu/postprocess/ssrf.wgsl?raw";
import depthPrepass from "../../../src/shaders/webgpu/scene/depthPrepass.wgsl?raw";
import fragmentPbr from "../../../src/shaders/webgpu/scene/fragmentPbr.wgsl?raw";
import planarComposite from "../../../src/shaders/webgpu/utility/planarReflectionComposite.wgsl?raw";
import {
	ShaderSource
} from "../../../src/shaders/ShaderSource.ts";
import {
	ShaderBackendCompileStage,
	ShaderRuntime
} from "../../../src/shaders/runtime/index.ts";
import { mapShaderGeneratedLocation } from "../../../src/shaders/runtime/sourceMap.ts";
import { WEBGPU_TEST_PROFILE } from "../shaders/shaderDirectiveTestProfiles.mjs";
import {
	INTERIOR_MAPPING_VERTEX_WGSL,
	INTERIOR_MAPPING_FRAGMENT_WGSL,
} from "../../../demos/interior-mapping/shaders.ts";
import { createShaderMaterialSourceBlocks } from "../../../src/shaders/ShaderMaterialSource.ts";
import {
	createWebGPUMaterialUniformData,
	packMatrix4ForWGSL,
	remapClipSpaceDepth
} from "../../../src/backends/webgpu/index.ts";
import {
	createWebGPUPipelineLayouts
} from "../../../src/backends/webgpu/WebGPUPipelineLayouts.ts";
import {
	WEBGPU_FRAME_CAMERA_UNIFORM_LAYOUT,
	WEBGPU_FRAME_LIGHT_UNIFORM_LAYOUT,
	WEBGPU_FRAME_SHADOW_UNIFORM_LAYOUT,
	WEBGPU_FRAME_ENVIRONMENT_UNIFORM_LAYOUT,
	WEBGPU_FLAT_MATERIAL_UNIFORM_LAYOUT,
	WEBGPU_MATERIAL_COMMON_UNIFORM_LAYOUT,
	WEBGPU_OBJECT_UNIFORM_LAYOUT,
	WEBGPU_PBR_MATERIAL_UNIFORM_LAYOUT,
	WEBGPU_PHONG_MATERIAL_UNIFORM_LAYOUT,
} from "../../../src/backends/webgpu/bufferLayouts.ts";
import {
	createWebGPURequiredLimits
} from "../../../src/backends/webgpu/WebGPUDeviceCapabilities.ts";
import {
	resolveFeatureState
} from "../../../src/pipeline/FeatureResolver.ts";
import {
	Matrix4
} from "../../../src/maths/Matrix4.ts";
import {
	PBRMaterial
} from "../../../src/materials/PBRMaterial.ts";
import {
	Material,
	ShadingModel
} from "../../../src/materials/Material.ts";
import {
	PhongMaterial
} from "../../../src/materials/PhongMaterial.ts";
import {
	ShaderMaterial
} from "../../../src/materials/ShaderMaterial.ts";
import {
	Texture
} from "../../../src/core/Texture.ts";
import {
	Logger
} from "../../../src/foundation/Logger.ts";
import {
	UnlitMaterial
} from "../../../src/materials/UnlitMaterial.ts";
import {
	MAX_DIRECTIONAL_LIGHTS,
	MAX_AREA_LIGHTS,
	MAX_LOCAL_LIGHT_PROBES,
	MAX_POINT_LIGHTS,
	MAX_REFLECTION_PROBES,
	MAX_SPOT_LIGHTS
} from "../../../src/backends/constants.ts";
import {
	WEBGPU_MRT_COLOR_TARGET_COUNT,
	WEBGPU_MRT_COLOR_BYTES_PER_SAMPLE,
	WEBGPU_MODEL_BINDING_FLAT_MATERIAL,
	WEBGPU_MODEL_BINDING_MATERIAL_COMMON,
	WEBGPU_MODEL_BINDING_PBR_MATERIAL,
	WEBGPU_MODEL_BINDING_PHONG_MATERIAL,
	WEBGPU_OBJECT_UNIFORM_BYTE_SIZE,
	WEBGPU_SH_COEFFICIENT_COUNT,
	WEBGPU_PLANAR_REFLECTION_REQUIRED_FRAGMENT_SAMPLED_TEXTURE_COUNT,
	WEBGPU_SCENE_REQUIRED_FRAGMENT_SAMPLER_COUNT,
	WEBGPU_SCENE_REQUIRED_FRAGMENT_SAMPLED_TEXTURE_COUNT,
	WEBGPU_REQUIRED_FRAGMENT_SAMPLED_TEXTURE_COUNT,
	WEBGPU_TEXTURE_SLOT,
	WEBGPU_TEXTURE_SLOT_COUNT
} from "../../../src/backends/webgpu/constants.ts";

const previousGPUShaderStage = globalThis.GPUShaderStage;
globalThis.GPUShaderStage = {
	...(previousGPUShaderStage ?? {}),
	VERTEX: previousGPUShaderStage?.VERTEX ?? 1,
	FRAGMENT: previousGPUShaderStage?.FRAGMENT ?? 2,
	COMPUTE: previousGPUShaderStage?.COMPUTE ?? 4,
};

function readWGSLStructFieldNames(source, structName) {
	const match = source.match(new RegExp(`struct\\s+${structName}\\s*\\{([\\s\\S]*?)\\}`));
	assert.ok(match, `missing WGSL struct ${structName}`);
	return [...match[1].matchAll(/^\s*([A-Za-z_]\w*)\s*:/gm)].map((entry) => entry[1]);
}

function readLayoutFieldNames(layout) {
	assert.equal(layout.rootSchema.kind, "struct");
	return layout.rootSchema.fields.map((field) => field.name);
}

function compileWebGPUShader(code) {
	return new ShaderBackendCompileStage({
		runtime: new ShaderRuntime({ mode: "strict" }),
		profile: WEBGPU_TEST_PROFILE,
		mode: "strict",
	}).compile({
		code,
		language: "wgsl",
		stage: "unknown",
		sourceKind: "builtin-scene",
	}).code;
}

async function testSharedFrameUniformABI() {
	const frameLayouts = [
		["FrameCameraUniforms", WEBGPU_FRAME_CAMERA_UNIFORM_LAYOUT],
		["FrameLightUniforms", WEBGPU_FRAME_LIGHT_UNIFORM_LAYOUT],
		["FrameShadowUniforms", WEBGPU_FRAME_SHADOW_UNIFORM_LAYOUT],
		["FrameEnvironmentUniforms", WEBGPU_FRAME_ENVIRONMENT_UNIFORM_LAYOUT],
	];
	const cameraMembers = [
		["viewProjection", "mat4x4<f32>", 0],
		["prevViewProjection", "mat4x4<f32>", 64],
		["inverseView", "mat4x4<f32>", 128],
		["inverseProjection", "mat4x4<f32>", 192],
		["jitterNdc", "vec2<f32>", 256],
		["prevJitterNdc", "vec2<f32>", 264],
	];
	for (const [name, , offset] of cameraMembers) {
		assert.equal(WEBGPU_FRAME_CAMERA_UNIFORM_LAYOUT.byteOffsetOf(name), offset);
	}
	assert.equal(WEBGPU_FRAME_CAMERA_UNIFORM_LAYOUT.byteSize, 272);
	const compositions = await Promise.all([
		webgpuSceneShader, webgpuEnvironmentShader, webgpuClusteredLightingCullShader,
		webgpuPostprocessSsrShader, webgpuPostprocessVolumetricShader,
	].map(async (definition) => {
		const { key, source } = await ShaderSource.load(definition);
		return [key, source.code];
	}));
	for (const [key, source] of [
		...compositions,
		["webgpu.scene.depth", depthPrepass],
		["webgpu.particle", particleRender],
		["webgpu.utility.planarReflectionComposite", planarComposite],
		["webgpu.postprocess.ssgi", ssgi],
		["webgpu.postprocess.screenSpaceRefractions", ssrf],
	]) {
		const code = compileWebGPUShader(source);
		if (key === "webgpu.scene" || key === "webgpu.scene.depth") {
			assert.ok(/@invariant\s+@builtin\(position\)\s+position:/.test(code),
				`${key}: raster position must preserve depth equality across vertex programs`);
		}
		const camera = code.match(/struct FrameCameraUniforms\s*\{([^}]+)\}/)?.[1];
		assert.ok(camera, `${key} must resolve the camera uniform import`);
		for (const [name, type] of cameraMembers) {
			assert.ok(camera.includes(`${name}: ${type}`), `${key}: ${name} GPU type`);
		}
		for (const [name, layout] of frameLayouts) {
			if (!code.includes(`struct ${name}`)) continue;
			assert.deepEqual(readWGSLStructFieldNames(code, name), readLayoutFieldNames(layout),
				`${key}: ${name} CPU/GPU ABI must agree`);
		}
		const declarations = [...code.matchAll(/^(?:struct|fn)\s+(\w+)/gm)].map((m) => m[1]);
		assert.equal(new Set(declarations).size, declarations.length,
			`${key}: shared imports must not duplicate WGSL declarations`);
		assert.equal(/__WEBGPU_|#import/.test(code), false, `${key}: unresolved shader imports`);
	}
}
ShaderSource.resetConfiguration();
Logger.reset();

function testInteriorMappingUniformABI() {
	const material = new ShaderMaterial({
		textureBindings: [{ name: "roomAtlas", texture: new Texture(), slot: 0 }],
		uniformBindings: [
			{ name: "roomTiling", type: "vec2f", value: [3, 3] },
			{ name: "roomDepth", type: "f32", value: 1 },
			{ name: "roomAspect", type: "f32", value: 1 },
		],
	});
	const compiler = new ShaderBackendCompileStage({
		runtime: new ShaderRuntime({ mode: "strict" }),
		profile: WEBGPU_TEST_PROFILE,
		mode: "strict",
	});
	for (const [stage, code, entryPoint] of [
		["vertex", INTERIOR_MAPPING_VERTEX_WGSL, "vsMain"],
		["fragment", INTERIOR_MAPPING_FRAGMENT_WGSL, "fsMainSingle"],
	]) {
		const compiled = compiler.compile({
			code, language: "wgsl", stage, entryPoint, sourceKind: "shader-material",
			generatedSourceBlocks: createShaderMaterialSourceBlocks({
				material, language: "wgsl", stage, source: code, wgslUniformBinding: 39,
			}),
		});
		assert.equal(compiled.hasErrors, false, `interior mapping ${stage} must compile`);
		assert.deepEqual(
			readWGSLStructFieldNames(compiled.code, "FrameCameraUniforms"),
			readLayoutFieldNames(WEBGPU_FRAME_CAMERA_UNIFORM_LAYOUT),
			`interior mapping ${stage}: camera CPU/GPU ABI must agree`,
		);
		assert.match(compiled.code,
			/@group\(0\)\s+@binding\(0\)\s+var<uniform>\s+frame:\s*FrameCameraUniforms/);
		assert.doesNotMatch(compiled.code, /#import|frame\.cameraPosition/);
		if (stage === "vertex") {
			assert.deepEqual(
				readWGSLStructFieldNames(compiled.code, "ObjectUniforms"),
				readLayoutFieldNames(WEBGPU_OBJECT_UNIFORM_LAYOUT),
				"interior mapping: object CPU/GPU ABI must agree",
			);
			const objectFields = compiled.code.match(/struct ObjectUniforms\s*\{([^}]+)\}/)[1];
			for (const [name, type] of [
				["modelMatrix", "mat4x4<f32>"],
				["prevModelMatrix", "mat4x4<f32>"],
				["normalMatrix", "mat4x4<f32>"],
				["instanceData", "vec4<f32>"],
			]) {
				assert.ok(objectFields.includes(`${name}: ${type}`), `${name} object GPU type`);
			}
			assert.match(compiled.code,
				/@group\(1\)\s+@binding\(0\)\s+var<uniform>\s+object:\s*ObjectUniforms/);
		} else {
			assert.match(compiled.code,
				/normalize\(input\.worldPosition\s*-\s*cameraPosition\(frame\.inverseView\)\)/,
				"room rays must originate at the inverse-view camera translation");
			assert.match(compiled.code, /return inverseView\[3\]\.xyz;/);
		}
	}
}

function testMatrixPackingAndDepthRemap() {
	const matrix = new Matrix4([
		[1, 2, 3, 4],
		[5, 6, 7, 8],
		[9, 10, 11, 12],
		[13, 14, 15, 16],
	]);

	assert.deepEqual(
		Array.from(packMatrix4ForWGSL(matrix)),
		[1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15, 4, 8, 12, 16]
	);
	assert.equal(remapClipSpaceDepth(-1, 1), 0);
	assert.equal(remapClipSpaceDepth(1, 1), 1);
}

function testTransformComposition() {
	const transform = {
		position: { x: 3, y: -2, z: 5 },
		rotation: { x: Math.PI / 4, y: Math.PI / 6, z: -Math.PI / 3 },
		scale: { x: 2, y: 3, z: 4 },
	};
	const expected = Matrix4.multiply(
		Matrix4.fromTranslation([
			transform.position.x,
			transform.position.y,
			transform.position.z,
		]),
		Matrix4.multiply(
			Matrix4.rotationFromEuler(
				transform.rotation.x,
				transform.rotation.y,
				transform.rotation.z
			),
			Matrix4.fromScale([
				transform.scale.x,
				transform.scale.y,
				transform.scale.z,
			])
		)
	);

	assert.deepEqual(
		Matrix4.fromTransform(transform).elements,
		expected.elements
	);
}

function testMaterialAdaptation() {
	const pbr = new PBRMaterial({
		albedo: { r: 128, g: 64, b: 32 },
		roughness: 0.25,
		metalness: 0.75,
		reflectance: 0.6,
	});
	const pbrData = createWebGPUMaterialUniformData(pbr);
	assert.equal(pbrData.shadingFamily, "pbr");
	assert.ok(Math.abs(pbrData.common.baseColorFactor[0] - 128 / 255) < 1e-6);
	assert.ok(Math.abs(pbrData.lighting.surfaceParams0[0] - 0.25) < 1e-6);
	assert.ok(Math.abs(pbrData.lighting.surfaceParams0[1] - 0.75) < 1e-6);
	assert.ok(Math.abs(pbrData.lighting.surfaceParams0[2] - 0.6) < 1e-6);
	assert.equal(pbrData.common.textureSlots.length, WEBGPU_TEXTURE_SLOT_COUNT);
	assert.deepEqual(pbrData.lighting.pbrMasks, [0, 0, 0, 0]);
	pbr.albedoMapUV = 2;
	pbr.normalMapUV = 3;
	const pbrUVData = createWebGPUMaterialUniformData(pbr);
	assert.equal(pbrUVData.common.textureSlots[0].transformB[1], 2);
	assert.equal(pbrUVData.common.textureSlots[2].transformB[1], 3);
	pbr.anisotropyStrength = 0.75;
	pbr.anisotropyRotation = Math.PI / 2;
	pbr.anisotropyMap = new Texture({
		data: new Uint8ClampedArray([255, 128, 128, 255]),
		width: 1,
		height: 1,
		colorSpace: "Linear",
	});
	pbr.anisotropyMapUV = 2;
	const pbrAnisotropyData = createWebGPUMaterialUniformData(pbr);
	assert.ok(Math.abs(pbrAnisotropyData.lighting.anisotropyParams[0] - 0.75) < 1e-6);
	assert.ok(Math.abs(pbrAnisotropyData.lighting.anisotropyParams[1]) < 1e-6);
	assert.ok(Math.abs(pbrAnisotropyData.lighting.anisotropyParams[2] - 1) < 1e-6);
	assert.equal(
		pbrAnisotropyData.common.textureSlots[WEBGPU_TEXTURE_SLOT.ANISOTROPY].transformB[1],
		2
	);
	assert.equal(
		pbrAnisotropyData.common.textureSlots[WEBGPU_TEXTURE_SLOT.ANISOTROPY].transformB[3],
		0
	);
	assert.equal(
		pbrAnisotropyData.common.textureSlots[WEBGPU_TEXTURE_SLOT.ANISOTROPY].map,
		pbr.anisotropyMap
	);
	assert.equal(
		pbrAnisotropyData.lighting.pbrMasks[0],
		1 << 8
	);
	assert.equal(
		pbrAnisotropyData.lighting.pbrMasks[1],
		1 << 16
	);
	assert.equal(pbrAnisotropyData.pipelineKey, pbrData.pipelineKey);

	const genericPBR = new Material({
		shading: ShadingModel.PBR,
		map: new Texture({
			data: new Uint8ClampedArray([255, 255, 255, 255]),
			width: 1,
			height: 1,
		}),
	});
	const genericPBRData = createWebGPUMaterialUniformData(genericPBR);
	assert.deepEqual(genericPBRData.lighting.pbrMasks, [1, 1, 0, 0]);
	genericPBR.clearcoatMap = genericPBR.map;
	genericPBR.clearcoat = 0;
	let genericFeatures = createWebGPUMaterialUniformData(genericPBR).lighting.pbrMasks;
	assert.equal(genericFeatures[0] & (1 << 5), 0);
	assert.notEqual(genericFeatures[1] & (1 << 7), 0);
	genericPBR.clearcoat = 1;
	genericFeatures = createWebGPUMaterialUniformData(genericPBR).lighting.pbrMasks;
	assert.notEqual(genericFeatures[0] & (1 << 5), 0);
	const pbrEquivalent = new PBRMaterial({
		map: genericPBR.map, clearcoatMap: genericPBR.map, clearcoat: 1,
	});
	assert.deepEqual(
		genericFeatures, createWebGPUMaterialUniformData(pbrEquivalent).lighting.pbrMasks,
		"generic PBR and PBRMaterial must encode the same semantics",
	);


	const allFeatures = new PBRMaterial({
		clearcoat: 1, sheenColorFactor: { r: 255, g: 0, b: 0 },
		transmissionFactor: 1, iridescenceFactor: 1, anisotropyStrength: 1,
	});
	for (const property of [
		"map", "metallicRoughnessMap", "normalMap", "emissiveMap", "occlusionMap",
		"specularMap", "specularColorMap", "clearcoatMap", "clearcoatRoughnessMap",
		"clearcoatNormalMap", "sheenColorMap", "sheenRoughnessMap", "transmissionMap",
		"thicknessMap", "iridescenceMap", "iridescenceThicknessMap", "anisotropyMap",
	]) allFeatures[property] = genericPBR.map;
	// Validate the backend-private WGSL ABI independently of material encodings.
	assert.deepEqual(
		createWebGPUMaterialUniformData(allFeatures).lighting.pbrMasks,
		[(1 << 10) - 1, (1 << 17) - 1, 0, 0],
	);

	const phong = new PhongMaterial({
		diffuse: { r: 128, g: 128, b: 128 },
		specular: { r: 255, g: 128, b: 64 },
		shininess: 24,
	});
	const phongData = createWebGPUMaterialUniformData(phong);
	assert.equal(phongData.shadingFamily, "phong");
	assert.ok(
		phongData.common.baseColorFactor[0] > 0.2 && phongData.common.baseColorFactor[0] < 0.22
	);
	assert.equal(phongData.lighting.ambientShininess[3], 24);
	assert.ok(phongData.lighting.specular[0] > 0.9);
	for (const shininess of [0, 1, 32, 128]) {
		const data = createWebGPUMaterialUniformData(
			new PhongMaterial({ shininess })
		);
		assert.equal(data.lighting.ambientShininess[3], shininess);
	}

	const unlit = new UnlitMaterial({
		diffuse: { r: 255, g: 32, b: 16 },
	});
	const unlitData = createWebGPUMaterialUniformData(unlit);
	assert.equal(unlitData.shadingFamily, "unlit");
	assert.equal(unlitData.lighting, null);

	const shader = new ShaderMaterial({
		uniformBindings: [
			{ name: "time", type: "f32", value: 2 },
			{ name: "mode", type: "i32", value: 7 },
			{ name: "flags", type: "u32", value: 3 },
			{ name: "tint", type: "vec4f", value: [1, 0.5, 0.25, 1] },
		],
	});
	const shaderData = createWebGPUMaterialUniformData(shader);
	assert.notEqual(shaderData.shaderUniforms.data, null);
	assert.ok(shaderData.shaderUniforms.byteLength >= 32);
	assert.ok(shaderData.shaderUniforms.cacheKey.includes("time:f32"));
	assert.equal(shaderData.shaderUniforms.valueRevision, shader.uniformValueRevision);
	const shaderRevision = shader.shaderRevision;
	shader.setUniform("time", 3);
	const shaderDataUpdated = createWebGPUMaterialUniformData(shader);
	assert.equal(shaderDataUpdated.shaderUniforms.valueRevision, shader.uniformValueRevision);
	assert.equal(shader.shaderRevision, shaderRevision);
}

function testPBRUnlitPreservesAuthoredState() {
	const texture = new Texture({
		data: new Uint8ClampedArray([255, 255, 255, 255]),
		width: 1,
		height: 1,
	});
	for (const map of [null, texture]) {
		const material = new PBRMaterial({
			albedo: { r: 12, g: 34, b: 56 },
			transmissionFactor: 0.75,
			transmissionMap: map,
			emissive: { r: 32, g: 64, b: 96 },
			emissiveIntensity: 2,
			opacity: 0.5,
			map,
			albedoMapUV: 2,
			emissiveMap: map,
			emissiveMapUV: 3,
		});
		material.shading = ShadingModel.Unlit;
		const unlit = createWebGPUMaterialUniformData(material);
		assert.equal(unlit.shadingFamily, "unlit");
		assert.equal(unlit.lighting, null);
		assert.equal(material.transmissionMap, map);
		assert.ok(unlit.pipelineKey.includes("opaque"));
		assert.deepEqual(unlit.common.baseColorFactor, [12 / 255, 34 / 255, 56 / 255, 0.5]);
		assert.deepEqual(unlit.common.emissiveFactor, [32 / 255, 64 / 255, 96 / 255, 2]);
		assert.equal(unlit.common.textureSlots[WEBGPU_TEXTURE_SLOT.BASE_COLOR].map, map);
		assert.equal(unlit.common.textureSlots[WEBGPU_TEXTURE_SLOT.BASE_COLOR].transformB[1], 2);
		assert.equal(unlit.common.textureSlots[WEBGPU_TEXTURE_SLOT.EMISSIVE].map, map);
		assert.equal(unlit.common.textureSlots[WEBGPU_TEXTURE_SLOT.EMISSIVE].transformB[1], 3);

		material.shading = ShadingModel.PBR;
		const restored = createWebGPUMaterialUniformData(material);
		assert.equal(restored.shadingFamily, "pbr");
		assert.ok(restored.lighting);
		assert.equal(material.transmissionMap, map);
		assert.ok(restored.pipelineKey.includes("transmission"));
		assert.deepEqual(restored.common.baseColorFactor, [12 / 255, 34 / 255, 56 / 255, 0.5]);
	}
}

function testFeatureGate() {
	const featureState = resolveFeatureState(
		{
			enableSH: true,
			enableReflection: true,
		},
		{
			sh: false,
			shadows: true,
			reflection: false,
			environment: false,
			clusteredLighting: false,
			oit: false,
		},
		"webgpu"
	);

	assert.equal("enableLighting" in featureState, false);
	assert.equal(featureState.enableSH, false);
	assert.equal(featureState.enableReflection, false);
	assert.equal(featureState.warnings.length, 2);
}

async function testSceneSourcesPreserveSourceLocations() {
	for (const [definition, entryPoint, path] of [
		[webgpuSceneShader, "fsMainPBR", "./webgpu/scene/fragmentSingleTarget.wgsl"],
	]) {
		const original = readFileSync(new URL(`../../../src/shaders/${path.slice(2)}`,
			import.meta.url), "utf8").split(/\r?\n/);
		const sourceLine = original.findIndex(line => line.includes(`fn ${entryPoint}(`)) + 1;
		assert.ok(sourceLine > 0);
		const { source } = await ShaderSource.load(definition);
		const lines = source.code.split(/\r?\n/);
		const generatedLine = lines.findIndex(line => line.includes(`fn ${entryPoint}(`)) + 1;
		const mapped = mapShaderGeneratedLocation(source.sourceMap, generatedLine, 1);
		assert.equal(mapped.sourcePath, path, "composite sources must retain original asset paths");
		assert.equal(mapped.sourceLine, sourceLine, "composite sources must retain asset line numbers");
		const visibilityLine = lines.findIndex(line =>
			line.includes("fn sampleDirectionalShadowVisibility(")) + 1;
		const visibility = mapShaderGeneratedLocation(source.sourceMap, visibilityLine, 1);
		assert.equal(visibility.sourcePath, "./webgpu/common/shadowVisibility.wgsl");
		assert.equal(visibility.sourceLine, 1);
	}
}

async function testSceneShaderCoverage() {
	const WEBGPU_SCENE_SHADER = compileWebGPUShader(
		(await ShaderSource.load(webgpuSceneShader)).source.code,
	);
	// These numeric types are part of the GPU buffer ABI: float flags/counts
	// would reinterpret integer payload bytes rather than decode their values.
	assert.match(WEBGPU_SCENE_SHADER, /lightCounts:\s*vec4<u32>/);
	assert.doesNotMatch(WEBGPU_SCENE_SHADER, /lightingEnabled:\s*u32/);
	assert.match(WEBGPU_SCENE_SHADER, /shadowsEnabled:\s*u32/);
	assert.match(WEBGPU_SCENE_SHADER, /shAmbientEnabled:\s*u32/);
	for (const [name, layout] of [
		["ObjectUniforms", WEBGPU_OBJECT_UNIFORM_LAYOUT],
		["MaterialCommonUniforms", WEBGPU_MATERIAL_COMMON_UNIFORM_LAYOUT],
		["PBRMaterialUniforms", WEBGPU_PBR_MATERIAL_UNIFORM_LAYOUT],
		["PhongMaterialUniforms", WEBGPU_PHONG_MATERIAL_UNIFORM_LAYOUT],
		["FlatMaterialUniforms", WEBGPU_FLAT_MATERIAL_UNIFORM_LAYOUT],
	]) {
		assert.deepEqual(
			readWGSLStructFieldNames(WEBGPU_SCENE_SHADER, name),
			readLayoutFieldNames(layout),
			`${name} CPU and WGSL member order must match`,
		);
	}
	const WEBGPU_ENVIRONMENT_SHADER = compileWebGPUShader(
		(await ShaderSource.load(webgpuEnvironmentShader)).source.code,
	);
	const WEBGPU_SSR_SHADER = (await ShaderSource.load(
		webgpuPostprocessSsrShader
	)).source.code;

	assert.ok(
		WEBGPU_SCENE_SHADER.includes(
			"let pointCount = frameLights.lightCounts.y;"
		)
	);
	assert.ok(
		WEBGPU_SCENE_SHADER.includes(
			"frameLights.pointLights[i].positionRange.xyz - input.worldPosition"
		)
	);
	assert.ok(WEBGPU_SCENE_SHADER.includes("let areaCount = areaLightCount();"));
	assert.ok(
		/evaluateAreaLight\(\s*frameLights\.areaLights\[i\],\s*input\.worldPosition,\s*sampleIndex\s*\)/.test(
			WEBGPU_SCENE_SHADER
		)
	);
	assert.ok(WEBGPU_SCENE_SHADER.includes("if (!isClusteredLightingEnabled())"));
	assert.ok(
		/evaluateAreaLight\(\s*areaRecord,\s*input\.worldPosition,\s*sampleIndex\s*\)/.test(
			WEBGPU_SCENE_SHADER
		)
	);
	for (const source of [WEBGPU_SCENE_SHADER]) {
		assert.equal(
			/\w+\s*:\s*ShadowData\b/.test(source),
			false,
			"fragment sampling must not pass cascade arrays through a ShadowData value",
		);
		assert.equal(
			/let\s+\w+\s*=\s*frameShadows\.(directionalShadows|spotShadows)\[[^\]]+\]\s*;/.test(source),
			false,
			"fragment sampling must load shadow fields rather than a complete uniform record",
		);
		for (const [name, field] of [
			["sampleDirectionalShadowVisibility", "directionalShadows"],
			["sampleSpotShadowVisibility", "spotShadows"],
		]) {
			assert.ok(
				new RegExp(`fn ${name}\\([^)]*\\) -> vec3<f32> \\{\\s*` +
					`if \\(frameShadows\\.shadowsEnabled == 0u\\) \\{\\s*return vec3<f32>\\(1\\.0\\);\\s*\\}\\s*` +
					`if \\(frameShadows\\.${field}\\[index\\]\\.paramsA\\.x < 0\\.5\\) \\{\\s*` +
					`return vec3<f32>\\(1\\.0\\);`).test(source),
				"disabled shadows must exit before cascade or projection-data work",
			);
		}
	}
	assert.ok(WEBGPU_SCENE_SHADER.includes("sampler_comparison"));
	assert.ok(WEBGPU_SCENE_SHADER.includes("textureSampleCompareLevel("));
	assert.ok(WEBGPU_SCENE_SHADER.includes("textureLoad(shadowTransmittanceAtlas"));
	assert.ok(WEBGPU_SCENE_SHADER.includes("texture_depth_2d"));
	assert.ok(WEBGPU_SCENE_SHADER.includes("MAX_SHADOW_SEARCH_SAMPLES: i32 = 12"));
	assert.ok(WEBGPU_SCENE_SHADER.includes("MAX_SHADOW_FILTER_SAMPLES: i32 = 7"));
	assert.ok(WEBGPU_SCENE_SHADER.includes("depthProjectionParams"));
	assert.ok(WEBGPU_SCENE_SHADER.includes("linearizeShadowDepth"));
	assert.ok(WEBGPU_SCENE_SHADER.includes("let shadowNormal = normal;"));
	assert.ok(WEBGPU_SCENE_SHADER.includes("let pbrShadowNormal = pbrNormal;"));
	assert.ok(WEBGPU_SCENE_SHADER.includes("let slopeBias = max(paramsC.x, 0.0);"));
	assert.ok(WEBGPU_SCENE_SHADER.includes("return encodeOctahedralNormal(cameraWorldToViewDirection("));
	for (const postProcessShader of [
		ssao,
		ssgi,
		WEBGPU_SSR_SHADER,
	]) {
		assert.ok(postProcessShader.includes("fn octahedralWrap("));
		assert.ok(!postProcessShader.includes("sqrt(z2)"));
	}
	assert.ok(WEBGPU_SCENE_SHADER.includes("@group(0) @binding(2)"));
	assert.doesNotMatch(WEBGPU_SCENE_SHADER, /FogUniforms|ignisComputeFogFactor/);
	assert.ok(WEBGPU_SCENE_SHADER.includes("@group(0) @binding(7) var brdfLUTTexture"));
	assert.ok(WEBGPU_SCENE_SHADER.includes("@group(0) @binding(9) var shadowComparisonSampler"));
	assert.ok(WEBGPU_SCENE_SHADER.includes("@group(2) @binding(0)"));
	assert.ok(WEBGPU_SCENE_SHADER.includes("if (isClusteredLightingEnabled())"));
	assert.ok(WEBGPU_SCENE_SHADER.includes("@location(4) gMotionDepth"));
	assert.ok(WEBGPU_SCENE_SHADER.includes("frame.prevViewProjection"));
	assert.ok(WEBGPU_SCENE_SHADER.includes("object.prevModelMatrix"));
	assert.ok(WEBGPU_SCENE_SHADER.includes("@group(1) @binding(29) var iridescenceTexture"));
	assert.ok(
		WEBGPU_SCENE_SHADER.includes(
			"@group(1) @binding(31) var iridescenceThicknessTexture"
		)
	);
	assert.ok(
		WEBGPU_SCENE_SHADER.includes(
			"@group(1) @binding(34) var<uniform> animationParams"
		)
	);
	assert.ok(
		WEBGPU_SCENE_SHADER.includes(
			"@group(1) @binding(35) var<storage, read> jointMatrices"
		)
	);
	assert.ok(
		WEBGPU_SCENE_SHADER.includes(
			"@group(1) @binding(33) var anisotropyTexture"
		)
	);
	assert.ok(!WEBGPU_SCENE_SHADER.includes("anisotropyTextureTransformA"));
	assert.ok(!WEBGPU_SCENE_SHADER.includes("anisotropyTextureTransformB"));
	assert.ok(!WEBGPU_SCENE_SHADER.includes("var iridescenceSampler"));
	assert.ok(!WEBGPU_SCENE_SHADER.includes("var iridescenceThicknessSampler"));
	assert.ok(WEBGPU_SCENE_SHADER.includes("applySkinning("));
	assert.ok(WEBGPU_SCENE_SHADER.includes("fn fsMainOITPBR("));
	assert.ok(WEBGPU_SCENE_SHADER.includes("fn fsMainTransmissionCapturePBR("));
	assert.ok(WEBGPU_SCENE_SHADER.includes("@builtin(vertex_index)"));
	assert.ok(WEBGPU_SCENE_SHADER.includes("@builtin(front_facing) frontFacing"));
	assert.ok(WEBGPU_SCENE_SHADER.includes("doubleSided && !frontFacing"));
	assert.ok(WEBGPU_SCENE_SHADER.includes("dot(pbrNormal, geometryNormal) < 0.0"));
	assert.ok(!WEBGPU_SCENE_SHADER.includes("doubleSided && dot(normal, viewDir)"));
	assert.ok(WEBGPU_SCENE_SHADER.includes("@location(8) weights1"));
	assert.ok(WEBGPU_ENVIRONMENT_SHADER.includes("@group(0) @binding(1)"));
	assert.ok(WEBGPU_ENVIRONMENT_SHADER.includes("prevViewProjection"));
	assert.ok(WEBGPU_ENVIRONMENT_SHADER.includes("jitterNdc"));
	assert.ok(WEBGPU_ENVIRONMENT_SHADER.includes("atan2(direction.x, direction.z)"));
	assert.ok(!WEBGPU_ENVIRONMENT_SHADER.includes("inputIsLinear"));
	assert.ok(
		WEBGPU_ENVIRONMENT_SHADER.includes(
			"return vec4<f32>(max(skyColor, vec3<f32>(0.0)), 1.0);"
		)
	);
}

function testDirectPBRLightTransportInputs() {
	const sharedContribution = new RegExp(
		"^evaluatePBRDirectLight\\(\\s*pbrSurface,\\s*lightDirection,\\s*radiance," +
			"\\s*(?:shadow|vec3<f32>\\(1\\.0\\)),\\s*ior,\\s*volumeAttenuation\\s*\\)$",
	);
	const contributions = [...fragmentPbr.matchAll(/directLight\s*\+=\s*([^;]+);/g)];
	assert.ok(contributions.length >= 4, "PBR must contribute direct lighting");
	for (const [, contribution] of contributions) {
		assert.match(
			contribution,
			sharedContribution,
			"PBR must evaluate reflection and transmission with the same light, " +
				"shadow visibility, IOR, and volume attenuation",
		);
	}
}

async function testForwardMRTOutputABI() {
	const sceneShader = (await ShaderSource.load(webgpuSceneShader)).source.code;
	const slots = [
		["gAlbedoAlpha", 1],
		["gNormalRoughMetal", 2],
		["gEmissiveOcclusion", 3],
		["gMotionDepth", 4],
	];
	assert.equal(WEBGPU_MRT_COLOR_TARGET_COUNT, slots.length + 1);
	for (const [name, slot] of slots) {
		assert.ok(
			sceneShader.includes(`@location(${slot}) ${name}`),
			`${name} must match the forward MRT output location`
		);
	}
}

function testScenePipelineLimitConstantsMatchLayout() {
	const device = {
		bindGroupLayouts: [],
		pipelineLayouts: [],
		createBindGroupLayout(desc) {
			const layout = { desc };
			this.bindGroupLayouts.push(layout);
			return layout;
		},
		createPipelineLayout(desc) {
			const layout = { desc };
			this.pipelineLayouts.push(layout);
			return layout;
		},
	};
	const layouts = createWebGPUPipelineLayouts(device);
	const modelBindings = (family) => new Set(
		layouts.modelBindGroupLayouts[family].desc.entries.map((entry) => entry.binding)
	);
	assert.ok(modelBindings("pbr").has(WEBGPU_MODEL_BINDING_MATERIAL_COMMON));
	assert.ok(modelBindings("pbr").has(WEBGPU_MODEL_BINDING_PBR_MATERIAL));
	assert.equal(modelBindings("pbr").has(WEBGPU_MODEL_BINDING_PHONG_MATERIAL), false);
	assert.ok(modelBindings("phong").has(WEBGPU_MODEL_BINDING_PHONG_MATERIAL));
	assert.ok(modelBindings("flat").has(WEBGPU_MODEL_BINDING_FLAT_MATERIAL));
	assert.equal(modelBindings("unlit").has(WEBGPU_MODEL_BINDING_PBR_MATERIAL), false);
	assert.equal(modelBindings("unlit").has(WEBGPU_MODEL_BINDING_PHONG_MATERIAL), false);
	assert.equal(modelBindings("unlit").has(WEBGPU_MODEL_BINDING_FLAT_MATERIAL), false);
	for (const family of ["pbr", "phong", "flat", "unlit"]) {
		const objectEntry = layouts.modelBindGroupLayouts[family].desc.entries
			.find((entry) => entry.binding === 0);
		assert.equal(objectEntry.buffer.hasDynamicOffset, true,
			`${family} object uniforms must use a dynamic arena offset`);
		assert.equal(objectEntry.buffer.minBindingSize, WEBGPU_OBJECT_UNIFORM_BYTE_SIZE);
	}
	const depthObjectEntry = layouts.depthModelBindGroupLayout.desc.entries
		.find((entry) => entry.binding === 0);
	assert.equal(depthObjectEntry.buffer.hasDynamicOffset, true,
		"depth prepass object uniforms must use the same dynamic arena offset");
	assert.equal(depthObjectEntry.buffer.minBindingSize, WEBGPU_OBJECT_UNIFORM_BYTE_SIZE);
	const getFragmentEntries = (pipelineLayout) =>
		pipelineLayout.desc.bindGroupLayouts.flatMap((layout) =>
			layout.desc.entries.filter(
				(entry) => (entry.visibility & GPUShaderStage.FRAGMENT) !== 0
			)
		);
	const sceneFragmentEntries = getFragmentEntries(layouts.scenePipelineLayouts.pbr);
	const planarReflectionFragmentEntries = getFragmentEntries(
		layouts.planarReflectionPipelineLayouts.pbr
	);
	const sceneSampledTextureCount = sceneFragmentEntries.filter(
		(entry) => !!entry.texture
	).length;
	const planarReflectionSampledTextureCount =
		planarReflectionFragmentEntries.filter((entry) => !!entry.texture).length;
	const samplerCount = sceneFragmentEntries.filter(
		(entry) => !!entry.sampler
	).length;
	const planarReflectionSamplerCount = planarReflectionFragmentEntries.filter(
		(entry) => !!entry.sampler
	).length;

	assert.equal(
		sceneSampledTextureCount,
		WEBGPU_SCENE_REQUIRED_FRAGMENT_SAMPLED_TEXTURE_COUNT
	);
	assert.equal(
		planarReflectionSampledTextureCount,
		WEBGPU_PLANAR_REFLECTION_REQUIRED_FRAGMENT_SAMPLED_TEXTURE_COUNT
	);
	assert.equal(layouts.scenePipelineLayouts.pbr.desc.bindGroupLayouts.length, 3);
	assert.equal(WEBGPU_REQUIRED_FRAGMENT_SAMPLED_TEXTURE_COUNT,
		Math.max(sceneSampledTextureCount, planarReflectionSampledTextureCount));
	assert.equal(samplerCount, WEBGPU_SCENE_REQUIRED_FRAGMENT_SAMPLER_COUNT);
	assert.equal(
		planarReflectionSamplerCount,
		WEBGPU_SCENE_REQUIRED_FRAGMENT_SAMPLER_COUNT
	);
	assert.ok(samplerCount <= 16);
	assert.ok(planarReflectionSamplerCount <= 16);
	assert.equal(WEBGPU_MRT_COLOR_BYTES_PER_SAMPLE, 40);
	const requiredLimits = createWebGPURequiredLimits({
		maxSampledTexturesPerShaderStage: 32,
		maxSamplersPerShaderStage: 16,
		maxStorageBuffersPerShaderStage: 8,
		maxUniformBuffersPerShaderStage: 12,
		maxStorageTexturesPerShaderStage: 4,
		maxColorAttachments: 8,
		maxColorAttachmentBytesPerSample: 128,
		maxTextureDimension2D: 16384,
	});
	assert.equal(requiredLimits.maxColorAttachmentBytesPerSample, WEBGPU_MRT_COLOR_BYTES_PER_SAMPLE);
	assert.equal(requiredLimits.maxColorAttachments, WEBGPU_MRT_COLOR_TARGET_COUNT);
	assert.equal(requiredLimits.maxSampledTexturesPerShaderStage,
		Math.max(sceneSampledTextureCount, planarReflectionSampledTextureCount));
}

function testShadowDepthLayoutMatchesTransmittanceShaderBinding() {
	const shadowDepthShader = readFileSync(
		"src/shaders/webgpu/shadow/depth.wgsl",
		"utf8"
	);
	const shadowPassSource = readFileSync(
		"src/backends/webgpu/WebGPUShadowCasterRenderer.ts",
		"utf8"
	);
	const depthLayoutBindingPattern = new RegExp([
		"label: \"WebGPUShadowDepthBindGroupLayout\"",
		"binding: 2,",
		"visibility: GPUShaderStage\\.VERTEX,",
		"buffer: \\{ type: \"read-only-storage\" \\}",
	].join("[\\s\\S]*"));
	const depthBindGroupEntryPattern = new RegExp([
		"label: `WebGPUShadowDepthMvpBindGroup_",
		"binding: 2,",
		"resource: \\{ buffer: transmittanceBuffer \\}",
	].join("[\\s\\S]*"));

	assert.ok(
		shadowDepthShader.includes(
			"@group(0) @binding(2) var<storage, read> shadowTransmittance"
		)
	);
	assert.match(shadowPassSource, depthLayoutBindingPattern);
	assert.match(shadowPassSource, depthBindGroupEntryPattern);
	assert.ok(shadowDepthShader.includes("let jointOffset = instanceData.jointBaseOffset;"));
	assert.ok(
		shadowDepthShader.includes(
			"let morphWeightOffset = instanceData.morphWeightBaseOffset;"
		)
	);
	assert.equal(shadowDepthShader.includes("localInstanceIndex *"), false);
}

function testParticleShaderDepthConsistency() {
	const WEBGPU_PARTICLE_SHADER = compileWebGPUShader(particleRender);
	assert.doesNotMatch(
		WEBGPU_PARTICLE_SHADER,
		/shadow|Shadow|sampler_comparison|texture_depth_2d/,
		"billboards must not carry shadow uniforms, resources, flags, or sampling code",
	);
	const simulationShader = readFileSync("src/shaders/webgpu/particles/simulation.wgsl", "utf8");
	assert.doesNotMatch(simulationShader, /shadow/i,
		"GPU particle simulation payloads must not carry shadow fields");
	assert.deepEqual(
		[...WEBGPU_PARTICLE_SHADER.matchAll(/@group\(0\) @binding\((\d+)\)/g)]
			.map((match) => Number(match[1])),
		[0],
		"billboard frame bindings contain only camera uniforms",
	);

	assert.ok(
		WEBGPU_PARTICLE_SHADER.includes(
			"let currJitter = frame.jitterNdc * clipPosition.w;"
		)
	);
	assert.ok(
		WEBGPU_PARTICLE_SHADER.includes(
			"clipPosition.z = clipPosition.z * 0.5 + clipPosition.w * 0.5;"
		)
	);
	assert.ok(WEBGPU_PARTICLE_SHADER.includes("struct ParticleUVTransform"));
	assert.ok(
		WEBGPU_PARTICLE_SHADER.includes("@group(1) @binding(2) var<uniform>")
	);
	assert.doesNotMatch(WEBGPU_PARTICLE_SHADER, /FogUniforms|ignisComputeFogFactor/);
	assert.ok(
		WEBGPU_PARTICLE_SHADER.includes(
			"input.uv.x * particleUVTransform.transformA.x"
		)
	);
	assert.ok(
		WEBGPU_PARTICLE_SHADER.includes(
			"rotatedUV + particleUVTransform.transformA.zw"
		)
	);
	assert.ok(WEBGPU_PARTICLE_SHADER.includes("fn fsMainOIT("));
}

async function testWebGPUShaderConstantTokenInjection() {
	const rawSceneShader = (await ShaderSource.load(webgpuSceneShader)).source.code;
	const rawEnvironmentShader = (await ShaderSource.load(webgpuEnvironmentShader)).source.code;
	const rawSSRShader = (await ShaderSource.load(webgpuPostprocessSsrShader)).source.code;
	const rawClusteredCullShader =
		(await ShaderSource.load(webgpuClusteredLightingCullShader)).source.code;
	// Captures disable temporal jitter. Their lookup UV must be computed before
	// jitter moves the reflector geometry to match the main-view depth buffer.
	const captureNdc = planarComposite.indexOf("let ndc =");
	const rasterJitter = planarComposite.indexOf("frame.jitterNdc");
	assert.ok(captureNdc >= 0 && rasterJitter > captureNdc,
		"planar reflection UV must remain unjittered while raster position uses current jitter");
	assert.deepEqual(
		readWGSLStructFieldNames(planarComposite, "ObjectUniforms"),
		readLayoutFieldNames(WEBGPU_OBJECT_UNIFORM_LAYOUT),
	);
	assert.deepEqual(
		readWGSLStructFieldNames(planarComposite, "MaterialCommonUniforms"),
		readLayoutFieldNames(WEBGPU_MATERIAL_COMMON_UNIFORM_LAYOUT),
	);

	const compileStage = new ShaderBackendCompileStage({
		runtime: new ShaderRuntime({ mode: "strict" }),
		profile: WEBGPU_TEST_PROFILE,
		mode: "strict",
	});
	const compileShader = async (code, label, sourceKind) => {
		const result = await compileStage.compileAsync({
			code,
			language: "wgsl",
			stage: "unknown",
			label,
			sourceKind,
		});
		return result.code;
	};
	const WEBGPU_SCENE_SHADER = await compileShader(
		rawSceneShader,
		"test-webgpu-scene-shader",
		"builtin-scene"
	);
	const WEBGPU_ENVIRONMENT_SHADER = await compileShader(
		rawEnvironmentShader,
		"test-webgpu-environment-shader",
		"builtin-environment"
	);
	const WEBGPU_PARTICLE_SHADER = await compileShader(
		particleRender,
		"test-webgpu-particle-shader",
		"particle"
	);
	const WEBGPU_SSR_SHADER = await compileShader(
		rawSSRShader,
		"test-webgpu-ssr-shader",
		"postprocess"
	);
	const WEBGPU_CLUSTERED_CULL_SHADER = await compileShader(
		rawClusteredCullShader,
		"test-webgpu-clustered-cull-shader",
		"clustered"
	);
	const WEBGPU_PLANAR_REFLECTION_COMPOSITE_SHADER = await compileShader(
		planarComposite,
		"test-webgpu-planar-reflection-composite-shader",
		"builtin-scene"
	);

	assert.ok(
		WEBGPU_SCENE_SHADER.includes(
			`directionalLights: array<DirectionalLightData, ${MAX_DIRECTIONAL_LIGHTS}>`
		)
	);
	assert.ok(WEBGPU_SCENE_SHADER.includes("const PI: f32 = 3.14159265359;"));
	assert.ok(WEBGPU_SCENE_SHADER.includes("const INV_PI: f32 = 0.31830988618;"));
	assert.ok(WEBGPU_SCENE_SHADER.includes("compensateCascadeDepthRange"));
	assert.ok(WEBGPU_SCENE_SHADER.includes("length(shadowClipDepthRow) * 0.5"));
	assert.doesNotMatch(WEBGPU_PARTICLE_SHADER, /cascadeDepthBiasScale|FrameShadowUniforms/);
	assert.ok(
		WEBGPU_SCENE_SHADER.includes(
			`pointLights: array<PointLightData, ${MAX_POINT_LIGHTS}>`
		)
	);
	assert.ok(
		WEBGPU_SCENE_SHADER.includes(
			`spotLights: array<SpotLightData, ${MAX_SPOT_LIGHTS}>`
		)
	);
	assert.ok(
		WEBGPU_SCENE_SHADER.includes(
			`areaLights: array<AreaLightData, ${MAX_AREA_LIGHTS}>`
		)
	);
	assert.ok(
		WEBGPU_SCENE_SHADER.includes(
			`shAmbientCoeffs: array<vec4<f32>, ${WEBGPU_SH_COEFFICIENT_COUNT}>`
		)
	);
	assert.ok(
		WEBGPU_SCENE_SHADER.includes(
			`localLightProbeWorldToProbeRow0: array<vec4<f32>, ${MAX_LOCAL_LIGHT_PROBES}>`
		)
	);
	assert.ok(
		WEBGPU_SCENE_SHADER.includes(
			`reflectionProbes: array<ReflectionProbeData, ${MAX_REFLECTION_PROBES}>`
		)
	);
	assert.ok(
		WEBGPU_SCENE_SHADER.includes(
			`textureTransformA: array<vec4<f32>, ${WEBGPU_TEXTURE_SLOT_COUNT}>`
		)
	);
	assert.ok(
		WEBGPU_SCENE_SHADER.includes(
			`textureTransformB: array<vec4<f32>, ${WEBGPU_TEXTURE_SLOT_COUNT}>`
		)
	);
	assert.ok(WEBGPU_SCENE_SHADER.includes("pbrMasks: vec4<u32>"));
	assert.ok(
		WEBGPU_SCENE_SHADER.includes(
			"if (hasPBRTexture(material, PBR_TEXTURE_METALLIC_ROUGHNESS_MAP))"
		)
	);
	assert.ok(
		WEBGPU_SCENE_SHADER.includes(
			"hasPBRFeature(material, PBR_FEATURE_TRANSMISSION)"
		)
	);
	assert.ok(
		WEBGPU_ENVIRONMENT_SHADER.includes("struct FrameCameraUniforms")
	);
	assert.ok(
		WEBGPU_PARTICLE_SHADER.includes("struct FrameCameraUniforms")
	);
	assert.doesNotMatch(WEBGPU_PARTICLE_SHADER, /frameShadows/);
	assert.ok(
		WEBGPU_SSR_SHADER.includes("struct FrameCameraUniforms")
	);
	assert.ok(
		WEBGPU_CLUSTERED_CULL_SHADER.includes("struct FrameCameraUniforms")
	);
	assert.ok(
		WEBGPU_SSR_SHADER.includes(
			"@group(0) @binding(6) var composePlanarReflectionMask"
		)
	);
	assert.ok(
		WEBGPU_PLANAR_REFLECTION_COMPOSITE_SHADER.includes(
			`textureTransformA: array<vec4<f32>, ${WEBGPU_TEXTURE_SLOT_COUNT}>`
		)
	);
	assert.ok(
		WEBGPU_PLANAR_REFLECTION_COMPOSITE_SHADER.includes(
			"@group(2) @binding(0) var reflectionTexture"
		)
	);
	assert.ok(!WEBGPU_SCENE_SHADER.includes("__WEBGPU_"));
	assert.ok(!WEBGPU_ENVIRONMENT_SHADER.includes("__WEBGPU_"));
	assert.ok(!WEBGPU_PARTICLE_SHADER.includes("__WEBGPU_"));
	assert.ok(!WEBGPU_SSR_SHADER.includes("__WEBGPU_"));
	assert.ok(!WEBGPU_CLUSTERED_CULL_SHADER.includes("__WEBGPU_"));
	assert.ok(!WEBGPU_PLANAR_REFLECTION_COMPOSITE_SHADER.includes("__WEBGPU_"));
}

async function run() {
	try {
		await testMatrixPackingAndDepthRemap();
		await testTransformComposition();
		await testMaterialAdaptation();
		await testPBRUnlitPreservesAuthoredState();
		await testFeatureGate();
		await testSceneSourcesPreserveSourceLocations();
		await testSceneShaderCoverage();
		testDirectPBRLightTransportInputs();
		await testSharedFrameUniformABI();
		testInteriorMappingUniformABI();
		await testForwardMRTOutputABI();
		await testScenePipelineLimitConstantsMatchLayout();
		await testShadowDepthLayoutMatchesTransmittanceShaderBinding();
		testParticleShaderDepthConsistency();
		await testWebGPUShaderConstantTokenInjection();
		console.log("WebGPU bridge shader contracts tests passed");
	} finally {
		ShaderSource.resetConfiguration();
		Logger.reset();
		if (previousGPUShaderStage === undefined) {
			delete globalThis.GPUShaderStage;
		} else {
			globalThis.GPUShaderStage = previousGPUShaderStage;
		}
	}
}
await run();
