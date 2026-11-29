import assert from "node:assert/strict";

import { createWebGPUResourceManager } from "../../helpers/fakes.mjs";
import { ShaderCompileError } from "../../../src/foundation/Error.ts";
import { MeshInstance } from "../../../src/meshes/MeshInstance.ts";
import {
	WebGPUFrameServiceOwner as WebGPURenderResources
} from "../../../src/backends/webgpu/WebGPUFrameServiceOwner.ts";
import {
	ShaderSource
} from "../../../src/shaders/ShaderSource.ts";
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
	Material, AlphaMode, ShadingModel
} from "../../../src/materials/Material.ts";
import { UnlitMaterial } from "../../../src/materials/UnlitMaterial.ts";
import {
	ShaderMaterial
} from "../../../src/materials/ShaderMaterial.ts";
import {
	WebGPUScenePipelineResources,
} from "../../../src/backends/webgpu/WebGPUScenePipelineResources.ts";
import { resolveWebGPUScenePassDescriptor } from "../../../src/backends/webgpu/WebGPUScenePassDescriptors.ts";
import { WebGPUPlanarReflectionPass } from "../../../src/backends/webgpu/WebGPUPlanarReflectionPass.ts";
import { WebGPUPlanarReflectionDrawResources } from "../../../src/backends/webgpu/WebGPUPlanarReflectionDrawResources.ts";
import { WebGPUEnvironmentResources } from "../../../src/backends/webgpu/WebGPUEnvironmentResources.ts";
import { WebGPUPipelineCache } from "../../../src/backends/webgpu/WebGPUPipelineCache.ts";
import { WebGPUObjectIdentity } from "../../../src/backends/webgpu/WebGPUObjectIdentity.ts";
import { TextureFormat } from "../../../src/core/TextureFormat.ts";
import {
	Logger
} from "../../../src/foundation/Logger.ts";
import { createBaselineFramePacketSet } from "../../../src/pipeline/FramePackets.ts";
import { createResolvedPostProcess } from "../../helpers/postprocess.mjs";
import {
	WebGPUFrameExecutor,
	createMSAAContext,
	getFrameGraphDebugState,
} from "../../helpers/webgpu_frame_executor_resilience.mjs";
import {
	WEBGPU_MODEL_BINDING_SHADER_UNIFORMS
} from "../../../src/backends/webgpu/constants.ts";
import {
	createWebGPUComputeFacade
} from "../../../src/backends/webgpu/ComputeFacade.ts";


import {
	FakeWebGPUBackend as FakeBackend,
} from "../../helpers/fakes.mjs";
import {
	createFrame,
	createFrameContext,
	createFrameContextWithFeatures,
	createMainFrameOptions,
	createModel,
	createPacket
} from "../../helpers/webgpu-bridge.mjs";
const previousGPUShaderStage = globalThis.GPUShaderStage;
globalThis.GPUShaderStage = {
	...(previousGPUShaderStage ?? {}),
	VERTEX: previousGPUShaderStage?.VERTEX ?? 1,
	FRAGMENT: previousGPUShaderStage?.FRAGMENT ?? 2,
	COMPUTE: previousGPUShaderStage?.COMPUTE ?? 4,
};
ShaderSource.configure({});
Logger.reset();

function testWebGPUFrameServiceConstructionDoesNotCompilePipelines() {
	const backend = new FakeBackend();
	const owner = new WebGPURenderResources(
		backend,
		createWebGPUComputeFacade(backend),
	);
	try {
		assert.equal(backend.shaderModules.length, 0);
		assert.equal(backend.pipelines.length, 0);
	} finally {
		owner.destroy();
	}
}

async function testWebGPUBlendMaterialsUseTransparentPipelineState() {
	const backend = new FakeBackend();
	const material = new PBRMaterial({
		albedo: { r: 255, g: 255, b: 255 },
		opacity: 0.6,
	});
	material.alphaMode = AlphaMode.Blend;
	const model = createModel([material]);
	const packet = createPacket(model);
	const frame = createFrame(packet);
	frame.opaquePackets = [];
	frame.transparentPackets = [packet];
	const resources = new WebGPURenderResources(backend, createWebGPUComputeFacade(backend));

	const frameResources = resources.prepareFrame(
		createFrameContextWithFeatures(
			frame,
			{
				enableGamma: true,
				enableShadows: true,
			},
			{
				sh: false,
				shadows: true,
				reflection: false,
				environment: false,
				ssao: false,
				taa: false,
				ssr: false,
				volumetric: false,
				fog: false,
				motionBlur: false,
				dof: false,
				bloom: false,
				clusteredLighting: true,
			}
		),
		createMainFrameOptions()
	);

	const draw = await resources.getDrawResources(packet, frameResources, {
		sampleCount: 1,
	});
	assert.ok(draw && draw.length > 0);
	const pipelineDesc = draw[0].pipeline.desc;
	assert.equal(pipelineDesc.depthStencil.depthWriteEnabled, false);
	assert.equal(pipelineDesc.fragment.targets.length, 5);
	assert.equal(
		pipelineDesc.fragment.targets[0].blend?.color?.srcFactor,
		"src-alpha"
	);
	assert.equal(
		pipelineDesc.fragment.targets[0].blend?.color?.dstFactor,
		"one-minus-src-alpha"
	);
	assert.equal(pipelineDesc.fragment.targets[1].writeMask, 0);
	assert.equal(pipelineDesc.fragment.targets[2].writeMask, 0);
	assert.equal(pipelineDesc.fragment.targets[3].writeMask, 0);
	assert.equal(
		pipelineDesc.fragment.targets[4].blend?.alpha?.dstFactor,
		"one-minus-src-alpha"
	);
}

async function testWebGPUTransmissionMaterialsUseTransparentPipelineState() {
	const backend = new FakeBackend();
	const material = new PBRMaterial({
		albedo: { r: 255, g: 255, b: 255 },
		roughness: 0.05,
		metalness: 0,
		transmissionFactor: 1,
		ior: 1.52,
	});
	const model = createModel([material]);
	const packet = createPacket(model);
	const frame = createFrame(packet);
	frame.opaquePackets = [];
	frame.transparentPackets = [packet];
	const resources = new WebGPURenderResources(backend, createWebGPUComputeFacade(backend));

	const frameResources = resources.prepareFrame(
		createFrameContextWithFeatures(
			frame,
			{
				enableGamma: true,
				enableShadows: true,
			},
			{
				sh: false,
				shadows: true,
				reflection: false,
				environment: false,
				ssao: false,
				taa: false,
				ssr: false,
				volumetric: false,
				fog: false,
				motionBlur: false,
				dof: false,
				bloom: false,
				clusteredLighting: true,
			}
		),
		createMainFrameOptions()
	);

	const draw = await resources.getDrawResources(packet, frameResources, {
		sampleCount: 1,
	});
	assert.ok(draw && draw.length > 0);
	const pipelineDesc = draw[0].pipeline.desc;
	assert.equal(pipelineDesc.depthStencil.depthWriteEnabled, false);
	assert.equal(pipelineDesc.fragment.targets.length, 5);
	assert.equal(
		pipelineDesc.fragment.targets[0].blend?.color?.srcFactor,
		"src-alpha"
	);
	assert.equal(
		pipelineDesc.fragment.targets[0].blend?.color?.dstFactor,
		"one-minus-src-alpha"
	);
	assert.equal(
		pipelineDesc.fragment.targets[4].blend?.color?.srcFactor,
		"src-alpha"
	);
	assert.equal(
		pipelineDesc.fragment.targets[4].blend?.color?.dstFactor,
		"one-minus-src-alpha"
	);
}

async function testWebGPUEarlyZPrepassOpaquePipelineHasDepthOnlyState() {
	const backend = new FakeBackend();
	const model = createModel([new PBRMaterial()]);
	const packet = createPacket(model);
	const frame = createFrame(packet);
	const resources = new WebGPURenderResources(backend, createWebGPUComputeFacade(backend));

	const frameResources = resources.prepareFrame(
		createFrameContextWithFeatures(
			frame,
			{
				enableGamma: true,
				enableShadows: true,
			},
			{
				sh: false,
				shadows: true,
				reflection: false,
				environment: false,
				ssao: false,
				taa: false,
				ssr: false,
				volumetric: false,
				fog: false,
				motionBlur: false,
				dof: false,
				bloom: false,
				clusteredLighting: true,
			}
		),
		createMainFrameOptions()
	);

	const draws = await Promise.all(Array.from({ length: 32 }, () =>
		resources.getDrawResources(packet, frameResources, {
			drawMode: "early-z-prepass",
			sampleCount: 1,
		})));
	const draw = draws[0];
	assert.ok(draw && draw.length > 0);
	assert.ok(draws.every((candidate) => candidate?.[0].pipeline === draw[0].pipeline));
	assert.equal(
		backend.pipelines.filter((candidate) =>
			candidate.label?.startsWith("WebGPUSceneEarlyZPipeline_"),
		).length,
		1,
	);
	const pipelineDesc = draw[0].pipeline.desc;
	assert.equal(pipelineDesc.layout.desc.bindGroupLayouts.length, 3);
	assert.equal(typeof pipelineDesc.fragment, "undefined");
	assert.equal(pipelineDesc.depthStencil.depthWriteEnabled, true);
	assert.equal(pipelineDesc.depthStencil.depthCompare, "less");
}

async function testWebGPUEarlyZPrepassMaskPipelineUsesMaskDepthFragment() {
	const backend = new FakeBackend();
	const material = new PBRMaterial();
	material.alphaMode = AlphaMode.Mask;
	const model = createModel([material]);
	const packet = createPacket(model);
	const frame = createFrame(packet);
	const resources = new WebGPURenderResources(backend, createWebGPUComputeFacade(backend));

	const frameResources = resources.prepareFrame(
		createFrameContextWithFeatures(
			frame,
			{
				enableGamma: true,
				enableShadows: true,
			},
			{
				sh: false,
				shadows: true,
				reflection: false,
				environment: false,
				ssao: false,
				taa: false,
				ssr: false,
				volumetric: false,
				fog: false,
				motionBlur: false,
				dof: false,
				bloom: false,
				clusteredLighting: true,
			}
		),
		createMainFrameOptions()
	);

	const draw = await resources.getDrawResources(packet, frameResources, {
		drawMode: "early-z-prepass",
		sampleCount: 1,
	});
	assert.ok(draw && draw.length > 0);
	const pipelineDesc = draw[0].pipeline.desc;
	assert.equal(pipelineDesc.layout.desc.bindGroupLayouts.length, 3);
	assert.equal(pipelineDesc.fragment.entryPoint, "fsMainDepthMask");
	assert.equal(pipelineDesc.fragment.targets.length, 0);
	assert.equal(pipelineDesc.depthStencil.depthWriteEnabled, true);
	assert.equal(pipelineDesc.depthStencil.depthCompare, "less");
}

async function testWebGPUEarlyZColorPipelineUsesReadOnlyDepthState() {
	const backend = new FakeBackend();
	const model = createModel([new PBRMaterial()]);
	const packet = createPacket(model);
	const frame = createFrame(packet);
	const resources = new WebGPURenderResources(backend, createWebGPUComputeFacade(backend));

	const frameResources = resources.prepareFrame(
		createFrameContextWithFeatures(
			frame,
			{
				enableGamma: true,
				enableShadows: true,
			},
			{
				sh: false,
				shadows: true,
				reflection: false,
				environment: false,
				ssao: false,
				taa: false,
				ssr: false,
				volumetric: false,
				fog: false,
				motionBlur: false,
				dof: false,
				bloom: false,
				clusteredLighting: true,
			}
		),
		createMainFrameOptions()
	);

	const draw = await resources.getDrawResources(packet, frameResources, {
		drawMode: "early-z-color",
		sampleCount: 1,
	});
	assert.ok(draw && draw.length > 0);
	const pipelineDesc = draw[0].pipeline.desc;
	assert.equal(pipelineDesc.depthStencil.depthWriteEnabled, false);
	assert.equal(pipelineDesc.depthStencil.depthCompare, "equal");
}

async function testOpaqueEqualDepthWinnerMatchesWithAndWithoutPrepass() {
	for (const mode of ["single", "mrt", "color"]) {
		for (const alphaMode of [AlphaMode.Opaque, AlphaMode.Mask]) {
			const backend = new FakeBackend();
			const material = new PBRMaterial({ alphaMode });
			const packet = createPacket(createModel([material]));
			const owner = new WebGPURenderResources(
				backend, createWebGPUComputeFacade(backend),
			);
			owner.beginFrameResourceLifecycle();
			try {
				const prepared = owner.prepareFrame(
					createFrameContext(createFrame(packet), resolveFeatureState({}, {}, "webgpu")),
					createMainFrameOptions({ sceneTargetMode: mode }),
				);
				const state = async (drawMode) => {
					const draws = await owner.getDrawResources(packet, prepared, {
						sceneTargetMode: mode, sampleCount: 1, drawMode,
					});
					assert.ok(draws?.length);
					return draws[0].pipeline.desc.depthStencil;
				};
				const normal = await state("default");
				const depthOnly = await state("early-z-prepass");
				const prepassed = await state("early-z-color");
				const compare = (incoming, stored, operation) => {
					switch (operation) {
						case "less": return incoming < stored;
						case "less-equal": return incoming <= stored;
						case "equal": return incoming === stored;
						default: throw new Error(`Unexpected depth comparison: ${operation}`);
					}
				};
				const renderSample = (depths, participates) => {
					let depth = 1;
					let winner = -1;
					for (let index = 0; index < depths.length; index++) {
						if (participates[index] && compare(depths[index], depth, depthOnly.depthCompare)) {
							if (depthOnly.depthWriteEnabled) depth = depths[index];
						}
					}
					for (let index = 0; index < depths.length; index++) {
						const draw = participates[index] ? prepassed : normal;
						if (compare(depths[index], depth, draw.depthCompare)) {
							winner = index;
							if (draw.depthWriteEnabled) depth = depths[index];
						}
					}
					return { depth, winner };
				};
				for (const [depths, expected] of [
					[[0.5, 0.5], { depth: 0.5, winner: 1 }],
					[[0.25, 0.75], { depth: 0.25, winner: 0 }],
					[[0.75, 0.25], { depth: 0.25, winner: 1 }],
					[[1, 1], { depth: 1, winner: 1 }],
				]) {
					for (const participates of [[false, false], [true, true], [true, false], [false, true]]) {
						assert.deepEqual(renderSample(depths, participates), expected,
							`${mode}/${alphaMode}: prepass participation must preserve sample visibility`);
					}
				}
			} finally {
				owner.destroy();
			}
		}
	}
}

async function testWebGPUEarlyZShaderMaterialDepthContract() {
	const backend = new FakeBackend();
	const shaderMaterial = new ShaderMaterial({
		name: "EarlyZShaderMask",
		alphaMode: AlphaMode.Mask,
		vertexEntryPoint: "customVs",
		depthFragmentEntryPoint: "customDepth",
		depthFragmentCode: /* wgsl */ `
@fragment
fn customDepth() {
}
`,
		chunks: [
			{
				backend: "webgpu",
				language: "wgsl",
				stage: "vertex",
				code: /* wgsl */ `
@vertex
fn customVs(@location(0) position: vec3<f32>) -> @builtin(position) vec4<f32> {
	return vec4<f32>(position, 1.0);
}
`,
			},
		],
	});
	const supportedModel = createModel([shaderMaterial]);
	const supportedPacket = createPacket(supportedModel);
	const frame = createFrame(supportedPacket);
	const resources = new WebGPURenderResources(backend, createWebGPUComputeFacade(backend));

	const frameResources = resources.prepareFrame(
		createFrameContextWithFeatures(
			frame,
			{
				enableGamma: true,
				enableShadows: true,
			},
			{
				sh: false,
				shadows: true,
				reflection: false,
				environment: false,
				ssao: false,
				taa: false,
				ssr: false,
				volumetric: false,
				fog: false,
				motionBlur: false,
				dof: false,
				bloom: false,
				clusteredLighting: true,
			}
		),
		createMainFrameOptions()
	);

	const supportedDraw = await resources.getDrawResources(
		supportedPacket,
		frameResources,
		{
			drawMode: "early-z-prepass",
			sampleCount: 1,
		}
	);
	assert.ok(supportedDraw && supportedDraw.length > 0);
	assert.equal(
		supportedDraw[0].pipeline.desc.fragment.entryPoint,
		"customDepth"
	);

	const missingContractMaterial = new ShaderMaterial({
		name: "EarlyZShaderMaskMissingDepth",
		alphaMode: AlphaMode.Mask,
		vertexEntryPoint: "customVs",
		chunks: [
			{
				backend: "webgpu",
				language: "wgsl",
				stage: "vertex",
				code: /* wgsl */ `
@vertex
fn customVs(@location(0) position: vec3<f32>) -> @builtin(position) vec4<f32> {
	return vec4<f32>(position, 1.0);
}
`,
			},
		],
	});
	const unsupportedModel = createModel([missingContractMaterial]);
	const unsupportedPacket = createPacket(unsupportedModel);
	const unsupportedDraw = await resources.getDrawResources(
		unsupportedPacket,
		frameResources,
		{
			drawMode: "early-z-prepass",
			sampleCount: 1,
		}
	);
	assert.equal(unsupportedDraw, null);
}

async function testWebGPUShaderMaterialDepthWriteFalseSkipsDepthPrepass() {
	const backend = new FakeBackend();
	const shaderMaterial = new ShaderMaterial({
		name: "DepthReadShader",
		depthWrite: false,
		vertexEntryPoint: "customVs",
		fragmentSingleEntryPoint: "customFs",
		chunks: [
			{
				backend: "webgpu",
				language: "wgsl",
				stage: "vertex",
				code: /* wgsl */ `
@vertex
fn customVs(@location(0) position: vec3<f32>) -> @builtin(position) vec4<f32> {
	return vec4<f32>(position, 1.0);
}
`,
			},
			{
				backend: "webgpu",
				language: "wgsl",
				stage: "fragment",
				mode: "single",
				code: /* wgsl */ `
@fragment
fn customFs() -> @location(0) vec4<f32> {
	return vec4<f32>(1.0, 0.0, 0.0, 1.0);
}
`,
			},
		],
	});
	const model = createModel([shaderMaterial]);
	const packet = createPacket(model);
	const frame = createFrame(packet);
	const resources = new WebGPURenderResources(backend, createWebGPUComputeFacade(backend));

	const frameResources = resources.prepareFrame(
		createFrameContextWithFeatures(
			frame,
			{
				enableGamma: true,
				enableShadows: true,
			},
			{
				sh: false,
				shadows: true,
				reflection: false,
				environment: false,
				ssao: false,
				taa: false,
				ssr: false,
				volumetric: false,
				fog: false,
				motionBlur: false,
				dof: false,
				bloom: false,
				clusteredLighting: true,
			}
		),
		createMainFrameOptions()
	);

	const prepassDraw = await resources.getDrawResources(packet, frameResources, {
		sceneTargetMode: "single",
		drawMode: "early-z-prepass",
		sampleCount: 1,
	});
	assert.equal(prepassDraw, null);

	const draw = await resources.getDrawResources(packet, frameResources, {
		sceneTargetMode: "single",
		sampleCount: 1,
	});
	assert.ok(draw && draw.length > 0);
	const pipelineDesc = draw[0].pipeline.desc;
	assert.equal(pipelineDesc.depthStencil.depthWriteEnabled, false);
	assert.equal(pipelineDesc.depthStencil.depthCompare, "less-equal");

	const earlyZColorDraw = await resources.getDrawResources(
		packet,
		frameResources,
		{
			sceneTargetMode: "single",
			drawMode: "early-z-color",
			sampleCount: 1,
		}
	);
	assert.ok(earlyZColorDraw && earlyZColorDraw.length > 0);
	const earlyZColorPipelineDesc = earlyZColorDraw[0].pipeline.desc;
	assert.equal(earlyZColorPipelineDesc.depthStencil.depthWriteEnabled, false);
	assert.equal(earlyZColorPipelineDesc.depthStencil.depthCompare, "less-equal");
}

async function testWebGPUShaderMaterialCustomUniformBufferBinding() {
	const backend = new FakeBackend();
	const shaderMaterial = new ShaderMaterial({
		name: "CustomUniformShader",
		vertexEntryPoint: "customVs",
		fragmentSingleEntryPoint: "customFs",
		uniformBindings: [
			{ name: "time", type: "f32", value: 1 },
		],
		chunks: [
			{
				backend: "webgpu",
				language: "wgsl",
				stage: "vertex",
				code: /* wgsl */ `
@vertex
fn customVs(@location(0) position: vec3<f32>) -> @builtin(position) vec4<f32> {
	return vec4<f32>(position, 1.0);
}
`,
			},
			{
				backend: "webgpu",
				language: "wgsl",
				stage: "fragment",
				mode: "single",
				code: /* wgsl */ `
@fragment
fn customFs() -> @location(0) vec4<f32> {
	return vec4<f32>(1.0, 0.0, 0.0, 1.0);
}
`,
			},
		],
	});
	const model = createModel([shaderMaterial]);
	const packet = createPacket(model);
	const frame = createFrame(packet);
	const resources = new WebGPURenderResources(backend, createWebGPUComputeFacade(backend));

	const frameResources = resources.prepareFrame(
		createFrameContextWithFeatures(
			frame,
			{
				enableGamma: true,
				enableShadows: true,
			},
			{
				sh: false,
				shadows: true,
				reflection: false,
				environment: false,
				ssao: false,
				taa: false,
				ssr: false,
				volumetric: false,
				fog: false,
				motionBlur: false,
				dof: false,
				bloom: false,
				clusteredLighting: true,
			}
		),
		createMainFrameOptions()
	);

	const firstDraw = await resources.getDrawResources(packet, frameResources, {
		sampleCount: 1,
	});
	assert.ok(firstDraw && firstDraw.length > 0);
	const firstUniformEntry = firstDraw[0].bindings[1].group.desc.entries.find(
		(entry) => entry.binding === WEBGPU_MODEL_BINDING_SHADER_UNIFORMS
	);
	assert.ok(firstUniformEntry);
	assert.ok(
		String(firstUniformEntry.resource.label).startsWith(
			"ShaderMaterialUniform_"
		)
	);
	assert.deepEqual(firstUniformEntry.resource.lastWrite.slice(0, 4), [
		0,
		0,
		128,
		63,
	]);

	const firstResource = firstUniformEntry.resource;
	shaderMaterial.setUniform("time", 2);
	const secondDraw = await resources.getDrawResources(packet, frameResources, {
		sampleCount: 1,
	});
	const secondUniformEntry = secondDraw[0].bindings[1].group.desc.entries.find(
		(entry) => entry.binding === WEBGPU_MODEL_BINDING_SHADER_UNIFORMS
	);
	assert.notStrictEqual(secondUniformEntry.resource, firstResource);
	assert.deepEqual(firstResource.lastWrite.slice(0, 4), [0, 0, 128, 63],
		"a new material snapshot does not overwrite an already prepared uniform buffer");
	assert.deepEqual(secondUniformEntry.resource.lastWrite.slice(0, 4), [
		0,
		0,
		0,
		64,
	]);

	shaderMaterial.setUniformBinding({
		name: "transform",
		type: "mat4x4f",
		value: Matrix4.identity(),
	});
	const thirdDraw = await resources.getDrawResources(packet, frameResources, {
		sampleCount: 1,
	});
	const thirdUniformEntry = thirdDraw[0].bindings[1].group.desc.entries.find(
		(entry) => entry.binding === WEBGPU_MODEL_BINDING_SHADER_UNIFORMS
	);
	assert.notStrictEqual(thirdUniformEntry.resource, firstResource);
	assert.ok(thirdUniformEntry.resource.size > firstResource.size);
}

async function testWebGPUOITTransparentPipelineUsesDualTargets() {
	const backend = new FakeBackend();
	const material = new PBRMaterial({
		albedo: { r: 255, g: 255, b: 255 },
		opacity: 0.6,
	});
	material.alphaMode = AlphaMode.Blend;
	const model = createModel([material]);
	const packet = createPacket(model);
	const frame = createFrame(packet);
	frame.opaquePackets = [];
	frame.transparentPackets = [packet];
	const resources = new WebGPURenderResources(backend, createWebGPUComputeFacade(backend));

	const frameResources = resources.prepareFrame(
		createFrameContextWithFeatures(
			frame,
			{
				enableGamma: true,
				enableShadows: true,
				enableOIT: true,
			},
			{
				sh: false,
				shadows: true,
				reflection: false,
				environment: false,
				oit: true,
				ssao: false,
				taa: false,
				ssr: false,
				volumetric: false,
				fog: false,
				motionBlur: false,
				dof: false,
				bloom: false,
				clusteredLighting: true,
			}
		),
		createMainFrameOptions()
	);

	const draw = await resources.getDrawResources(packet, frameResources, {
		transparentPipelineMode: "oit",
		sampleCount: 1,
	});
	assert.ok(draw && draw.length > 0);
	const pipelineDesc = draw[0].pipeline.desc;
	assert.equal(pipelineDesc.depthStencil.depthWriteEnabled, false);
	assert.equal(pipelineDesc.fragment.entryPoint, "fsMainOITPBR");
	assert.equal(pipelineDesc.fragment.targets.length, 2);
	assert.equal(pipelineDesc.fragment.targets[0].format, "rgba16float");
	assert.equal(pipelineDesc.fragment.targets[1].format, "r8unorm");
	assert.equal(
		pipelineDesc.fragment.targets[0].blend?.color?.srcFactor,
		"one"
	);
	assert.equal(
		pipelineDesc.fragment.targets[0].blend?.color?.dstFactor,
		"one"
	);
	assert.equal(
		pipelineDesc.fragment.targets[1].blend?.color?.srcFactor,
		"zero"
	);
	assert.equal(
		pipelineDesc.fragment.targets[1].blend?.color?.dstFactor,
		"one-minus-src"
	);
}

async function testWebGPUOITTransmissionMaterialsStayLegacyPipeline() {
	const backend = new FakeBackend();
	const material = new PBRMaterial({
		albedo: { r: 255, g: 255, b: 255 },
		roughness: 0.05,
		metalness: 0,
		transmissionFactor: 1,
		ior: 1.52,
	});
	const model = createModel([material]);
	const packet = createPacket(model);
	const frame = createFrame(packet);
	frame.opaquePackets = [];
	frame.transparentPackets = [packet];
	const resources = new WebGPURenderResources(backend, createWebGPUComputeFacade(backend));

	const frameResources = resources.prepareFrame(
		createFrameContextWithFeatures(
			frame,
			{
				enableGamma: true,
				enableShadows: true,
				enableOIT: true,
			},
			{
				sh: false,
				shadows: true,
				reflection: false,
				environment: false,
				oit: true,
				ssao: false,
				taa: false,
				ssr: false,
				volumetric: false,
				fog: false,
				motionBlur: false,
				dof: false,
				bloom: false,
				clusteredLighting: true,
			}
		),
		createMainFrameOptions()
	);

	const draw = await resources.getDrawResources(packet, frameResources, {
		transparentPipelineMode: "transmission",
		sampleCount: 1,
	});
	assert.ok(draw && draw.length > 0);
	const pipelineDesc = draw[0].pipeline.desc;
	assert.equal(pipelineDesc.fragment.entryPoint, "fsMainPBR");
	assert.equal(pipelineDesc.fragment.targets.length, 5);
	assert.equal(
		pipelineDesc.fragment.targets[0].blend?.color?.srcFactor,
		"src-alpha"
	);
	assert.equal(
		pipelineDesc.fragment.targets[0].blend?.color?.dstFactor,
		"one-minus-src-alpha"
	);
}

async function testPlanarCompositeUsesReflectionOwnedPipelineAndSharedSnapshot() {
	const backend = new FakeBackend();
	const material = new PBRMaterial();
	const packet = createPacket(createModel([material]));
	const frame = createFrame(packet);
	frame.reflectivePackets = [packet];
	const owner = new WebGPURenderResources(
		backend,
		createWebGPUComputeFacade(backend),
	);
	const context = createFrameContextWithFeatures(
			frame,
			{
				enableGamma: true,
				enableShadows: false,
				enableReflection: true,
			},
			{
				sh: false,
				shadows: false,
				reflection: true,
				environment: false,
				ssao: false,
				taa: false,
				ssr: false,
				volumetric: false,
				fog: false,
				motionBlur: false,
				dof: false,
				bloom: false,
				clusteredLighting: true,
			},
		);
	const frameResources = owner.prepareFrame(
		context,
		createMainFrameOptions(),
	);
	const reflection = owner.createPlanarReflectionDrawResources();
	const reflectionPass = new WebGPUPlanarReflectionPass(
		backend,
		owner,
		reflection,
	);
	try {
		const first = await reflection.getDrawResources(packet, frameResources, {
			sceneTargetMode: "mrt",
			drawMode: "planar-reflection-composite",
			sampleCount: 1,
		});
		const second = await reflection.getDrawResources(packet, frameResources, {
			sceneTargetMode: "mrt",
			drawMode: "planar-reflection-composite",
			sampleCount: 1,
		});
		assert.ok(first?.[0].pipeline.label.startsWith(
			"WebGPUPlanarReflectionCompositePipeline_",
		));
		assert.equal(second?.[0].pipeline, first[0].pipeline);
		assert.deepEqual(owner.getDebugStats().materialSnapshots, {
			frameHits: 1,
			frameResolves: 1,
		});
		assert.ok(
			![...owner._scenePipelines._pipelineCache.keys()].some((key) =>
				key.includes("planar-reflection-composite"),
			),
		);
		const warmup = await reflectionPass.warmup({
			context,
			framePackets: createBaselineFramePacketSet(context),
			sampleCount: 4,
			yieldIfNeeded: async () => {},
		});
		assert.equal(warmup.phase, "webgpu-reflection");
		assert.ok(warmup.compiled > 0);
		assert.ok(backend.pipelines.some((pipeline) =>
			pipeline.label?.startsWith("WebGPUPlanarReflectionCompositePipeline_") &&
			pipeline.desc.sampleCount === 4,
		));
		const createPipeline = backend.createPipeline.bind(backend);
		backend.createPipeline = async (desc) => {
			if (
				desc.label?.startsWith("WebGPUPlanarReflectionCompositePipeline_") &&
				desc.sampleCount === 8
			) throw new Error("reflection warmup compile failure");
			return createPipeline(desc);
		};
		const failedWarmup = await reflectionPass.warmup({
			context,
			framePackets: createBaselineFramePacketSet(context),
			sampleCount: 8,
			yieldIfNeeded: async () => {},
		});
		assert.equal(failedWarmup.failed, 1);
		assert.match(failedWarmup.errors[0].message, /reflection warmup compile failure/);
	} finally {
		reflectionPass.destroy();
		owner.destroy();
	}
}

async function testFeatureResourceWarmupReportsCompilationFailures() {
	const backend = new FakeBackend();
	backend.createPipeline = async () => {
		throw new Error("feature warmup compile failure");
	};
	const environment = new WebGPUEnvironmentResources(backend, {
		environmentPipelineLayout: {},
	});
	try {
		const environmentPhase = await environment.warmup({
			modes: ["single"],
			sampleCount: 1,
			yieldIfNeeded: async () => {},
		});
		assert.equal(environmentPhase.failed, 1);
		assert.match(environmentPhase.errors[0].message, /feature warmup compile failure/);
	} finally {
		environment.destroy();
	}
}

async function testFeatureOwnedWarmupCompilesForwardSceneVariants() {
	const backend = new FakeBackend();
	const packet = createPacket(createModel([new PBRMaterial({ clearcoat: 0.5 })]));
	const frame = createFrame(packet);
	const context = createFrameContextWithFeatures(
		frame,
		{
			enableGamma: true,
			enableShadows: false,
		},
		{
			sh: false,
			shadows: false,
			reflection: false,
			environment: false,
			ssao: false,
			taa: false,
			ssr: false,
			volumetric: false,
			fog: false,
			motionBlur: false,
			dof: false,
			bloom: false,
			clusteredLighting: true,
		},
	);
	const owner = new WebGPURenderResources(
		backend,
		createWebGPUComputeFacade(backend),
	);
	try {
		const phases = await owner.warmup(
			context,
			{
				materials: [packet.material],
				shaderMaterials: [],
				enableShadows: false,
				enableParticles: false,
				postProcessPasses: [],
				postProcessDescriptors: [],
				sceneTargetMode: "single",
			},
			{},
			createBaselineFramePacketSet(context),
			{
				enableEarlyZPrepass: true,
				sampleCount: 1,
			},
		);
		assert.ok(phases.some((phase) => phase.phase === "webgpu-scene"));
		assert.ok(backend.pipelines.some((pipeline) =>
			pipeline.label?.startsWith("WebGPUSceneEarlyZPipeline_"),
		));
		assert.ok(backend.renderPipelines.some((pipeline) =>
			pipeline.desc.fragment?.entryPoint === "fsMainSinglePBR" &&
			pipeline.desc.fragment.constants?.PBR_FEATURE_MASK === (1 << 5)),
		"Warmup must compile the forward variant used by the coated material");
	} finally {
		owner.destroy();
	}
}

async function testSceneWarmupReusesForwardPipelines() {
	for (const mode of ["single", "color", "mrt"]) {
		for (const custom of [false, true]) {
			const material = custom ? createCustomSceneMaterial() : new PBRMaterial();
			const { backend, owner, packet, prepared } = createStaticPreparationFixture(material);
			try {
				const phase = await owner._sceneDraws.warmup({
					packets: [packet], frameResources: prepared, sceneTargetMode: mode,
					sampleCount: 1, enableEarlyZPrepass: true, yieldIfNeeded: async () => {},
				});
				assert.equal(phase.failed, 0);
				assert.ok(phase.compiled > 0);
				const pipelineCount = backend.renderPipelines.length;
				const draws = await owner.getDrawResources(packet, prepared, {
					sceneTargetMode: mode, sampleCount: 1,
				});
				assert.ok(draws?.length > 0);
				assert.equal(backend.renderPipelines.length, pipelineCount,
					"First scene draw must reuse the warmed forward pipeline");
			} finally {
				owner.destroy();
			}
		}
	}
}

async function testSceneWarmupPreservesCompilerDiagnostics() {
	const { backend, owner, packet, prepared } = createStaticPreparationFixture();
	const compileError = new ShaderCompileError({
		backend: "webgpu", language: "wgsl", stage: "fragment", sourceKind: "builtin-scene",
		label: "invalid-scene", code: "@fragment fn invalid() {}",
		messages: [{ type: "error", message: "invalid scene output", line: 1, column: 14 }],
	});
	backend.createPipeline = async () => { throw compileError; };
	try {
		const phase = await owner._sceneDraws.warmup({
			packets: [packet], frameResources: prepared, sceneTargetMode: "mrt",
			sampleCount: 1, enableEarlyZPrepass: false, yieldIfNeeded: async () => {},
		});
		assert.equal(phase.failed, 1);
		assert.strictEqual(phase.errors[0], compileError,
			"Warmup reports must retain compiler diagnostics and source locations");
	} finally {
		owner.destroy();
	}
}

async function testComposedWarmupReusesActualSceneConfiguration() {
	for (const scenario of [
		{ name: "bloom", passes: { bloom: { enabled: true } }, mode: "color" },
		{ name: "MSAA without postprocess", samples: 4, mode: "color" },
		{ name: "SSAO", passes: { ssao: { enabled: true } }, mode: "mrt" },
		{ name: "transmission", transmission: true, mode: "color" },
		{ name: "refraction", passes: { ssrefraction: { enabled: true } },
			transmission: true, capture: true, mode: "mrt" },
		{ name: "refraction with MSAA", passes: { ssrefraction: { enabled: true } },
			transmission: true, samples: 4, mode: "mrt" },
		{ name: "occlusion", occlusion: true, mode: "mrt" },
		{ name: "limited MRT", passes: { ssao: { enabled: true } },
			maxColorAttachments: 4, samples: 4, effectiveSamples: 1, mode: "single" },
	]) {
		const backend = new FakeBackend();
		if (scenario.maxColorAttachments) {
			backend.device.limits.maxColorAttachments = scenario.maxColorAttachments;
		}
		backend.computeFacade = createWebGPUComputeFacade(backend);
		const owner = new WebGPURenderResources(backend, backend.computeFacade);
		const packet = createPacket(createModel([new PBRMaterial()]));
		const frame = createFrame(packet);
		const context = createFrameContext(frame,
			resolveFeatureState({}, {}, "webgpu"), {
				width: 4, height: 4,
				postProcess: createResolvedPostProcess(scenario.passes ?? {}, "webgpu"),
			});
		if (scenario.transmission) {
			frame.transparentPackets.push(createPacket(createModel([
				new PBRMaterial({ transmissionFactor: 1, thicknessFactor: 0.5 }),
			])));
		}
		if (scenario.occlusion) {
			context.features.enableOcclusionCulling = true;
			frame.occlusion = {
				enabled: true,
				sourceFrameIndex: 0,
				candidates: [{
					packetId: packet.submission.id,
					packet,
					screenRect: { x: 0, y: 0, width: 4, height: 4 },
					worldBounds: packet.submission.worldBounds,
					nearDepth: 0.5,
					farDepth: 1,
					screenAreaPx: 16,
					signatureA: 11,
					signatureB: 17,
					eligible: true,
				}],
				culledPacketIds: [],
				visibleCandidateCount: 1,
				eligibleCandidateCount: 1,
			};
		}
		const sampleCount = scenario.samples ?? 1;
		const executor = new WebGPUFrameExecutor(backend, owner, createMSAAContext(sampleCount));
		let warmupRequest;
		const warmup = owner.warmup.bind(owner);
		owner.warmup = async (...args) => {
			warmupRequest = args[4];
			return warmup(...args);
		};
		const scenePipelines = () => backend.renderPipelines.filter((pipeline) =>
			pipeline.label?.startsWith("WebGPUScenePipeline_") ||
			pipeline.label?.startsWith("WebGPUSceneEarlyZPipeline_"));
		try {
			const report = await executor.frameRuntime.warmup(context,
				{ includeParticles: false }, sampleCount);
			assert.equal(report.failed, 0, `${scenario.name}: warmup must succeed`);
			const warmed = scenePipelines();
			assert.ok(warmed.length > 0);
			const capturePipelines = warmed.filter((pipeline) =>
				pipeline.desc.fragment?.entryPoint === "fsMainTransmissionCapturePBR");
			assert.equal(capturePipelines.length, scenario.capture ? 1 : 0, scenario.name);
			if (scenario.capture) {
				const capture = capturePipelines[0];
				assert.equal(capture.desc.fragment.constants.PBR_FEATURE_MASK, (1 << 9) | (1 << 10));
				assert.equal(capture.desc.sampleCount, 1);
			}
			await executor.beginFrame(context);
			const targetState = getFrameGraphDebugState(executor).targetManager;
			assert.equal(targetState.sceneTargetMode, scenario.mode, scenario.name);
			assert.equal(targetState.sampleCount,
				scenario.effectiveSamples ?? sampleCount, scenario.name);
			await executor.executePass(
				{ stage: "main-opaque", executor: "backend", enabled: true }, context,
			);
			if (scenario.capture) {
				await executor.executePass(
					{ stage: "main-transparent", executor: "backend", enabled: true }, context,
				);
				assert.ok(backend.recordedRenderPasses.some((pass) =>
					pass.label === "WebGPUTransmissionCapture"));
				assert.ok(backend.commandEncoders.at(-1).calls.some(([method, pipeline]) =>
					method === "setPipeline" && pipeline === capturePipelines[0]),
				"First capture draw must bind the warmed pipeline");
			}
			const compiledAfterWarmup = scenePipelines().slice(warmed.length).map((pipeline) => ({
				entryPoint: pipeline.desc.fragment?.entryPoint,
				targetCount: pipeline.desc.fragment?.targets.length ?? 0,
				sampleCount: pipeline.desc.sampleCount,
			}));
			assert.deepEqual(compiledAfterWarmup, [],
				`${scenario.name}: actual scene draws must reuse warmed pipelines`);
			assert.equal(warmupRequest.sceneTargetMode, targetState.sceneTargetMode);
			assert.equal(warmupRequest.sampleCount, targetState.sampleCount);
		} finally {
			executor.destroy();
			owner.destroy();
		}
	}
}

async function testMirroredTriangleDraws() {
	const { owner, packet, prepared } = createStaticPreparationFixture();
	const composite = owner.createPlanarReflectionDrawResources();
	try {
		for (const [drawMode, ordinary, reflected] of [
			["default", "ccw", "cw"], ["early-z-prepass", "ccw", "cw"],
			["reflection-capture", "cw", "ccw"], ["planar-reflection-composite", "ccw", "cw"],
		]) {
			const provider = drawMode === "planar-reflection-composite" ? composite : owner;
			const options = { drawMode, sampleCount: 1 };
			for (const [scaleX, expected] of [[1, ordinary], [-1, reflected], [1, ordinary]]) {
				packet.submission.instance.worldMatrix.elements[0][0] = scaleX;
				const [draw] = await provider.getDrawResources(packet, prepared, options);
				assert.equal(draw.pipeline.desc.primitive.frontFace, expected, drawMode);
			}
		}
	} finally {
		composite.destroy();
		owner.destroy();
	}
}

async function run() {
	try {
		await testMirroredTriangleDraws();
		await testComposedWarmupReusesActualSceneConfiguration();
		await testSceneWarmupReusesForwardPipelines();
		await testSceneWarmupPreservesCompilerDiagnostics();
		await testOpaqueEqualDepthWinnerMatchesWithAndWithoutPrepass();
		await testBuiltinDepthUsesOnlyDepthResources();
		await testDepthPreparationRejectsPolicyChangesDuringCompilation();
		await testDepthPreparationRejectsCoverageChangesDuringUpload();
		await testPBRPipelineSpecialization();
		await testSharedStaticDrawPreparation();
		await testRetainedPreparationPinsMaterialBindings();
		await testReleasedScopeDiscardsDrawPreparation();
		await testSharedStaticPreparationLifecycle();
		await testSharedStaticPreparationGeometryReplacement();
		testWebGPUFrameServiceConstructionDoesNotCompilePipelines();
		await testWebGPUBlendMaterialsUseTransparentPipelineState();
		await testWebGPUTransmissionMaterialsUseTransparentPipelineState();
		await testWebGPUEarlyZPrepassOpaquePipelineHasDepthOnlyState();
		await testWebGPUEarlyZPrepassMaskPipelineUsesMaskDepthFragment();
		await testWebGPUEarlyZColorPipelineUsesReadOnlyDepthState();
		await testWebGPUEarlyZShaderMaterialDepthContract();
		await testWebGPUShaderMaterialDepthWriteFalseSkipsDepthPrepass();
		await testWebGPUShaderMaterialCustomUniformBufferBinding();
		await testWebGPUOITTransparentPipelineUsesDualTargets();
		await testWebGPUOITTransmissionMaterialsStayLegacyPipeline();
		await testPlanarCompositeUsesReflectionOwnedPipelineAndSharedSnapshot();
		await testFeatureOwnedWarmupCompilesForwardSceneVariants();
		await testFeatureResourceWarmupReportsCompilationFailures();
		await testSceneShaderModuleRequestsCoalesce();
		await testShadowToggleReusesPipelinesAndPreparation();
		await testCustomCompileFallbackReusesPipelineAcrossShadowToggle();
		await testCustomShaderModuleRequestsCoalesce();
		await testConcurrentFeatureShaderRequestsPreservePublishedFacades();
		await testEarlyZInvalidationDiscardsLatePipeline();
		testScenePipelineResourcesExplicitlyDestroyInvalidatedHandles();
		testPipelineCleanupContinuesAfterReleaseFailures();
		testFeaturePipelineOwnersPreserveCleanupWarnings();
		console.log("WebGPU bridge material pipelines tests passed");
	} finally {
		ShaderSource.configure({});
		Logger.reset();
		if (previousGPUShaderStage === undefined) {
			delete globalThis.GPUShaderStage;
		} else {
			globalThis.GPUShaderStage = previousGPUShaderStage;
		}
	}
}

async function testBuiltinDepthUsesOnlyDepthResources() {
	const backend = new FakeBackend();
	const owner = new WebGPURenderResources(backend, createWebGPUComputeFacade(backend));
	const model = createModel([new PBRMaterial()]);
	const packets = [createPacket(model), createPacket(new MeshInstance({ mesh: model.mesh }))];
	const frame = createFrame(packets[0]);
	frame.opaquePackets = packets;
	owner.beginFrameResourceLifecycle();
	const prepared = owner.prepareFrame(
		createFrameContext(frame, resolveFeatureState({}, {}, "webgpu")), createMainFrameOptions(),
	);
	try {
		owner._drawResources.resolveMaterial = () => {
			throw new Error("Depth must not resolve complete scene material resources");
		};
		const options = { sampleCount: 1, drawMode: "early-z-prepass" };
		const draws = await owner.getDrawResources(packets[0], prepared, options);
		assert.ok(draws?.length);
		const bindings = draws[0].bindings;
		assert.deepEqual(bindings.map((binding) => binding.slot), [0, 1, 2]);
		assert.deepEqual(bindings[0].group.desc.entries.map((entry) => entry.binding), [0]);
		assert.deepEqual(bindings[1].group.desc.entries.map((entry) => entry.binding),
			[0, 34, 35, 36, 37, 40]);
		assert.deepEqual(bindings[2].group.desc.entries.map((entry) => entry.binding), [0, 1, 2]);
		assert.equal(owner.getDebugStats().materialBuffers.entries, 0);
		assert.equal(owner._staticBatcher.getDebugStats().materialBindings, 0);
		const second = await owner.getDrawResources(packets[1], prepared, options);
		assert.equal(second[0].pipeline, draws[0].pipeline);
		assert.equal(second[0].bindings[1].group, bindings[1].group);
		assert.equal(second[0].staticBatchKey, draws[0].staticBatchKey);
		assert.notEqual(second[0].firstInstance, draws[0].firstInstance);
	} finally {
		owner.destroy();
	}
}

async function testDepthPreparationRejectsPolicyChangesDuringCompilation() {
	const { owner, packet, prepared } = createStaticPreparationFixture();
	try {
		const pipelines = owner._sceneDraws._pipelines;
		const resolve = pipelines.resolvePipeline.bind(pipelines);
		let release;
		pipelines.resolvePipeline = async (request) => {
			await new Promise((done) => { release = done; });
			return resolve(request);
		};
		const pending = owner.getDrawResources(packet, prepared, {
			sampleCount: 1, drawMode: "early-z-prepass",
		});
		packet.submission.material.effective.depthWrite = false;
		release();
		assert.equal(await pending, null, "changed depth policy must not publish a draw");
	} finally {
		owner.destroy();
	}
}

async function testDepthPreparationRejectsCoverageChangesDuringUpload() {
	const { owner, packet, prepared } = createStaticPreparationFixture();
	try {
		const material = packet.submission.material.effective;
		material.alphaMode = AlphaMode.Mask;
		const textures = owner._textureRegistry;
		const resolve = textures.getTextureForSlotAsync.bind(textures);
		let started;
		const entered = new Promise((done) => { started = done; });
		let release;
		textures.getTextureForSlotAsync = async (...args) => {
			await new Promise((done) => { release = done; started(); });
			return resolve(...args);
		};
		const pending = owner.getDrawResources(packet, prepared, {
			sampleCount: 1, drawMode: "early-z-prepass",
		});
		await entered;
		material.opacity = 0;
		release();
		assert.equal(await pending, null, "changed alpha coverage must not publish a draw");
	} finally {
		owner.destroy();
	}
}

async function testPBRPipelineSpecialization() {
	const material = new PBRMaterial();
	const { owner, packet, prepared } = createStaticPreparationFixture(material);
	const draw = async () => {
		material.refreshRevision();
		const draws = await owner.getDrawResources(packet, prepared, { sampleCount: 1 });
		return draws[0].pipeline;
	};
	try {
		const basic = await draw();
		assert.deepEqual(basic.desc.fragment.constants, { PBR_FEATURE_MASK: 0, PBR_TEXTURE_MASK: 0 });
		material.clearcoat = 0.5;
		const coated = await draw();
		assert.notEqual(coated, basic);
		assert.equal(coated.desc.fragment.module, basic.desc.fragment.module);
		assert.equal(coated.desc.fragment.constants.PBR_FEATURE_MASK, 1 << 5);
		material.clearcoat = 0.8;
		assert.equal(await draw(), coated, "factor edits reuse the active variant");
		material.clearcoat = 0;
		assert.equal(await draw(), basic, "disabling the lobe restores the base pipeline");
	} finally {
		owner.destroy();
	}
}

async function testSharedStaticDrawPreparation() {
	const backend = new FakeBackend();
	const owner = new WebGPURenderResources(backend, createWebGPUComputeFacade(backend));
	const material = new PBRMaterial();
	const model = createModel([material]);
	const packets = [createPacket(model), createPacket(new MeshInstance({ mesh: model.mesh }))];
	const frame = createFrame(packets[0]);
	frame.opaquePackets = packets;
	owner.beginFrameResourceLifecycle();
	const context = createFrameContext(frame, resolveFeatureState({}, {}, "webgpu"));
	const prepared = owner.prepareFrame(context, createMainFrameOptions());
	const pipelines = owner._sceneDraws._pipelines;
	const resolvePipeline = pipelines.resolvePipeline.bind(pipelines);
	let pipelineCalls = 0;
	pipelines.resolvePipeline = (request) => {
		pipelineCalls++;
		return resolvePipeline(request);
	};
	try {
		const options = { sampleCount: 1 };
		const first = await owner.getDrawResources(packets[0], prepared, options);
		const second = owner.getDrawResources(packets[1], prepared, options);
		if (second instanceof Promise) await second;
		assert.ok(!(second instanceof Promise), "prepared static hits must be synchronous");
		assert.equal(pipelineCalls, 1, "shared geometry and material prepare once");
		assert.notEqual(first[0], second[0], "instance draw wrappers must remain independent");
		assert.equal(first[0].pipeline, second[0].pipeline);
		assert.equal(first[0].bindings[1].group, second[0].bindings[1].group);
		assert.notEqual(first[0].firstInstance, second[0].firstInstance);
		await owner.getDrawResources(packets[1], prepared, { sampleCount: 4 });
		assert.equal(pipelineCalls, 2, "sample count separates preparation");
		await owner.getDrawResources(packets[1], prepared, { ...options, drawMode: "early-z-prepass" });
		assert.equal(pipelineCalls, 3, "pass separates preparation");
		material.roughness = 0.25;
		material.refreshRevision();
		const revised = await owner.getDrawResources(packets[1], prepared, options);
		assert.equal(pipelineCalls, 4, "material revision invalidates preparation");
		assert.notEqual(revised[0].resolvedInputs.materialData, first[0].resolvedInputs.materialData);
		packets[1].submission.geometry.version++;
		await owner.getDrawResources(packets[1], prepared, options);
		assert.equal(pipelineCalls, 5, "geometry revision invalidates preparation");
		pipelines.invalidateShaderRuntimeCaches();
		await owner.getDrawResources(packets[1], prepared, options);
		assert.equal(pipelineCalls, 6, "provider invalidation discards prepared pipelines");
		const auxiliary = { ...prepared };
		await owner.getDrawResources(packets[1], auxiliary, options);
		assert.equal(pipelineCalls, 7, "frame scopes must not share preparation");
		owner.commitTemporalFrame();
		owner.beginFrameResourceLifecycle();
		frame.opaquePackets = [packets[1], packets[0]];
		const nextFrame = owner.prepareFrame(context, createMainFrameOptions());
		nextFrame.frameBinding = { label: "next-frame-binding" };
		const nextPreparation = owner.getDrawResources(packets[1], nextFrame, options);
		const nextDraw = await nextPreparation;
		assert.ok(!(nextPreparation instanceof Promise), "ready preparation survives frame reset");
		assert.equal(pipelineCalls, 7, "new frames reuse immutable preparation");
		assert.equal(nextDraw[0].firstInstance, 0, "reordered instances use current frame indices");
		assert.equal(nextDraw[0].bindings[0].group, nextFrame.frameBinding);
		owner.commitTemporalFrame();
		material.roughness = 0.5;
		owner.beginFrameResourceLifecycle();
		const changedFrame = owner.prepareFrame(context, createMainFrameOptions());
		const changedDraw = await owner.getDrawResources(packets[1], changedFrame, options);
		assert.equal(pipelineCalls, 8, "new frames refresh direct built-in material changes");
		assert.notEqual(changedDraw[0].resolvedInputs.materialData, nextDraw[0].resolvedInputs.materialData);
		material.alphaMode = AlphaMode.Blend;
		material.refreshRevision();
		await owner.getDrawResources(packets[0], nextFrame, options);
		const transparent = owner.getDrawResources(packets[1], nextFrame, options);
		assert.ok(transparent instanceof Promise,
			"transparent draws retain per-instance preparation");
		await transparent;
	} finally {
		owner.destroy();
	}
}

async function testSharedStaticPreparationLifecycle() {
	const backend = new FakeBackend();
	const owner = new WebGPURenderResources(backend, createWebGPUComputeFacade(backend));
	const material = new PBRMaterial();
	const model = createModel([material]);
	const packets = [createPacket(model), createPacket(new MeshInstance({ mesh: model.mesh })),
		createPacket(createModel([material]))];
	const frame = createFrame(packets[0]);
	frame.opaquePackets = packets;
	const context = createFrameContext(frame, resolveFeatureState({}, {}, "webgpu"));
	owner.beginFrameResourceLifecycle();
	const prepared = owner.prepareFrame(context, createMainFrameOptions());
	const options = { sampleCount: 1 };
	const assembler = owner._drawResourceAssembler;
	const pipelines = owner._sceneDraws._pipelines;
	let pipelineCalls = 0;
	let policyCalls = 0;
	let fail = false;
	let gate = null;
	const provider = {
		preparationRevision: 0,
		async resolvePipeline(request) {
			pipelineCalls++;
			if (gate) await gate;
			if (fail) throw new Error("preparation failure");
			return pipelines.resolvePipeline(request);
		},
	};
	const resolvePolicy = owner._materialPipelineResolver.resolve.bind(owner._materialPipelineResolver);
	owner._materialPipelineResolver.resolve = (...args) => {
		policyCalls++;
		return resolvePolicy(...args);
	};
	try {
		const concurrent = await Promise.all(packets.map((packet) =>
			assembler.getDrawResources(packet, prepared, options, provider)));
		assert.equal(pipelineCalls, 2, "concurrent shared geometry requests coalesce");
		assert.equal(policyCalls, 1, "one material policy serves different geometries");
		assert.notEqual(concurrent[0][0].firstInstance, concurrent[1][0].firstInstance);
		await assembler.getDrawResources(packets[0], prepared, options, { ...provider });
		assert.equal(pipelineCalls, 3, "provider identity separates preparation");
		const beforeGrowth = concurrent[0][0].bindings[1].group;
		owner._staticBatcher._ensureCapacity(512);
		assert.ok(beforeGrowth.destroyed, "arena growth destroys old static bindings");
		const afterGrowth = await assembler.getDrawResources(packets[0], prepared, options, provider);
		assert.notEqual(afterGrowth[0].bindings[1].group, beforeGrowth);
		assert.equal(pipelineCalls, 4, "arena replacement rebuilds shared bindings");
		let runtimeRevision = 0;
		backend.getShaderRuntimeView = () => ({ revision: runtimeRevision, mode: "strict",
			directiveCacheTag: "test" });
		await assembler.getDrawResources(packets[0], prepared, options, provider);
		runtimeRevision++;
		await assembler.getDrawResources(packets[0], prepared, options, provider);
		assert.equal(pipelineCalls, 6, "runtime fingerprint invalidates preparation");
		assembler.clear();
		fail = true;
		await assert.rejects(assembler.getDrawResources(packets[0], prepared, options, provider),
			/preparation failure/);
		fail = false;
		const retry = await assembler.getDrawResources(packets[0], prepared, options, provider);
		assert.ok(retry, "failed preparation remains retryable");
		assert.equal(pipelineCalls, 8);
		assembler.clear();
		let release;
		gate = new Promise((resolve) => { release = resolve; });
		const stale = assembler.getDrawResources(packets[0], prepared, options, provider);
		// Let material inputs resolve and enter the provider before invalidating it.
		await Promise.resolve();
		await Promise.resolve();
		provider.preparationRevision++;
		release();
		assert.equal(await stale, null, "late invalidated pipelines cannot publish draws");
		gate = null;
		const fresh = await assembler.getDrawResources(packets[0], prepared, options, provider);
		assert.ok(fresh);
		const ready = assembler.getDrawResources(packets[1], prepared, options, provider);
		assert.ok(!(ready instanceof Promise), "fresh preparation replaces stale work");
		prepared.frameBinding = { label: "updated-frame" };
		assert.equal(assembler.getDrawResources(packets[0], prepared, options, provider)[0].bindings[0].group,
			prepared.frameBinding, "ready draws use current frame bindings");
		let releaseFrameGate;
		let firstEntered;
		let secondEntered;
		let entries = 0;
		const frameGate = new Promise(resolve => { releaseFrameGate = resolve; });
		const firstStarted = new Promise(resolve => { firstEntered = resolve; });
		const secondStarted = new Promise(resolve => { secondEntered = resolve; });
		const resolveFramePipeline = provider.resolvePipeline.bind(provider);
		provider.resolvePipeline = async request => {
			if (++entries === 1) firstEntered(); else secondEntered();
			await frameGate;
			return resolveFramePipeline(request);
		};
		const pendingOldFrame = assembler.getDrawResources(packets[0], prepared,
			{ sampleCount: 4 }, provider);
		await firstStarted;
		assembler.beginFrame();
		const pendingNewFrame = assembler.getDrawResources(packets[1], prepared,
			{ sampleCount: 4 }, provider);
		await secondStarted;
		releaseFrameGate();
		const [oldFrameDraw, newFrameDraw] = await Promise.all([pendingOldFrame, pendingNewFrame]);
		assert.equal(oldFrameDraw, null, "pending work cannot cross the frame boundary");
		assert.ok(newFrameDraw);
		const retained = assembler.getDrawResources(packets[1], prepared, { sampleCount: 4 }, provider);
		if (retained instanceof Promise) await retained;
		assert.ok(!(retained instanceof Promise), "stale cleanup cannot remove a replacement group");
	} finally {
		owner.destroy();
	}
}

async function testSharedStaticPreparationGeometryReplacement() {
	const backend = new FakeBackend();
	const owner = new WebGPURenderResources(backend, createWebGPUComputeFacade(backend));
	const model = createModel([new PBRMaterial()]);
	const packets = [createPacket(model), createPacket(new MeshInstance({ mesh: model.mesh }))];
	const frame = createFrame(packets[0]);
	frame.opaquePackets = packets;
	owner.beginFrameResourceLifecycle();
	const prepared = owner.prepareFrame(createFrameContext(frame,
		resolveFeatureState({}, {}, "webgpu")), createMainFrameOptions());
	const assembler = owner._drawResourceAssembler;
	const registry = owner._geometryRegistry;
	const pipelines = owner._sceneDraws._pipelines;
	const options = { sampleCount: 1 };
	let release;
	let entered;
	const gate = new Promise((resolve) => { release = resolve; });
	const started = new Promise((resolve) => { entered = resolve; });
	const provider = {
		preparationRevision: 0,
		async resolvePipeline(request) {
			entered();
			await gate;
			return pipelines.resolvePipeline(request);
		},
	};
	try {
		const oldHandle = registry.getGeometry(packets[0].submission.geometry);
		const old = assembler.getDrawResources(packets[0], prepared, options, provider);
		await started;
		packets[1].submission.geometry.version++;
		const fresh = assembler.getDrawResources(packets[1], prepared, options, provider);
		assert.ok(oldHandle.indexBuffer.destroyed);
		release();
		const [oldDraw, freshDraw] = await Promise.all([old, fresh]);
		assert.equal(oldDraw, null, "shared geometry replacement discards waiting draws");
		assert.ok(!freshDraw[0].indexBuffer.destroyed);
		assembler.clear();
		let releaseAgain;
		let enteredAgain;
		const gateAgain = new Promise((resolve) => { releaseAgain = resolve; });
		const startedAgain = new Promise((resolve) => { enteredAgain = resolve; });
		provider.resolvePipeline = async (request) => {
			enteredAgain();
			await gateAgain;
			return pipelines.resolvePipeline(request);
		};
		const released = assembler.getDrawResources(packets[1], prepared, options, provider);
		await startedAgain;
		registry.releaseGeometry(packets[1].submission.geometry);
		releaseAgain();
		assert.equal(await released, null, "released geometry cannot publish waiting draws");
	} finally {
		owner.destroy();
	}
}

function createStaticPreparationFixture(material = new PBRMaterial()) {
	const backend = new FakeBackend();
	const owner = new WebGPURenderResources(backend, createWebGPUComputeFacade(backend));
	const packet = createPacket(createModel([material]));
	const frame = createFrame(packet);
	const context = createFrameContext(frame, resolveFeatureState({}, {}, "webgpu"));
	owner.beginFrameResourceLifecycle();
	const prepared = owner.prepareFrame(context, createMainFrameOptions());
	return { backend, owner, packet, context, prepared };
}

async function testReleasedScopeDiscardsDrawPreparation() {
	const { owner, packet, context, prepared } = createStaticPreparationFixture();
	let release;
	let entered;
	const gate = new Promise(resolve => { release = resolve; });
	const started = new Promise(resolve => { entered = resolve; });
	const provider = {
		preparationRevision: 0,
		async resolvePipeline(request) {
			entered();
			await gate;
			return owner._sceneDraws._pipelines.resolvePipeline(request);
		},
	};
	const assembler = owner._drawResourceAssembler;
	try {
		const stale = assembler.getDrawResources(packet, prepared, { sampleCount: 1 }, provider);
		await started;
		owner.releaseScope(prepared.scopeKey);
		const replacement = owner.prepareFrame(context, createMainFrameOptions());
		const fresh = assembler.getDrawResources(packet, replacement, { sampleCount: 1 }, provider);
		release();
		const [oldDraw, newDraw] = await Promise.all([stale, fresh]);
		assert.equal(oldDraw, null, "released scopes cannot publish waiting draws");
		assert.equal(newDraw[0].bindings[0].group, replacement.frameBinding);
		assert.equal(assembler.getDrawResources(packet, prepared, { sampleCount: 1 }, provider), null,
			"old scope bindings cannot be reused after replacement");
		let publish;
		let enteredPublication;
		const publicationGate = new Promise(resolve => { publish = resolve; });
		const publicationStarted = new Promise(resolve => { enteredPublication = resolve; });
		const publicationProvider = {
			preparationRevision: 0,
			resolvePipeline() {
				enteredPublication();
				return publicationGate;
			},
		};
		const late = assembler.getDrawResources(packet, replacement,
			{ sampleCount: 1 }, publicationProvider);
		await publicationStarted;
		publish(newDraw[0].pipeline);
		queueMicrotask(() => owner.releaseScope(replacement.scopeKey));
		assert.equal(await late, null, "scope release between promise reactions prevents publication");
	} finally {
		owner.destroy();
	}
}

async function testRetainedPreparationPinsMaterialBindings() {
	const { owner, packet, context, prepared } = createStaticPreparationFixture();
	try {
		const draws = await owner.getDrawResources(packet, prepared, { sampleCount: 1 });
		const snapshot = await owner._drawResources.resolveMaterial(packet.submission.material.effective, false);
		const batcher = owner._staticBatcher;
		const geometry = owner._geometryRegistry.getGeometry(packet.submission.geometry);
		const hotBuffer = batcher._materialBindings.get(snapshot.data).material.buffers.commonBuffer;
		const fillers = await Promise.all(Array.from({ length: 4095 }, () =>
			owner._drawResources.resolveMaterial(new PBRMaterial(), false)));
		for (const filler of fillers) {
			batcher.getDrawState(packet, draws[0].pipeline, geometry, filler, "default");
		}
		owner.commitTemporalFrame();
		owner.beginFrameResourceLifecycle();
		const next = owner.prepareFrame(context, createMainFrameOptions());
		const ready = owner.getDrawResources(packet, next, { sampleCount: 1 });
		await ready;
		assert.ok(!(ready instanceof Promise));
		batcher.getDrawState(packet, draws[0].pipeline, geometry,
			await owner._drawResources.resolveMaterial(new PBRMaterial(), false), "default");
		assert.equal(hotBuffer.destroyed, false, "a retained current-frame binding must stay alive");
		for (const filler of fillers) {
			batcher.getDrawState(packet, draws[0].pipeline, geometry, filler, "default");
		}
		assert.equal(hotBuffer.destroyed, false, "active bindings remain alive during cache overflow");
		owner.commitTemporalFrame();
		owner.beginFrameResourceLifecycle();
		assert.ok(batcher.getDebugStats().materialBindings <= 4096,
			"inactive overflow is trimmed at the next frame boundary");
		const newPacket = createPacket(createModel([new PBRMaterial()]));
		const newContext = createFrameContext(createFrame(newPacket),
			resolveFeatureState({}, {}, "webgpu"));
		const newPrepared = owner.prepareFrame(newContext, createMainFrameOptions());
		const freshMaterialDraw = await owner.getDrawResources(newPacket, newPrepared,
			{ sampleCount: 1 });
		assert.ok(freshMaterialDraw, "evicting another inactive material must not discard a fresh draw");
	} finally {
		owner.destroy();
	}
}

async function testSceneShaderModuleRequestsCoalesce() {
	const backend = new FakeBackend();
	const createShaderModule = backend.createShaderModule.bind(backend);
	let release;
	const gate = new Promise((resolve) => {
		release = resolve;
	});
	let createCalls = 0;
	backend.createShaderModule = async (desc) => {
		createCalls++;
		await gate;
		return createShaderModule(desc);
	};
	const scenePipelines = new WebGPUScenePipelineResources(backend, {});
	const first = scenePipelines._getSceneShaderModule();
	const second = scenePipelines._getSceneShaderModule();
	release();
	const [firstModule, secondModule] = await Promise.all([first, second]);

	assert.equal(createCalls, 1);
	assert.equal(firstModule, secondModule);
	assert.equal(scenePipelines._sceneShaderModuleInFlight.size, 0);
	assert.strictEqual(await scenePipelines._getSceneShaderModule(), firstModule);
	assert.equal(createCalls, 1);
	scenePipelines.invalidateShaderRuntimeCaches();
	assert.equal(backend.shaderModuleDestroyCalls, 1);
}

function createCustomSceneMaterial() {
	return new ShaderMaterial({
		name: "CustomSceneMaterial",
		shading: ShadingModel.PBR,
		chunks: [{ backend: "webgpu", language: "wgsl", stage: "vertex", code:
			"@vertex fn vsMain(@location(0) p: vec3f) -> @builtin(position) vec4f { return vec4f(p, 1.0); }",
		}, { backend: "webgpu", language: "wgsl", stage: "fragment", mode: "single", code:
			"@fragment fn fsMain() -> @location(0) vec4f { return vec4f(1.0); }",
		}],
	});
}

async function testShadowToggleReusesPipelinesAndPreparation() {
	for (const [material, options] of [
		[new PBRMaterial(), { sampleCount: 1 }],
		[new Material({ shading: ShadingModel.Flat }), { sampleCount: 1 }],
		[new Material({ shading: ShadingModel.Phong }), { sampleCount: 1 }],
		[new PBRMaterial(), { sampleCount: 1, sceneTargetMode: "mrt" }],
		[new UnlitMaterial(), { sampleCount: 1 }],
		[createCustomSceneMaterial(), { sampleCount: 1 }],
	]) {
		const { owner, packet, prepared } = createStaticPreparationFixture(material);
		try {
			const pipelines = owner._sceneDraws._pipelines;
			const resolve = pipelines.resolvePipeline.bind(pipelines);
			let calls = 0;
			pipelines.resolvePipeline = request => { calls++; return resolve(request); };
			prepared.featureState.enableShadows = false;
			const first = await owner.getDrawResources(packet, prepared, options);
			prepared.featureState.enableShadows = true;
			const reused = owner.getDrawResources(packet, prepared, options);
			const second = await reused;
			assert.ok(second[0].pipeline === first[0].pipeline,
				"shadow toggles must reuse the same pipeline");
			if (!(material instanceof ShaderMaterial)) {
				assert.ok(!(reused instanceof Promise),
					"irrelevant shadow toggles must keep ready preparation synchronous");
				assert.equal(calls, 1, "irrelevant shadow toggles must reuse ready static preparation");
				assert.strictEqual(second[0].bindings[1].group, first[0].bindings[1].group);
			}
			prepared.featureState.enableShadows = false;
			const restored = await owner.getDrawResources(packet, prepared, options);
			assert.strictEqual(restored[0].pipeline, first[0].pipeline);
		} finally {
			owner.destroy();
		}
	}
}

async function testCustomCompileFallbackReusesPipelineAcrossShadowToggle() {
	const { backend, owner, packet, prepared } = createStaticPreparationFixture(
		createCustomSceneMaterial(),
	);
	try {
		backend.failCustomShaderModules = true;
		backend.shaderRuntime = { revision: 0, getMode: () => "warn" };
		prepared.featureState.enableShadows = false;
		const disabled = await owner.getDrawResources(packet, prepared, { sampleCount: 1 });
		prepared.featureState.enableShadows = true;
		const enabled = await owner.getDrawResources(packet, prepared, { sampleCount: 1 });
		assert.ok(enabled[0].pipeline === disabled[0].pipeline,
			"built-in fallback must reuse its pipeline across shadow toggles");
		assert.equal(enabled[0].pipeline.desc.fragment.module.label, "WebGPUSceneShader");
		prepared.featureState.enableShadows = false;
		const reused = await owner.getDrawResources(packet, prepared, { sampleCount: 1 });
		assert.strictEqual(reused[0].pipeline, disabled[0].pipeline);
	} finally {
		owner.destroy();
	}
}

async function testCustomShaderModuleRequestsCoalesce() {
	const backend = new FakeBackend();
	const createShaderModule = backend.createShaderModule.bind(backend);
	let release;
	const gate = new Promise((resolve) => {
		release = resolve;
	});
	let createCalls = 0;
	backend.createShaderModule = async (desc) => {
		createCalls++;
		await gate;
		return createShaderModule(desc);
	};
	const scenePipelines = new WebGPUScenePipelineResources(backend, {});
	const requestModule = () => scenePipelines._getCustomShaderModule(
		"coalesced-custom-module",
		"@vertex fn vsMain() -> @builtin(position) vec4f { return vec4f(); }",
		"WebGPUShaderMaterialVertex_coalesced",
		"vertex",
		"vsMain",
	);
	const first = requestModule();
	const second = requestModule();
	release();
	const [firstModule, secondModule] = await Promise.all([first, second]);

	assert.equal(createCalls, 1);
	assert.equal(firstModule, secondModule);
	assert.equal(scenePipelines._customShaderModuleInFlight.size, 0);
	scenePipelines.invalidateShaderRuntimeCaches();
	assert.equal(backend.shaderModuleDestroyCalls, 1);
}

async function testEarlyZInvalidationDiscardsLatePipeline() {
	const backend = new FakeBackend();
	const createPipeline = backend.createPipeline.bind(backend);
	let release;
	const gate = new Promise((resolve) => {
		release = resolve;
	});
	let delayFirstPipeline = true;
	backend.createPipeline = async (desc) => {
		if (delayFirstPipeline) {
			delayFirstPipeline = false;
			await gate;
		}
		return createPipeline(desc);
	};
	const scenePipelines = new WebGPUScenePipelineResources(backend, {});
	const pending = scenePipelines.resolvePipeline({
		materialState: {
			materialRevision: 1,
			pipelineKey: "early-z-test",
			shaderCacheKey: "builtin-scene|runtime:0|directive:none",
			cullMode: "back",
			depthWrite: true,
			alphaMode: AlphaMode.Opaque,
			transparent: false,
			usesTransmission: false,
			wireframe: false,
			shaderRuntime: {
				revision: 0,
				mode: "strict",
				directiveCacheTag: "none",
				supportsRuntimeInjects: false,
			},
			diagnostic: {
				materialName: "EarlyZTest",
				shaderId: null,
				fallbackReason: null,
			},
			program: { kind: "builtin" },
		},
		pass: resolveWebGPUScenePassDescriptor(
			"single",
			"default",
			"early-z-prepass",
		),
		topology: "triangle-list",
		geometryLayout: { layoutKey: "test", sceneVertexLayouts: [] },
		sampleCount: 1,
	});
	await new Promise((resolve) => setTimeout(resolve, 0));
	scenePipelines.invalidateShaderRuntimeCaches();
	release();
	const pipeline = await pending;
	assert.ok(pipeline);
	assert.equal(pipeline.destroyed, false);
	assert.equal(scenePipelines._earlyZPrepassCache.size, 1);
	assert.equal(backend.renderPipelineDestroyCalls, 1);
}

async function testConcurrentFeatureShaderRequestsPreservePublishedFacades() {
	for (const kind of ["reflection", "environment"]) {
		let shaderCreations = 0;
		const nativePipelines = [];
		const host = {
			device: {
				createShaderModule() { shaderCreations++; return {}; },
				async createRenderPipelineAsync(desc) {
					const pipeline = { desc };
					nativePipelines.push(pipeline);
					return pipeline;
				},
			},
			queue: {},
			assertDeviceOperational() {},
			resolveSupportedSampleCount(value) { return value; },
			createManagedDestroy(_target, options) { return options.dispose; },
			runValidationScope(_label, operation) { return operation(); },
			runValidationScopeAsync(_label, operation) { return operation(); },
			objectIdentity: new WebGPUObjectIdentity(),
			shaderModuleCompiler: {
				async processShaderSource(desc) { return { code: desc.code, hasErrors: false }; },
			},
		};
		const resourceManager = createWebGPUResourceManager(host);
		const cache = new WebGPUPipelineCache({ ...host, resourceManager });
		const backend = {
			...host, resourceManager,
			canvasFormat: TextureFormat.RGBA8Unorm,
			canvasDepthFormat: TextureFormat.Depth24Plus,
			createShaderModule: (desc) => cache.createShaderModule(desc),
			createPipeline: (desc) => cache.createPipeline(desc),
		};
		const owner = kind === "environment" ?
			new WebGPUEnvironmentResources(backend, { environmentPipelineLayout: {} }) :
			new WebGPUPlanarReflectionDrawResources(backend,
				{ planarReflectionPipelineLayouts: { pbr: {} } }, {});
		const request = {
			materialState: {
				pipelineKey: "concurrent", shaderCacheKey: "concurrent", wireframe: false,
				shadingFamily: "pbr", cullMode: "back",
			},
			pass: {
				drawMode: "planar-reflection-composite", pipelineKeyPart: "concurrent",
				sceneTargetMode: "color", frontFace: "ccw",
			},
			topology: "triangle-list", sampleCount: 1,
			geometryLayout: { layoutKey: "concurrent", sceneVertexLayouts: [] },
		};
		const pipelines = await Promise.all(Array.from({ length: 16 }, () =>
			kind === "environment" ? owner.getPipeline("color", 1) : owner.resolvePipeline(request)));
		assert.equal(shaderCreations, 1, `${kind}: equivalent requests share native shader creation`);
		assert.equal(nativePipelines.length, 1);
		for (const pipeline of pipelines) assert.equal(pipeline, pipelines[0]);
		const shader = resourceManager.getShaderModule(owner._shaderModule);
		assert.equal(nativePipelines[0].desc.vertex.module, shader,
			`${kind}: the shader published to pipeline callers must remain live`);
		assert.deepEqual(cache.getDebugStats().shaderModuleRefCounts, [1],
			`${kind}: redundant acquired shader facades must release their references`);
		const published = owner._shaderModule;
		owner.onShaderRuntimeChanged();
		assert.throws(() => resourceManager.getShaderModule(published), /not live/);
		assert.equal(cache.getDebugStats().shaderModuleEntries, 0);
		assert.equal(cache.getDebugStats().renderPipelineEntries, 0);
		resourceManager.reset();
	}
}

function testScenePipelineResourcesExplicitlyDestroyInvalidatedHandles() {
	const store = createWebGPUResourceManager();
	const nativePipeline = {};
	const nativeShader = {};
	let pipelineReleases = 0;
	let shaderReleases = 0;
	const acquirePipeline = () => store.registerRenderPipeline(nativePipeline, undefined,
		() => { pipelineReleases++; });
	const acquireShader = () => store.registerShaderModule(nativeShader, undefined,
		() => { shaderReleases++; });
	const library = new WebGPUScenePipelineResources({}, {});
	const pipeline = acquirePipeline();
	const pipelineAlias = acquirePipeline();
	const shader = acquireShader();
	library._pipelineCache.set("scene", pipeline);
	library._pipelineCache.set("scene-alias", pipelineAlias);
	library._earlyZPrepassCache.set("early-z", pipeline);
	library._customShaderModuleCache.set("custom", shader);
	library._sceneShaderModule = shader;
	library.invalidateShaderRuntimeCaches();
	assert.equal(pipelineReleases, 2,
		"independent facades sharing one native pipeline each release their own reference");
	assert.equal(shaderReleases, 1,
		"the same facade in multiple cache locations releases only once");
	assert.equal(library._pipelineCache.size, 0);
	assert.equal(library._earlyZPrepassCache.size, 0);
	assert.equal(library._customShaderModuleCache.size, 0);

	const environment = new WebGPUEnvironmentResources({}, {});
	environment._pipelines.set("environment", acquirePipeline());
	environment._shaderModule = acquireShader();
	environment.onShaderRuntimeChanged();
	assert.equal(pipelineReleases, 3);
	assert.equal(shaderReleases, 2);
	assert.equal(environment._pipelines.size, 0);

}

function testPipelineCleanupContinuesAfterReleaseFailures() {
	const store = createWebGPUResourceManager();
	const library = new WebGPUScenePipelineResources({}, {});
	const releases = [];
	const warnings = [];
	const pipeline = store.registerRenderPipeline({}, "FailingPipeline", () => {
		releases.push("failing-pipeline");
		throw new Error("pipeline release failed");
	});
	const shader = store.registerShaderModule({}, "FailingShader", () => {
		releases.push("failing-shader");
		throw "shader release failed";
	});
	library._pipelineCache.set("first", pipeline);
	library._pipelineCache.set("second", store.registerRenderPipeline({}, "Second", () => {
		releases.push("second-pipeline");
	}));
	library._earlyZPrepassCache.set("same-facade", pipeline);
	library._customShaderModuleCache.set("first", shader);
	library._customShaderModuleCache.set("second", store.registerShaderModule({}, "Second", () => {
		releases.push("second-shader");
	}));
	library._sceneShaderModule = shader;
	const previousWarn = Logger.warn;
	Logger.warn = (message, options) => { warnings.push([message, options]); };
	try {
		assert.doesNotThrow(() => library.invalidateShaderRuntimeCaches());
	} finally {
		Logger.warn = previousWarn;
	}
	assert.deepEqual(releases, [
		"failing-pipeline", "second-pipeline", "failing-shader", "second-shader",
	]);
	assert.deepEqual(warnings, [
		[
			"[webgpu-cache-resource-destroy-failed] Failed to destroy cached pipeline: " +
				"Error: pipeline release failed",
			{ scope: "WebGPUScenePipelineResources" },
		],
		[
			"[webgpu-cache-resource-destroy-failed] Failed to destroy cached shader module: " +
				"shader release failed",
			{ scope: "WebGPUScenePipelineResources" },
		],
	]);
	assert.equal(library._pipelineCache.size, 0);
	assert.equal(library._earlyZPrepassCache.size, 0);
	assert.equal(library._customShaderModuleCache.size, 0);
	assert.equal(library._sceneShaderModule, null);
	assert.throws(() => store.getRenderPipeline(pipeline), /not live/);
}
function testFeaturePipelineOwnersPreserveCleanupWarnings() {
	const cases = [
		[new WebGPUEnvironmentResources({}, {}), "WebGPUEnvironmentResources"],
		[new WebGPUPlanarReflectionDrawResources({}, {}), "WebGPUPlanarReflectionDrawResources"],
	];
	for (const [owner, scope] of cases) {
		const store = createWebGPUResourceManager();
		const released = [];
		const warnings = [];
		const pipeline = store.registerRenderPipeline({}, "failed pipeline", () => {
			released.push("pipeline");
			throw new Error("pipeline release failed");
		});
		const module = store.registerShaderModule({}, "failed module", () => {
			released.push("module");
			throw "shader release failed";
		});
		owner._pipelines.set("failed", pipeline);
		owner._shaderModule = module;
		const previousWarn = Logger.warn;
		Logger.warn = (message, options) => warnings.push([message, options]);
		try {
			assert.doesNotThrow(() => owner.onShaderRuntimeChanged());
		} finally {
			Logger.warn = previousWarn;
		}
		assert.deepEqual(released, ["pipeline", "module"]);
		assert.deepEqual(warnings, [
			[
				"[webgpu-cache-resource-destroy-failed] Failed to destroy cached pipeline: " +
					"Error: pipeline release failed", { scope },
			],
			[
				"[webgpu-cache-resource-destroy-failed] Failed to destroy cached shader module: " +
					"shader release failed", { scope },
			],
		]);
		assert.doesNotThrow(() => owner.destroy());
	}
}

await run();
