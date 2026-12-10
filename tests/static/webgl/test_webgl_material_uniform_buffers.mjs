import assert from "node:assert/strict";

import { webglSceneShader } from "../../../src/shaders/webgl/sources.ts";
import { Texture } from "../../../src/core/Texture.ts";
import { FlatMaterial } from "../../../src/materials/FlatMaterial.ts";
import { Material, ShadingModel } from "../../../src/materials/Material.ts";
import { PBRMaterial } from "../../../src/materials/PBRMaterial.ts";
import { PhongMaterial } from "../../../src/materials/PhongMaterial.ts";
import { UnlitMaterial } from "../../../src/materials/UnlitMaterial.ts";
import {
	packWebGLMaterialCommonState,
	packWebGLPBRMaterialState,
	WebGLMaterialBufferCache,
} from "../../../src/backends/webgl/WebGLMaterialBufferCache.ts";
import { WebGLMaterialSnapshotCache } from "../../../src/backends/webgl/WebGLMaterialSnapshotCache.ts";
import {
	resolveWebGLMaterialState,
} from "../../../src/backends/webgl/WebGLMaterialState.ts";
import {
	configureWebGLSceneMaterialBlocks,
	validateWebGLMaterialUniformBufferCapabilities,
} from "../../../src/backends/webgl/WebGLMaterialUniformBlocks.ts";
import {
	createWebGLSceneDrawState,
	drawWebGLPacket,
} from "../../../src/backends/webgl/WebGLScenePass.ts";
import { ShaderSource } from "../../../src/shaders/ShaderSource.ts";
import { createTestDrawPacket } from "../helpers/drawPacket.mjs";
import {
	createTestBuiltinSceneVariant,
	prepareTestBuiltinSceneVariant,
} from "../../helpers/webgl-backend.mjs";

function testMaterialFamiliesAreSeparated() {
	assert.equal(resolveWebGLMaterialState(new PBRMaterial()).shadingFamily, "pbr");
	assert.equal(resolveWebGLMaterialState(new PhongMaterial()).shadingFamily, "phong");
	const flat = new FlatMaterial();
	assert.equal(flat.type, "Flat");
	assert.equal(new Material().type, flat.type);
	assert.equal(resolveWebGLMaterialState(flat).shadingFamily, "flat");
	const unlit = resolveWebGLMaterialState(new UnlitMaterial());
	assert.equal(unlit.shadingFamily, "unlit");
	assert.equal(unlit.lighting, null);
}

function testPBRUnlitPreservesAuthoredState() {
	const texture = new Texture({
		data: new Uint8ClampedArray([255, 255, 255, 255]),
		width: 1,
		height: 1,
	});
	const material = new PBRMaterial({
		albedo: { r: 12, g: 34, b: 56 },
		emissive: { r: 32, g: 64, b: 96 },
		emissiveIntensity: 2,
		opacity: 0.5,
		map: texture,
		albedoMapUV: 2,
		emissiveMap: texture,
		emissiveMapUV: 3,
		normalMap: texture,
	});
	const snapshots = new WebGLMaterialSnapshotCache();
	snapshots.beginFrame();
	snapshots.resolve(material);

	material.shading = ShadingModel.Unlit;
	snapshots.beginFrame();
	const unlit = snapshots.resolve(material);
	assert.equal(unlit.materialVariant.model, "unlit");
	assert.equal(unlit.data.lighting, null);
	assert.deepEqual(unlit.data.common.baseColor, [12 / 255, 34 / 255, 56 / 255, 0.5]);
	assert.deepEqual(unlit.data.common.emissive, [64 / 255, 128 / 255, 192 / 255, 1]);
	assert.equal(unlit.data.common.baseMap.texture, texture);
	assert.equal(unlit.data.common.baseMap.uv, 2);
	assert.equal(unlit.data.common.emissiveMap.texture, texture);
	assert.equal(unlit.data.common.emissiveMap.uv, 3);
	assert.equal(unlit.materialVariant.normalMap, false);

	material.shading = ShadingModel.PBR;
	snapshots.beginFrame();
	const restored = snapshots.resolve(material);
	assert.equal(restored.materialVariant.model, "pbr");
	assert.ok(restored.data.lighting);
	assert.deepEqual(restored.data.common.baseColor, [12 / 255, 34 / 255, 56 / 255, 0.5]);
}

function testResolvedFeaturesDriveVariantsAndSnapshots() {
	const snapshots = new WebGLMaterialSnapshotCache();
	for (const material of [new PBRMaterial(), new Material({ shading: ShadingModel.PBR })]) {
		material.clearcoatMap = {};
		material.sheenColorMap = {};
		material.specularMap = {};
		snapshots.beginFrame();
		const inactive = snapshots.resolve(material);
		assert.strictEqual(inactive, snapshots.resolve(material));
		assert.equal(inactive.data.lighting.features.textures.clearcoatMap, true);
		assert.equal(inactive.materialVariant.clearcoat, false);
		assert.equal(inactive.materialVariant.clearcoatMap, false);
		assert.equal(inactive.materialVariant.sheenColorMap, false);
		assert.equal(Reflect.set(inactive.materialVariant, "clearcoatMap", true), false);
		assert.equal(inactive.materialVariant.clearcoatMap, false);
		material.clearcoat = 1;
		material.sheenColorFactor = { r: 255, g: 0, b: 0 };
		material.specularColor = { r: 0, g: 0, b: 0 };
		snapshots.beginFrame();
		const active = snapshots.resolve(material);
		assert.notStrictEqual(active, inactive);
		assert.equal(active.materialVariant.clearcoatMap, true);
		assert.equal(active.materialVariant.sheenColorMap, true);
		assert.equal(active.materialVariant.specularMap, false);
		assert.equal(inactive.materialVariant.clearcoatMap, false);
		material.sheenColorFactor.r = 0;
		material.specularColor.g = 255;
		snapshots.beginFrame();
		const nested = snapshots.resolve(material);
		assert.equal(nested.materialVariant.sheenColorMap, false);
		assert.equal(nested.materialVariant.specularMap, true);
		material.specularMap = null;
		snapshots.beginFrame();
		assert.equal(snapshots.resolve(material).materialVariant.specularMap, false);
	}
}

function testStd140PackingUsesOnlyActiveTransformSlots() {
	const normalMap = {
		repeat: { x: 2, y: 3 },
		offset: { x: 0.25, y: 0.5 },
		rotation: Math.PI / 2,
	};
	const material = new PBRMaterial({ map: {}, normalMap });
	const state = resolveWebGLMaterialState(material);
	assert.equal(state.shadingFamily, "pbr");
	const variant = createTestBuiltinSceneVariant({
		material: { model: "pbr", baseMap: true, normalMap: true },
	}).material;
	const common = packWebGLMaterialCommonState(state.common, variant);
	const pbr = packWebGLPBRMaterialState(state.lighting, variant);
	assert.equal(common.byteLength, 6 * 16);
	assert.equal(pbr.byteLength, 11 * 16);
	assert.deepEqual(Array.from(pbr.slice(-8, -4)), [2, 3, 0.25, 0.5]);
	assert.ok(Math.abs(pbr.at(-4)) < 1e-6);
	assert.ok(Math.abs(pbr.at(-3) - 1) < 1e-6);
	assert.equal(pbr.at(-2), 0);

	const withoutNormal = {
		...variant,
		normalMap: false,
	};
	assert.equal(
		packWebGLPBRMaterialState(state.lighting, withoutNormal).byteLength,
		9 * 16,
	);
}

function createBufferCaptureGL(failAt = -1) {
	let nextBuffer = 0;
	const calls = { data: [], subData: [], deleted: [], blockBindings: [] };
	return {
		UNIFORM_BUFFER: 1,
		DYNAMIC_DRAW: 2,
		INVALID_INDEX: 0xffffffff,
		calls,
		createBuffer() {
			nextBuffer++;
			return nextBuffer === failAt ? null : { id: nextBuffer };
		},
		bindBuffer() {},
		bufferData(_target, data) {
			calls.data.push(data.byteLength);
		},
		bufferSubData(_target, _offset, data) {
			calls.subData.push(data.byteLength);
		},
		deleteBuffer(buffer) {
			calls.deleted.push(buffer?.id);
		},
		getUniformBlockIndex(_program, name) {
			return name === "IgnisMaterialCommon" ? 0
				: name === "IgnisPBRMaterial" ? 1
				: 0xffffffff;
		},
		uniformBlockBinding(_program, index, binding) {
			calls.blockBindings.push([index, binding]);
		},
	};
}

function testRevisionCacheAndUniformBuffersAreReused() {
	const gl = createBufferCaptureGL();
	const snapshots = new WebGLMaterialSnapshotCache();
	const buffers = new WebGLMaterialBufferCache(gl);
	const material = new PBRMaterial({ roughness: 0.4 });
	const variant = createTestBuiltinSceneVariant({
		material: { model: "pbr" },
	}).material;
	snapshots.beginFrame();
	const first = snapshots.resolve(material);
	assert.strictEqual(first, snapshots.resolve(material));
	const firstBuffers = buffers.resolve(material, first, variant);
	assert.strictEqual(firstBuffers, buffers.resolve(material, first, variant));
	assert.equal(gl.calls.data.length, 2);
	assert.equal(gl.calls.subData.length, 0);

	material.roughness = 0.8;
	snapshots.beginFrame();
	const changed = snapshots.resolve(material);
	assert.notStrictEqual(changed, first);
	buffers.resolve(material, changed, variant);
	assert.equal(gl.calls.data.length, 2);
	assert.equal(gl.calls.subData.length, 2);
	buffers.destroy();
	assert.equal(gl.calls.deleted.length, 2);
}

function testPreparedRevisionAvoidsDuplicateScanAndObservesNextPreparation() {
	const snapshots = new WebGLMaterialSnapshotCache();
	const material = new PBRMaterial({ roughness: 0.4 });
	let scans = 0;
	const refresh = material.refreshRevision.bind(material);
	material.refreshRevision = () => { scans++; return refresh(); };
	const revision = material.revision;
	snapshots.beginFrame();
	const first = snapshots.resolve(material, revision);
	assert.strictEqual(snapshots.resolve(material), first);
	assert.equal(scans, 0, "prepared material must not be scanned again by WebGL");

	material.roughness = 0.8;
	material.albedo.r = 64;
	const nextRevision = material.revision;
	assert.ok(nextRevision > revision);
	snapshots.beginFrame();
	const next = snapshots.resolve(material, nextRevision);
	assert.notStrictEqual(next, first);
	assert.equal(next.revision, nextRevision);
	assert.equal(scans, 0);

	material.roughness = 0.2;
	snapshots.beginFrame();
	assert.notStrictEqual(snapshots.resolve(material), next);
	snapshots.resolve(material);
	assert.equal(scans, 1, "standalone resolution must refresh once per frame");
}

function testMutableVariantChangesRepackMaterialBuffers() {
	const gl = createBufferCaptureGL();
	const snapshots = new WebGLMaterialSnapshotCache();
	const buffers = new WebGLMaterialBufferCache(gl);
	const material = new PBRMaterial({ map: {}, normalMap: {} });
	const variant = createTestBuiltinSceneVariant({ material: { model: "pbr" } }).material;
	const snapshot = snapshots.resolve(material);
	buffers.resolve(material, snapshot, variant);
	assert.deepEqual(gl.calls.data, [64, 144]);

	variant.baseMap = true;
	buffers.resolve(material, snapshot, variant);
	assert.deepEqual(gl.calls.data, [64, 144, 96]);

	variant.normalMap = true;
	buffers.resolve(material, snapshot, variant);
	assert.deepEqual(gl.calls.data, [64, 144, 96, 176]);

	variant.baseMap = false;
	buffers.resolve(material, snapshot, variant);
	assert.deepEqual(gl.calls.data, [64, 144, 96, 176, 64]);
	buffers.destroy();
}

function testAllocationFailureReleasesPartialResources() {
	const gl = createBufferCaptureGL(2);
	const snapshots = new WebGLMaterialSnapshotCache();
	const buffers = new WebGLMaterialBufferCache(gl);
	const material = new PBRMaterial();
	const variant = createTestBuiltinSceneVariant({ material: { model: "pbr" } }).material;
	assert.throws(
		() => buffers.resolve(material, snapshots.resolve(material), variant),
		(error) => error?.code === "material-uniform-buffer-unavailable",
	);
	assert.deepEqual(gl.calls.deleted, [1]);
}

function testBufferCacheEvictsOldestMaterial() {
	const gl = createBufferCaptureGL();
	const snapshots = new WebGLMaterialSnapshotCache();
	const buffers = new WebGLMaterialBufferCache(gl, 1);
	const variant = createTestBuiltinSceneVariant({ material: { model: "pbr" } }).material;
	const first = new PBRMaterial();
	const second = new PBRMaterial();
	buffers.resolve(first, snapshots.resolve(first), variant);
	buffers.resolve(second, snapshots.resolve(second), variant);
	assert.deepEqual(gl.calls.deleted, [1, 2]);
	buffers.destroy();
	assert.deepEqual(gl.calls.deleted, [1, 2, 3, 4]);
}

function testProgramBlocksUseStableBindingPoints() {
	const gl = createBufferCaptureGL();
	const variant = createTestBuiltinSceneVariant({ material: { model: "pbr" } }).material;
	const binding = configureWebGLSceneMaterialBlocks(gl, {}, variant);
	assert.equal(binding.mode, "ubo");
	assert.deepEqual(gl.calls.blockBindings, [[0, 0], [1, 1]]);
	assert.throws(
		() => configureWebGLSceneMaterialBlocks(
			{ ...gl, getUniformBlockIndex: () => gl.INVALID_INDEX },
			{},
			variant,
		),
		(error) => error?.code === "material-uniform-buffer-unavailable",
	);
}

function testUniformBufferCapabilityFailureIsExplicit() {
	const gl = {
		MAX_UNIFORM_BUFFER_BINDINGS: 1,
		MAX_FRAGMENT_UNIFORM_BLOCKS: 2,
		MAX_UNIFORM_BLOCK_SIZE: 3,
		getParameter(parameter) {
			if (parameter === 1) return 1;
			if (parameter === 2) return 12;
			return 16_384;
		},
	};
	assert.throws(
		() => validateWebGLMaterialUniformBufferCapabilities(gl),
		(error) => error?.code === "material-uniform-buffer-unavailable",
	);
}

function testDrawPathBindsCachedUniformBuffersWithoutReuploading() {
	const gl = createBufferCaptureGL();
	gl.TEXTURE0 = 10;
	gl.TEXTURE_2D = 11;
	gl.TRIANGLES = 4;
	gl.CULL_FACE = 12;
	gl.CCW = 13;
	gl.BACK = 14;
	gl.LESS = 15;
	gl.LEQUAL = 16;
	gl.bindBufferBaseCalls = [];
	gl.bindBufferBase = (_target, binding, buffer) => {
		gl.bindBufferBaseCalls.push([binding, buffer.id]);
	};
	gl.activeTexture = () => {};
	gl.bindTexture = () => {};
	gl.bindVertexArray = () => {};
	gl.uniformMatrix4fv = () => {};
	gl.uniformMatrix3fv = () => {};
	gl.uniform1i = () => {};
	gl.uniform1f = () => {};
	gl.uniform2f = () => {};
	gl.enable = () => {};
	gl.disable = () => {};
	gl.frontFace = () => {};
	gl.cullFace = () => {};
	gl.depthFunc = () => {};
	gl.depthMask = () => {};
	gl.drawElementsCalls = 0;
	gl.drawElements = () => gl.drawElementsCalls++;

	const material = new PBRMaterial();
	const materialVariant = createTestBuiltinSceneVariant({
		material: { model: "pbr" },
	}).material;
	const snapshots = new WebGLMaterialSnapshotCache();
	const buffers = new WebGLMaterialBufferCache(gl);
	const deps = {
		gl,
		targets: {
			_materialGBufferEnabled: false,
			_transmissionBackgroundTexture: null,
			_transmissionDepthTexture: null,
		},
		drawState: createWebGLSceneDrawState(),
		geometry: {
			getGeometry: () => ({ vao: {}, topology: 4, indexCount: 3, indexType: 5123 }),
		},
		textures: {
			getBaseColorTexture: () => ({ texture: null }),
		},
		materialSnapshots: snapshots,
		materialBuffers: buffers,
		animationPayloads: null,
		modelMatrixCache: new Map(),
		modelMatrixKeysThisFrame: new Set(),
		getWidth: () => 64,
		getHeight: () => 64,
		bindAnimationPayload: () => true,
		getShadowSamplingState: () => ({ enabled: false, transmittanceAvailable: false }),
	};
	const sceneProgram = {
		program: {},
		materialBinding: { mode: "ubo", family: "pbr", materialVariant },
		samplerLayout: { units: {}, activeSamplerNames: [], required: 0, available: 16 },
		uniforms: { pbrExtensionUniforms: {} },
		targetMode: "single",
		colorOutputCount: 1,
	};
	const packet = createTestDrawPacket({ material });
	const context = { features: { enableShadows: false } };
	snapshots.beginFrame();
	drawWebGLPacket(deps, sceneProgram, packet, false, context);
	drawWebGLPacket(deps, sceneProgram, packet, false, context);
	assert.equal(gl.calls.data.length, 2);
	assert.equal(gl.calls.subData.length, 0);
	assert.deepEqual(gl.bindBufferBaseCalls, [[0, 1], [1, 2]]);
	assert.equal(gl.drawElementsCalls, 2);
	const uploads = [];
	gl.uniformMatrix4fv = (location, _transpose, values) => {
		uploads.push({ location, buffer: values, values: Array.from(values) });
	};
	sceneProgram.uniforms.model = "model";
	sceneProgram.uniforms.prevModel = "previous";
	packet.submission.instance.worldMatrix.elements[0][3] = 2;
	drawWebGLPacket(deps, sceneProgram, packet, false, context);
	const history = deps.modelMatrixCache.get(packet.submission.id);
	packet.submission.instance.worldMatrix.elements[0][3] = 5;
	drawWebGLPacket(deps, sceneProgram, packet, false, context);
	const other = createTestDrawPacket({ id: "other", material });
	other.submission.instance.worldMatrix.elements[0][3] = 9;
	drawWebGLPacket(deps, sceneProgram, other, false, context);
	packet.submission.instance.worldMatrix.elements[0][3] = 7;
	drawWebGLPacket(deps, sceneProgram, packet, false, context);
	assert.deepEqual(
		uploads.filter((upload) => upload.location === "previous").map((upload) => upload.values[12]),
		[2, 2, 9, 5],
	);
	const modelUploads = uploads.filter((upload) => upload.location === "model");
	assert.deepEqual(modelUploads.map((upload) => upload.values[12]), [2, 5, 9, 7]);
	assert.equal(new Set(modelUploads.map((upload) => upload.buffer)).size, 1);
	assert.strictEqual(deps.modelMatrixCache.get(packet.submission.id), history);
	assert.equal(history[12], 7);
	assert.equal(deps.modelMatrixCache.get("other")[12], 9);
	assert.notStrictEqual(history, modelUploads[0].buffer);
	buffers.destroy();
}

async function testExactAndCompatibilityShaderABIsRemainDistinct() {
	const exact = createTestBuiltinSceneVariant({ material: { model: "pbr" } });
	await prepareTestBuiltinSceneVariant(exact);
	const exactSource = ShaderSource.get(webglSceneShader, {
		specialization: exact,
	}).stages.fragment.code;
	assert.ok(exactSource.includes("uniform IgnisMaterialCommon"));
	assert.ok(exactSource.includes("uniform IgnisPBRMaterial"));

	const full = createTestBuiltinSceneVariant({ material: { model: "full" } });
	await prepareTestBuiltinSceneVariant(full);
	const fullSource = ShaderSource.get(webglSceneShader, {
		specialization: full,
	}).stages.fragment.code;
	assert.ok(!fullSource.includes("uniform IgnisMaterialCommon"));
	assert.ok(fullSource.includes("uniform vec4 uBaseColor;"));
}

testMaterialFamiliesAreSeparated();
testPBRUnlitPreservesAuthoredState();
testResolvedFeaturesDriveVariantsAndSnapshots();
testStd140PackingUsesOnlyActiveTransformSlots();
testMutableVariantChangesRepackMaterialBuffers();
testRevisionCacheAndUniformBuffersAreReused();
testPreparedRevisionAvoidsDuplicateScanAndObservesNextPreparation();
testAllocationFailureReleasesPartialResources();
testBufferCacheEvictsOldestMaterial();
testProgramBlocksUseStableBindingPoints();
testUniformBufferCapabilityFailureIsExplicit();
testDrawPathBindsCachedUniformBuffersWithoutReuploading();
await testExactAndCompatibilityShaderABIsRemainDistinct();
console.log("WebGL material uniform-buffer tests passed");
