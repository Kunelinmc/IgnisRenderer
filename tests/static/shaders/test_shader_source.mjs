import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { runInNewContext } from "node:vm";

import {
	webgpuDirectiveConstantsShader,
	webgpuDirectiveSrgbShader,
	webgpuPostprocessSsrShader,
	webgpuSceneShader,
	webgpuUtilityMipmapBlitShader,
} from "../../../src/shaders/webgpu/sources.ts";
import {
	backendPreload,
	webglDirectiveAnimationShader,
	webglSceneDepthShader,
	webglSceneShader,
	webglShadowDepthShader,
} from "../../../src/shaders/webgl/sources.ts";
import { Platform } from "../../../src/foundation/Platform.ts";
import {
	shaderComposition,
	shaderFile,
	ShaderSource,
} from "../../../src/shaders/ShaderSource.ts";
import {
	resolveShaderSourceRequest,
	validateShaderBackendManifest,
} from "../../../src/shaders/ShaderManifest.ts";
import {
	composeShaderDirectiveProfile,
	ShaderBackendCompileStage,
	ShaderRuntime,
} from "../../../src/shaders/runtime/index.ts";
import {
	createInlineCompositeShaderSource,
	mapShaderGeneratedLocation,
} from "../../../src/shaders/runtime/sourceMap.ts";
import {
	WEBGL_TEST_PROFILE,
	WEBGPU_TEST_PROFILE,
} from "./shaderDirectiveTestProfiles.mjs";
import {
	MAX_DIRECTIONAL_LIGHTS,
	MAX_LOCAL_LIGHT_PROBES,
	MAX_POINT_LIGHTS,
	MAX_REFLECTION_PROBES,
	MAX_SPOT_LIGHTS,
} from "../../../src/backends/constants.ts";
import {
	getWebGLSceneDepthVariantKey,
	getWebGLSceneVariantKey,
	normalizeWebGLSceneDepthVariantDescriptor,
	normalizeWebGLSceneVariantDescriptor,
	WEBGL_FULL_SCENE_VARIANT,
} from "../../../src/shaders/webgl/sceneVariants.ts";
import {
	FXAA_EDGE_THRESHOLD_MIN,
	FXAA_QUALITY,
	VOLUMETRIC_SIGMA_T_SCALE,
} from "../../../src/postprocess/constants.ts";

const REPO_ROOT = path.resolve(
	path.dirname(fileURLToPath(import.meta.url)),
	"..",
	"..",
	".."
);
const SHADER_ROOT = path.join(REPO_ROOT, "src", "shaders");

function testShaderSourceTypes() {
	const fixture = fileURLToPath(new URL(
		"./fixtures/shader_source_types.ts",
		import.meta.url,
	));
	const compiler = fileURLToPath(new URL(
		"../../../node_modules/typescript/bin/tsc",
		import.meta.url,
	));
	const result = spawnSync(process.execPath, [
		compiler,
		"--ignoreConfig",
		"--allowImportingTsExtensions",
		"--module", "ESNext",
		"--moduleResolution", "bundler",
		"--noEmit",
		"--skipLibCheck",
		"--strict", "false",
		"--target", "ESNext",
		"--types", "@webgpu/types",
		fixture,
		path.join(REPO_ROOT, "src/index.ts"),
	], {
		encoding: "utf8",
	});
	assert.equal(
		result.status,
		0,
		[result.stdout, result.stderr].filter(Boolean).join("\n"),
	);
}

function testNodeShaderSourceLoading() {
	const loader = new URL("./fixtures/typescript_loader.mjs", import.meta.url);
	const entry = fileURLToPath(new URL("./fixtures/node_shader_source.mjs", import.meta.url));
	const result = spawnSync("node", ["--loader", loader.href, entry], { encoding: "utf8" });
	assert.equal(result.status, 0, result.error?.message ?? result.stderr);
}

async function testLoadsRawAndCompositeParts() {
	ShaderSource.clearCache();

	const scene = (await ShaderSource.load(webgpuSceneShader)).source;
	const srgb = (await ShaderSource.load(webgpuDirectiveSrgbShader)).source;
	const shadow = readShaderFile("./webgpu/shadow/depth.wgsl");
	const planar = readShaderFile("./webgpu/utility/planarReflectionComposite.wgsl");
	const vertex = (await ShaderSource.load(webglSceneShader)).stages.vertex;
	assert.ok(scene.code.includes("struct DirectionalLightData"));
	assert.ok(shadow.includes("fn vsMain"));
	assert.ok(shadow.includes("fn fsDepthClip"));
	assert.ok(shadow.includes("fn fsTransmittance"));
	assert.ok(shadow.includes("discardOutsideAtlasPage(input);"));
	assert.ok(shadow.includes("pixel.x >= input.atlasClipRect.z"));
	assert.ok(planar.includes("morphPositionDeltas: array<f32>"));
	assert.ok(planar.includes("vertexCount: f32"));
	assert.ok(planar.includes("morphSemanticMask: f32"));
	assert.ok(vertex.code.includes("layout(location = 0) in vec3 aPosition;"));
	assert.ok(scene.sourceMap.segments.some(s => s.sourcePath === "./webgpu/common/lightData.wgsl"));
	assert.equal(srgb.sourceMap.segments[0].sourcePath, "./webgpu/directives/srgb.wgsl");
	assert.ok(vertex.sourceMap.segments.some(s => s.sourcePath === "./webgl/scene/sceneVertex.glsl"));
}

async function testConcurrentLoadsShareResultCache() {
	ShaderSource.clearCache();

	const [first, second] = await Promise.all([
		ShaderSource.load(webgpuDirectiveSrgbShader),
		ShaderSource.load(webgpuDirectiveSrgbShader),
	]);
	const stats = ShaderSource.getCacheStats();

	assert.equal(first.source.code, second.source.code);
	assert.ok(stats.results.misses >= 1);
	assert.ok(stats.results.hits >= 1);
}

async function testRawFileAndCompositionCannotShareAnArtifact() {
	const composition = webgpuPostprocessSsrShader;
	const path = "./webgpu/postprocess/ssr.wgsl";
	const importer = () => import("../../../src/shaders/webgpu/postprocess/ssr.wgsl?raw");
	const file = shaderFile(composition.key, path, importer, "postprocess");
	ShaderSource.clearCache();
	try {
		const raw = await ShaderSource.loadFile(importer, file.key, path, file.sourceKind);
		assert.equal(raw.identity, composition.key);
		assert.equal(ShaderSource.has(composition), false);
		assert.throws(() => ShaderSource.get(composition), /conflict/i);
		await assert.rejects(ShaderSource.load(composition), /conflict/i);

		ShaderSource.clearCache("webgpu");
		const assembled = await ShaderSource.load(composition);
		assert.equal(assembled.identity, raw.identity);
		assert.match(assembled.source.code, /struct DirectionalLightData/);
		assert.equal(ShaderSource.has(file), false);
		await assert.rejects(ShaderSource.load(file), /conflict/i);
	} finally {
		ShaderSource.clearCache();
	}
}

async function testFileIdentityConflictsDuringAndAfterLoad() {
	const syncFile = webgpuUtilityMipmapBlitShader;
	const path = "./fixture/first.wgsl";
	const read = Promise.withResolvers();
	let reads = 0;
	ShaderSource.configure({ loader: () => { reads++; return read.promise; } });
	try {
		const first = ShaderSource.loadFile(() => import(path), syncFile.key, path);
		const equivalent = ShaderSource.loadFile(() => import(path), syncFile.key, path);
		const conflict = ShaderSource.load(syncFile);
		read.resolve("// first");
		await assert.rejects(conflict, /conflict/i);
		assert.equal((await first).source.code, "// first");
		assert.equal((await equivalent).source.code, "// first");
		assert.equal(reads, 1);
		assert.equal(ShaderSource.has(syncFile), false);
		assert.throws(() => ShaderSource.getSync(syncFile), /conflict/i);
		for (const file of [
			shaderFile(syncFile.key, path, () => import(path), "shadow"),
			shaderFile(syncFile.key, path, () => import(path), "unknown", "other"),
		]) {
			await assert.rejects(ShaderSource.load(file), /conflict/i);
		}
	} finally {
		ShaderSource.resetConfiguration();
	}
}

async function testCompositionsRespectManifestAndNestedSourceOwnership() {
	const shared = "webgpu.test.shared";
	const entry = "webgpu.test.entry";
	const module = (source) => ({ kind: "module", sourceKind: "unknown", source });
	const manifest = (path) => ({
		backend: "webgpu", language: "wgsl", assets: { main: { path } },
		sources: { [shared]: module({ asset: "main" }), [entry]: module({ source: shared }) },
	});
	const firstManifest = manifest("./first.wgsl");
	const otherManifest = manifest("./other.wgsl");
	ShaderSource.configure({ loader: async ({ path }) => path });
	try {
		const first = shaderComposition(firstManifest, entry, {});
		const other = shaderComposition(otherManifest, entry, {});
		assert.equal((await ShaderSource.load(first)).source.code, "./first.wgsl");
		assert.equal(ShaderSource.has(other), false);
		await assert.rejects(ShaderSource.load(other), /conflict/i);

		ShaderSource.clearCache("webgpu");
		const nested = shaderComposition(otherManifest, shared, {});
		assert.equal((await ShaderSource.load(nested)).source.code, "./other.wgsl");
		await assert.rejects(ShaderSource.load(first), /conflict/i);
		assert.equal(ShaderSource.has(first), false);
	} finally {
		ShaderSource.resetConfiguration();
	}
}

async function testSyncLoaderCannotReplaceAnotherDefinitionStartedDuringItsRead() {
	const sync = webgpuUtilityMipmapBlitShader;
	const other = shaderFile(sync.key, sync.path, async () => ({ default: "// async" }), "shadow");
	let pending;
	ShaderSource.configure({
		loader: async () => "// async",
		syncLoader: () => {
			pending = ShaderSource.load(other);
			return "// sync";
		},
	});
	try {
		assert.throws(() => ShaderSource.getSync(sync), /conflict/i);
		assert.equal((await pending).source.code, "// async");
		assert.equal(ShaderSource.has(sync), false);
	} finally {
		ShaderSource.resetConfiguration();
	}
}

async function testStandaloneCompositionValidationBeforeReadingAssets() {
	const entry = "webgpu.test.entry";
	const nested = "webgpu.test.nested";
	const module = (source) => ({ kind: "module", sourceKind: "unknown", source });
	let reads = 0;
	ShaderSource.configure({ loader: async () => { reads++; return "// asset"; } });
	try {
		for (const [sources, diagnostic] of [
			[{}, /Unsupported ShaderSource key "webgpu\.test\.entry"/],
			[{ [entry]: { kind: "program", sourceKind: "unknown", stages: {} } }, /no stages/],
			[{ [entry]: module({ concat: [{ asset: "main" }, { asset: "missing" }] }) },
				/unknown asset "missing"/],
			[{ [entry]: module({ source: nested }) }, /unknown source/],
			[{ [entry]: module({ source: nested }), [nested]: module({ source: entry }) },
				/composition cycle/],
		]) {
			const definition = shaderComposition({
				backend: "webgpu", language: "wgsl", assets: { main: { path: "./main.wgsl" } },
				sources,
			}, entry, {});
			await assert.rejects(ShaderSource.load(definition), diagnostic);
		}
		assert.equal(reads, 0);
	} finally {
		ShaderSource.resetConfiguration();
	}
}

async function testCompositionEntriesShareNestedModulesWithoutPreparingThem() {
	const shared = "webgpu.test.common";
	const left = "webgpu.test.left";
	const right = "webgpu.test.right";
	const module = (source) => ({ kind: "module", sourceKind: "unknown", source });
	const withCommon = (asset) => module({ concat: [{ source: shared }, { asset }] });
	const manifest = {
		backend: "webgpu", language: "wgsl",
		assets: {
			common: { path: "./common.wgsl" },
			left: { path: "./left.wgsl" },
			right: { path: "./right.wgsl" },
		},
		sources: {
			[shared]: module({ asset: "common" }), [left]: withCommon("left"),
			[right]: withCommon("right"),
		},
	};
	const loadCommon = async () => ({ default: "// common" });
	const common = shaderComposition(manifest, shared, { common: loadCommon });
	const leftEntry = shaderComposition(manifest, left, {
		common: loadCommon, left: async () => ({ default: "// left" }),
	});
	const rightEntry = shaderComposition(manifest, right, {
		common: loadCommon, right: async () => ({ default: "// right" }),
	});
	const originalIsNodeRuntime = Platform.isNodeRuntime;
	Platform.isNodeRuntime = () => false;
	ShaderSource.clearCache();
	try {
		const [a, b] = await Promise.all([ShaderSource.load(leftEntry), ShaderSource.load(rightEntry)]);
		assert.match(a.source.code, /common[\s\S]*left/);
		assert.match(b.source.code, /common[\s\S]*right/);
		assert.equal(ShaderSource.has(common), false);
		assert.equal(ShaderSource.hasIdentity(common, shared), false);
		assert.throws(() => ShaderSource.get(common), /not prepared/);
		await ShaderSource.prepare(common);
		assert.equal(ShaderSource.has(common), true);
		assert.equal(ShaderSource.get(common).source.code, "// common");
	} finally {
		Platform.isNodeRuntime = originalIsNodeRuntime;
		ShaderSource.clearCache();
	}
}

async function testClearingAndReconfiguringIsolatesPendingLoads() {
	const definition = webgpuDirectiveSrgbShader;
	const currentSource = "// from the current loader";
	const firstRead = Promise.withResolvers();
	const finishOldRead = Promise.withResolvers();
	ShaderSource.configure({
		loader: async () => {
			firstRead.resolve();
			return finishOldRead.promise;
		},
	});
	try {
		const pending = ShaderSource.load(definition);
		await firstRead.promise;
		const concurrent = ShaderSource.load(definition);
		ShaderSource.clearCache("webgl");
		assert.equal(ShaderSource.getCacheStats().inFlight, 1);
		ShaderSource.configure({ loader: async () => currentSource });
		assert.equal(ShaderSource.has(definition), false);
		assert.equal((await ShaderSource.load(definition)).source.code, currentSource);
		finishOldRead.resolve("// from the previous loader");
		const [first, second] = await Promise.all([pending, concurrent]);
		assert.match(first.source.code, /previous loader/);
		assert.match(second.source.code, /previous loader/);
		assert.equal(ShaderSource.get(definition).source.code, currentSource);
		assert.equal(ShaderSource.getCacheStats().inFlight, 0);
	} finally {
		ShaderSource.resetConfiguration();
	}
}

async function testRejectedSourceCanBeRetried() {
	let attempts = 0;
	const definition = webgpuDirectiveSrgbShader;
	ShaderSource.configure({
		preferCustomLoader: true,
		loader: async () => {
			if (++attempts === 1) throw new Error("Test shader unavailable");
			return "// retry succeeded";
		},
	});
	try {
		await assert.rejects(ShaderSource.load(definition), /Test shader unavailable/);
		assert.equal((await ShaderSource.load(definition)).source.code, "// retry succeeded");
	} finally {
		ShaderSource.resetConfiguration();
	}
}

async function testGetRequiresPrepare() {
	ShaderSource.clearCache();

	assert.throws(
		() => ShaderSource.get(webgpuDirectiveSrgbShader),
		/Shader source "webgpu\.directive\.srgb" is not prepared/
	);
	await ShaderSource.prepare(webgpuDirectiveSrgbShader);
	const prepared = ShaderSource.get(webgpuDirectiveSrgbShader);

	assert.ok(prepared.source.code.includes("fn srgbToLinear"));
}

async function testWebGLSceneVariants() {
	ShaderSource.clearCache();
	const withoutShadowTransmittance = {
		...WEBGL_FULL_SCENE_VARIANT,
		scene: {
			...WEBGL_FULL_SCENE_VARIANT.scene,
			shadowTransmittance: false,
		},
	};
	await ShaderSource.prepareMany([
		...backendPreload,
		{
			source: webglSceneShader,
			params: {
				specialization: withoutShadowTransmittance,
			},
		},
		{
			source: webglSceneShader,
			params: {
				specialization: WEBGL_FULL_SCENE_VARIANT,
			},
		},
		{
			source: webglSceneShader,
			params: {
				specialization: withoutShadowTransmittance,
			},
		},
	]);

	const raw = ShaderSource.get(webglSceneShader, {
		specialization: withoutShadowTransmittance,
	});
	const withShadowTransmittance = ShaderSource.get(webglSceneShader, {
		specialization: WEBGL_FULL_SCENE_VARIANT,
	});
	const composite = ShaderSource.get(webglSceneShader, {
		specialization: withoutShadowTransmittance,
	});

	assert.ok(raw.stages.vertex.code.includes("layout(location = 0) in vec3 aPosition;"));
	assert.ok(raw.stages.vertex.code.includes("#import <ignis/webgl/animation>"));
	assert.ok(raw.stages.vertex.code.includes("#define IGNIS_WEBGL_SKIN_INFLUENCES 8"));
	assert.ok(raw.stages.fragment.code.includes("#import <ignis/webgl/constants>"));
	assert.ok(
		raw.stages.fragment.code.includes(
			"const int MAX_DIRECTIONAL_LIGHTS = __WEBGL_MAX_DIRECTIONAL_LIGHTS__;"
		)
	);
	assert.ok(
		raw.stages.fragment.code.includes(
			"const int MAX_POINT_LIGHTS = __WEBGL_MAX_POINT_LIGHTS__;"
		)
	);
	assert.ok(
		raw.stages.fragment.code.includes(
			"const int MAX_SPOT_LIGHTS = __WEBGL_MAX_SPOT_LIGHTS__;"
		)
	);
	assert.ok(
		raw.stages.fragment.code.includes(
			"const int MAX_LOCAL_LIGHT_PROBES = __WEBGL_MAX_LOCAL_LIGHT_PROBES__;"
		)
	);
	assert.ok(
		raw.stages.fragment.code.includes(
			"const int MAX_REFLECTION_PROBES = __WEBGL_MAX_REFLECTION_PROBES__;"
		)
	);
	assert.ok(!raw.stages.fragment.code.includes("__MAX_DIRECTIONAL_LIGHTS__"));
	assert.ok(
		raw.stages.fragment.code.includes("vec3 calculateIrradianceFromSH(vec3 normal)")
	);
	assert.ok(
		raw.stages.fragment.code.includes("vec4 sampleBlendedLocalLightProbeIrradiance(")
	);
	assert.ok(!raw.stages.fragment.code.includes("WEBGL_SHADOW_TRANSMITTANCE 1"));
	assert.ok(
		withShadowTransmittance.stages.fragment.code.includes(
			"#define WEBGL_SHADOW_TRANSMITTANCE 1"
		)
	);
	assert.ok(
		withShadowTransmittance.stages.fragment.code.includes(
			"uniform sampler2D uShadowTransmittanceAtlas;"
		)
	);
	assert.equal(
		composite.stages.fragment.sourceMap.segments[0].sourcePath,
		"./webgl/scene/fragmentPrelude.glsl"
	);
	assert.ok(
		composite.stages.fragment.sourceMap.segments.some(
			(segment) =>
				segment.sourcePath === "./webgl/scene/fragmentMainOutput.glsl"
		)
	);

	const compileStage = new ShaderBackendCompileStage({
		runtime: new ShaderRuntime({ mode: "strict" }),
		profile: WEBGL_TEST_PROFILE,
		mode: "strict",
	});
	const compiled = compileStage.compile({
		code: raw.stages.fragment.code,
		language: "glsl",
		stage: "fragment",
		entryPoint: "main",
		label: "WebGLSceneFragment",
		sourceKind: "builtin-scene",
		sourceMap: composite.stages.fragment.sourceMap,
	});
	assert.equal(compiled.hasErrors, false);
	assert.ok(
		compiled.code.includes(
			`const int MAX_DIRECTIONAL_LIGHTS = ${MAX_DIRECTIONAL_LIGHTS};`
		)
	);
	assert.ok(
		compiled.code.includes(
			`const int MAX_POINT_LIGHTS = ${MAX_POINT_LIGHTS};`
		)
	);
	assert.ok(
		compiled.code.includes(
			`const int MAX_SPOT_LIGHTS = ${MAX_SPOT_LIGHTS};`
		)
	);
	assert.ok(
		compiled.code.includes(
			`const int MAX_LOCAL_LIGHT_PROBES = ${MAX_LOCAL_LIGHT_PROBES};`
		)
	);
	assert.ok(
		compiled.code.includes(
			`const int MAX_REFLECTION_PROBES = ${MAX_REFLECTION_PROBES};`
		)
	);
	assert.ok(!compiled.code.includes("__WEBGL_MAX_DIRECTIONAL_LIGHTS__"));
}

function testWebGLVariantKeysObserveMutableDescriptors() {
	const depth = {
		alphaMask: false,
		baseMap: false,
		skinProfile: "static",
		morphPosition: false,
	};
	assert.equal(getWebGLSceneDepthVariantKey(depth), "mask:0|base:0|skin:static|morphp:0");
	depth.alphaMask = true;
	assert.equal(getWebGLSceneDepthVariantKey(depth), "mask:1|base:0|skin:static|morphp:0");
	depth.baseMap = true;
	assert.equal(getWebGLSceneDepthVariantKey(depth), "mask:1|base:1|skin:static|morphp:0");
	depth.alphaMask = false;
	assert.equal(getWebGLSceneDepthVariantKey(depth), "mask:0|base:0|skin:static|morphp:0");

	for (const freezeRoot of [false, true]) {
		const variant = structuredClone(WEBGL_FULL_SCENE_VARIANT);
		if (freezeRoot) Object.freeze(variant);
		getWebGLSceneVariantKey(variant);
		if (!freezeRoot) variant.output = "single";
		variant.scene.shadows = false;
		const sceneKey = getWebGLSceneVariantKey(variant);
		assert.match(sceneKey, freezeRoot ? /^out:mrt\|/ : /^out:single\|/);
		assert.ok(sceneKey.includes("|shd:0|"));
		assert.ok(sceneKey.includes("|base:1|"));
		variant.material.baseMap = false;
		const key = getWebGLSceneVariantKey(variant);
		assert.ok(key.includes("|shd:0|"));
		assert.ok(key.includes("|base:0|"));
	}
}

function testWebGLNormalizedVariantsAreImmutableSnapshots() {
	const input = structuredClone(WEBGL_FULL_SCENE_VARIANT);
	for (const variant of [
		normalizeWebGLSceneVariantDescriptor(input),
		normalizeWebGLSceneVariantDescriptor(),
	]) {
		const key = getWebGLSceneVariantKey(variant);
		assert.equal(Reflect.set(variant, "output", "single"), false);
		assert.equal(Reflect.set(variant.scene, "shadows", false), false);
		assert.equal(Reflect.set(variant.material, "baseMap", false), false);
		assert.equal(variant.output, "mrt");
		assert.equal(variant.scene.shadows, true);
		assert.equal(variant.material.baseMap, true);
		assert.equal(getWebGLSceneVariantKey(variant), key);
	}
	input.scene.shadows = false;
	input.material.baseMap = false;
	assert.equal(normalizeWebGLSceneVariantDescriptor(input).material.baseMap, false);

	for (const variant of [
		normalizeWebGLSceneDepthVariantDescriptor({
			alphaMask: true, baseMap: true, skinProfile: "static", morphPosition: false,
		}),
		normalizeWebGLSceneDepthVariantDescriptor(),
	]) {
		getWebGLSceneDepthVariantKey(variant);
		assert.equal(Reflect.set(variant, "alphaMask", false), false);
		assert.equal(getWebGLSceneDepthVariantKey(variant), "mask:1|base:1|skin:static|morphp:0");
	}
}

async function testWebGLScenePrunedVariant() {
	ShaderSource.clearCache();
	const variant = {
		output: "single",
		oit: false,
		scene: {
			shadows: false,
			shadowTransmittance: false,
			clusteredLighting: false,
			sh: false,
			localLightProbes: false,
			reflectionProbes: false,
			environmentSpecular: false,
		},
		material: {
			model: "unlit",
			baseMap: false,
			metallicRoughnessMap: false,
			normalMap: false,
			emissiveMap: false,
			occlusionMap: false,
			iridescence: false,
			iridescenceMap: false,
			iridescenceThicknessMap: false,
			anisotropy: false,
			anisotropyMap: false,
			transmission: false,
			alphaMask: false,
		},
	};
	await ShaderSource.prepareMany([
		{ source: webglSceneShader, params: { specialization: variant } },
		{
			source: webglSceneShader,
			params: { specialization: variant },
		},
	]);
	const raw = ShaderSource.get(webglSceneShader, {
		specialization: variant,
	});
	const composite = ShaderSource.get(webglSceneShader, {
		specialization: variant,
	});

	assert.ok(!raw.stages.fragment.code.includes("uniform sampler2D uShadowAtlas;"));
	assert.ok(!raw.stages.fragment.code.includes("uniform int uEnableClusteredLighting;"));
	assert.ok(!raw.stages.fragment.code.includes("uniform int uEnableSH;"));
	assert.ok(!raw.stages.fragment.code.includes("uniform sampler2D uNormalMap;"));
	assert.ok(!raw.stages.fragment.code.includes("vec3 shadePBR("));
	assert.ok(!raw.stages.fragment.code.includes("vec3 shadePhong("));
	assert.ok(
		composite.stages.fragment.sourceMap.segments.some(
			(segment) =>
				segment.sourcePath === "./webgl/scene/fragmentUniforms.glsl"
		)
	);

	const compileStage = new ShaderBackendCompileStage({
		runtime: new ShaderRuntime({ mode: "strict" }),
		profile: WEBGL_TEST_PROFILE,
		mode: "strict",
	});
	const compiled = compileStage.compile({
		code: raw.stages.fragment.code,
		language: "glsl",
		stage: "fragment",
		entryPoint: "main",
		label: "WebGLSceneFragmentPruned",
		sourceKind: "builtin-scene",
		sourceMap: composite.stages.fragment.sourceMap,
	});
	assert.equal(compiled.hasErrors, false);
	assert.ok(!compiled.code.includes("WEBGL_MATERIAL_MODEL_FULL"));
	assert.ok(!compiled.code.includes("uShadowAtlas"));
	assert.ok(!compiled.code.includes("uEnableClusteredLighting"));
}

async function testWebGLPhongSceneVariantIncludesMaterialBlock() {
	ShaderSource.clearCache();
	const variant = {
		output: "mrt",
		materialGBuffer: false,
		oit: false,
		scene: {
			shadows: true,
			shadowTransmittance: false,
			clusteredLighting: false,
			sh: false,
			localLightProbes: false,
			reflectionProbes: false,
			environmentSpecular: false,
		},
		material: {
			model: "phong",
			baseMap: false,
			metallicRoughnessMap: false,
			specularMap: false,
			specularColorMap: false,
			normalMap: false,
			emissiveMap: false,
			occlusionMap: false,
			clearcoat: false,
			clearcoatMap: false,
			clearcoatRoughnessMap: false,
			clearcoatNormalMap: false,
			sheen: false,
			sheenColorMap: false,
			sheenRoughnessMap: false,
			iridescence: false,
			iridescenceMap: false,
			iridescenceThicknessMap: false,
			anisotropy: false,
			anisotropyMap: false,
			transmission: false,
			transmissionMap: false,
			thicknessMap: false,
			alphaMask: false,
		},
	};
	const raw = await ShaderSource.load(webglSceneShader, {
		specialization: variant,
	});
	const compileStage = new ShaderBackendCompileStage({
		runtime: new ShaderRuntime({ mode: "strict" }),
		profile: WEBGL_TEST_PROFILE,
		mode: "strict",
	});
	const compiled = compileStage.compile({
		code: raw.stages.fragment.code,
		language: "glsl",
		stage: "fragment",
		entryPoint: "main",
		label: "WebGLSceneFragmentPhong",
		sourceKind: "builtin-scene",
	});

	assert.ok(raw.stages.fragment.code.includes("uniform IgnisPhongMaterial"));
	assert.ok(raw.stages.fragment.code.includes("vec3 shadePhong("));
	assert.ok(raw.stages.fragment.code.includes("uSpecular.rgb"));
	assert.ok(!raw.stages.fragment.code.includes("uniform vec4 uPBR;"));
	assert.equal(compiled.hasErrors, false);
	assert.ok(compiled.code.includes("uniform IgnisPhongMaterial"));
	assert.ok(compiled.code.includes("vec4 ignisSpecular;"));
	assert.ok(compiled.code.includes("vec3 shadowNormal = normal;"));
	assert.ok(compiled.code.includes(
		"color = shadePhong(albedo, normal, shadowNormal, viewDir);"
	));
}

async function testWebGLPBRSceneVariantCompilesExactUniformBlocks() {
	ShaderSource.clearCache();
	const material = Object.fromEntries(
		Object.keys(WEBGL_FULL_SCENE_VARIANT.material).map((name) => [name, false]),
	);
	material.model = "pbr";
	material.normalMap = true;
	const variant = {
		...WEBGL_FULL_SCENE_VARIANT,
		output: "single",
		materialGBuffer: false,
		oit: false,
		scene: Object.fromEntries(
			Object.keys(WEBGL_FULL_SCENE_VARIANT.scene).map((name) => [name, false]),
		),
		material,
		skinProfile: "static",
		morphSemanticMask: 0,
	};
	const raw = await ShaderSource.load(webglSceneShader, {
		specialization: variant,
	});
	const compileStage = new ShaderBackendCompileStage({
		runtime: new ShaderRuntime({ mode: "strict" }),
		profile: WEBGL_TEST_PROFILE,
		mode: "strict",
	});
	const compiled = compileStage.compile({
		code: raw.stages.fragment.code,
		language: "glsl",
		stage: "fragment",
		entryPoint: "main",
		label: "WebGLSceneFragmentPBRUniformBlocks",
		sourceKind: "builtin-scene",
	});
	assert.equal(compiled.hasErrors, false);
	assert.ok(compiled.code.includes("uniform IgnisMaterialCommon"));
	assert.ok(compiled.code.includes("uniform IgnisPBRMaterial"));
	assert.ok(compiled.code.includes("ignisNormalMapTransformA"));
	assert.ok(!compiled.code.includes("ignisSheenColorMapTransformA"));
	assert.ok(!compiled.code.includes("uniform vec4 uPBR;"));
}

async function testWebGPUCompositeIncludesSharedParts() {
	ShaderSource.clearCache();

	const ssr = (await ShaderSource.load(webgpuPostprocessSsrShader)).source;
	const scene = (await ShaderSource.load(webgpuSceneShader)).source;

	assert.ok(ssr.code.includes("struct DirectionalLightData"));
	assert.ok(ssr.code.includes("struct TraceParams"));
	assert.ok(scene.code.includes("struct DirectionalLightData"));
	assert.ok(scene.code.includes("fn activeClusteredLightCount() -> u32"));
	for (const [part, marker] of [
		["fragmentPhong", "let diffuseBRDF ="],
		["fragmentPhong", "let phongAmbient = material.ambientShininess.rgb;"],
		["fragmentPbr", "let distributionRatio ="],
		["fragmentPbr", "let baseLayerAttenuation ="],
		["fragmentPbr", "let outputAlpha = resolveTransmissionAlpha("],
	]) {
		const sourcePath = `./webgpu/scene/${part}.wgsl`;
		const lines = scene.code.split("\n");
		const generatedLine = lines.findIndex((line) => line.includes(marker)) + 1;
		const sourceLine = readShaderFile(sourcePath).split("\n")
			.findIndex((line) => line.includes(marker)) + 1;
		assert.ok(generatedLine > 0 && sourceLine > 0);
		const location = mapShaderGeneratedLocation(scene.sourceMap, generatedLine);
		assert.equal(location?.sourcePath, sourcePath);
		assert.equal(location?.sourceLine, sourceLine);
	}
}

function testWebGPUFogCompilesWithoutSharedIncludes() {
	const profile = composeShaderDirectiveProfile(
		{ id: "fog-test-base", backend: "webgpu", revision: 1, includeModules: [] },
		{ id: "fog-test-overlay", backend: "webgpu", includeModules: [] },
	);
	const stage = new ShaderBackendCompileStage({
		runtime: new ShaderRuntime({ mode: "strict" }),
		profile,
		mode: "strict",
	});
	const compiled = stage.compile({
		...readMappedShaderFile("./webgpu/postprocess/fog.wgsl"),
		language: "wgsl",
		stage: "compute",
		entryPoint: "csMain",
		label: "fog",
		sourceKind: "postprocess",
	});
	assert.equal(compiled.hasErrors, false, JSON.stringify(compiled.diagnostics));
	for (const name of ["ignisFogLinear", "ignisFogExp", "ignisFogExp2"]) {
		assert.match(compiled.code, new RegExp(`fn ${name}\\(`));
	}
}

function testWebGLFogCompilesWithoutSharedIncludes() {
	const profile = composeShaderDirectiveProfile(
		{ id: "fog-test-base", backend: "webgl", revision: 1, includeModules: [] },
		{ id: "fog-test-overlay", backend: "webgl", includeModules: [] },
	);
	const stage = new ShaderBackendCompileStage({
		runtime: new ShaderRuntime({ mode: "strict" }),
		profile,
		mode: "strict",
	});
	const compiled = stage.compile({
		...readMappedShaderFile("./webgl/postprocess/fogFragment.glsl"),
		language: "glsl",
		stage: "fragment",
		entryPoint: "main",
		label: "fog",
		sourceKind: "postprocess",
	});
	assert.equal(compiled.hasErrors, false, JSON.stringify(compiled.diagnostics));
	for (const name of ["ignisFogLinear", "ignisFogExp", "ignisFogExp2"]) {
		assert.match(compiled.code, new RegExp(`float ${name}\\(`));
	}
}

async function testWebGPUAnimationConsumers() {
	ShaderSource.clearCache();
	const compileStage = new ShaderBackendCompileStage({
		runtime: new ShaderRuntime({ mode: "strict" }),
		profile: WEBGPU_TEST_PROFILE,
		mode: "strict",
	});
	const scene = (await ShaderSource.load(webgpuSceneShader)).source;
	const shadow = readMappedShaderFile("./webgpu/shadow/depth.wgsl");
	const depth = readMappedShaderFile("./webgpu/scene/depthPrepass.wgsl");
	const planar = readMappedShaderFile("./webgpu/utility/planarReflectionComposite.wgsl");
	// Reuse one compile stage to catch position-only defines leaking between jobs.
	for (const [source, sourceKind] of [
		[shadow, "shadow"],
		[depth, "builtin-scene"],
		[scene, "builtin-scene"],
		[planar, "builtin-scene"],
		[shadow, "shadow"],
	]) {
		const label = source === scene ? webgpuSceneShader.key : source.sourceMap.segments[0].sourcePath;
		const compiled = compileStage.compile({
			...source,
			language: "wgsl",
			stage: "vertex",
			entryPoint: "vsMain",
			label,
			sourceKind,
		});
		assert.equal(compiled.hasErrors, false, JSON.stringify(compiled.diagnostics));
		const code = compiled.code.replace(/\/\/[^\n]*/g, "");
		assert.doesNotMatch(code, /^\s*#(?:import|if|define|endif)/m);
		assert.equal(code.match(/fn applyMorphDeltas\b/g)?.length, 1);
		assert.equal(code.match(/fn applySkinning\b/g)?.length, 1);
		assert.equal(code.match(/const EPSILON\b/g)?.length, 1);

		const compact = code.replace(/\s+/g, "");
		assert.ok(compact.includes("jointOffset+jointIndex"));
		assert.ok(compact.includes("morphWeightOffset+targetIndex"));
		assert.ok(compact.includes("min(morphDeltaOffset*3u,morphDeltaCount)"));
		assert.ok(compact.includes("deltaBase+(targetIndex*vertexCount+vertexIndex)*3u"));
		assert.ok(compact.includes("deltaIndex+2u<morphDeltaCount"));
		assert.ok(compact.includes("matrixIndex>=matrixCount"));
		assert.ok(compact.includes("weightSum<=EPSILON"));
		// Depth must match scene rounding: multiply by the reciprocal after summing weights.
		// Resolve the final position expression through any shared intermediate variable.
		const locals = new Map([...compact.matchAll(/let(\w+)=([^;]+);/g)]
			.map((match) => [match[1], match[2]]));
		let normalizedPosition = [...compact.matchAll(/returnSkinnedVertex\(([^,]+),/g)]
			.at(-1)[1];
		while (locals.has(normalizedPosition)) normalizedPosition = locals.get(normalizedPosition);
		normalizedPosition = normalizedPosition.replace(/\b\w+\b/g,
			(name) => locals.has(name) ? `(${locals.get(name)})` : name);
		assert.equal(normalizedPosition, "skinnedPosition*(1.0/weightSum)",
			`${label} must preserve scene skinning position arithmetic`);

		if (source === shadow || source === depth) {
			// Depth and shadows have no normal-delta binding or direction-normalization helper.
			assert.doesNotMatch(code, /\b(?:morphNormalDeltas|safeNormalize)\b/);
			assert.doesNotMatch(code, /\b(?:skinnedNormal|skinnedTangent)\b/);
			if (source === shadow) assert.ok(compact.includes(
				"applyMorphDeltas(input.position,vec3<f32>(0.0),localVertexIndex," +
				"morphTargetCount,morphWeightOffset,instanceData.morphDeltaBaseOffset," +
				"animationParams.vertexCount,animationParams.morphSemanticMask)",
			));
			if (source === shadow) assert.ok(compact.includes(
				"applySkinning(morphed.position,vec3<f32>(0.0),vec3<f32>(0.0)," +
				"joints,weights,jointCount,jointOffset)",
			));
		} else {
			assert.ok(compact.includes("arrayLength(&morphNormalDeltas)"));
			assert.ok(compact.includes("safeNormalize(skinnedNormal,baseNormal)"));
			assert.ok(compact.includes("safeNormalize(skinnedTangent,baseTangent)"));
			assert.ok(compact.includes(
				"applyMorphDeltas(input.position,input.normal,vertexIndex," +
				"morphTargetCount,0u,0u,vertexCount,morphSemanticMask)",
			));
			if (source === scene) {
				assert.ok(compact.includes(
					"applyMorphDeltas(input.position,input.normal,vertexIndex," +
					"morphTargetCount,prevMorphOffset,0u,vertexCount,morphSemanticMask)",
				));
				assert.ok(compact.includes(
					"applySkinning(morphedPrev.position,morphedPrev.normal,baseTangent," +
					"joints,weights,jointCount,prevJointOffset)",
				));
			}
		}
	}
}

function testGpuColorConsumersUseNativeDecoding() {
	const webgpuCompileStage = new ShaderBackendCompileStage({
		runtime: new ShaderRuntime({ mode: "strict" }),
		profile: WEBGPU_TEST_PROFILE,
		mode: "strict",
	});
	const webglCompileStage = new ShaderBackendCompileStage({
		runtime: new ShaderRuntime({ mode: "strict" }),
		profile: WEBGL_TEST_PROFILE,
		mode: "strict",
	});
	const compiledWebgpuIbl = webgpuCompileStage.compile({
		code: readShaderFile("./webgpu/environment/iblPrefilter.wgsl"),
		language: "wgsl",
		stage: "compute",
		entryPoint: "csMain",
		label: "WebGPUIblPrefilter",
		sourceKind: "builtin-environment",
	});
	const compiledWebglIbl = webglCompileStage.compile({
		code: readShaderFile("./webgl/environment/iblPrefilterFragment.glsl"),
		language: "glsl",
		stage: "fragment",
		entryPoint: "main",
		label: "WebGLIblPrefilter",
		sourceKind: "builtin-environment",
	});

	assert.equal(compiledWebgpuIbl.hasErrors, false);
	assert.equal(compiledWebglIbl.hasErrors, false);
	for (const compiled of [compiledWebgpuIbl, compiledWebglIbl]) {
		const decodeCalls = compiled.code.match(/\bsrgbToLinear\s*\(/g)?.length ?? 0;
		const declarations = compiled.code.match(/\b(?:fn|vec3)\s+srgbToLinear\s*\(/g)?.length ?? 0;
		assert.equal(decodeCalls, declarations, "native samples must not be decoded twice");
		assert.doesNotMatch(compiled.code, /\b(?:sourceIsLinear|uSourceIsLinear|isLinear)\b/);
	}
}

async function testWebGPUSharedNumericalConstants() {
	ShaderSource.clearCache();
	const constants = await ShaderSource.load(webgpuDirectiveConstantsShader);
	const particleSimulation = readShaderFile("./webgpu/particles/simulation.wgsl");
	const ssao = readShaderFile("./webgpu/postprocess/ssao.wgsl");
	const compileStage = new ShaderBackendCompileStage({
		runtime: new ShaderRuntime({ mode: "strict" }),
		profile: WEBGPU_TEST_PROFILE,
		mode: "strict",
	});
	const compiledParticleSimulation = compileStage.compile({
		code: particleSimulation,
		language: "wgsl",
		stage: "compute",
		entryPoint: "simulateMain",
		label: "WebGPUParticleSimulation",
		sourceKind: "unknown",
	});
	const compiledSsao = compileStage.compile({
		code: ssao,
		language: "wgsl",
		stage: "compute",
		entryPoint: "csRaw",
		label: "WebGPUSsao",
		sourceKind: "postprocess",
	});

	assert.ok(constants.source.code.includes("const PI_SQUARED: f32 = 9.86960440109;"));
	assert.ok(constants.source.code.includes("const GOLDEN_RATIO_CONJUGATE: f32 = 0.61803398875;"));
	assert.ok(
		constants.source.code.includes("const STEFAN_BOLTZMANN_CONSTANT: f32 = 5.670374419e-8;")
	);
	assert.ok(particleSimulation.includes("#import <ignis/webgpu/constants>"));
	assert.ok(particleSimulation.includes("nextRandom(seed) * TWO_PI"));
	assert.ok(!particleSimulation.includes("6.28318530718"));
	assert.ok(!ssao.includes("const GOLDEN_RATIO_CONJUGATE"));
	assert.equal(compiledParticleSimulation.hasErrors, false);
	assert.equal(compiledSsao.hasErrors, false);
}

function testCompositeResultsAreCloned() {
	ShaderSource.clearCache();
	return ShaderSource.load(webgpuDirectiveSrgbShader).then((first) => {
		first.source.sourceMap.segments[0].sourcePath = "mutated";
		return ShaderSource.load(webgpuDirectiveSrgbShader).then((second) => {
			assert.notEqual(second.source.sourceMap.segments[0].sourcePath, "mutated");
		});
	});
}

function testSyncLoadPopulatesPreparedCache() {
	ShaderSource.clearCache();

	assert.equal(ShaderSource.has(webgpuUtilityMipmapBlitShader), false);
	const source = ShaderSource.getSync(webgpuUtilityMipmapBlitShader);

	assert.ok(source.source.code.includes("fn vsMain"));
	assert.equal(ShaderSource.has(webgpuUtilityMipmapBlitShader), true);
	assert.equal(ShaderSource.get(webgpuUtilityMipmapBlitShader).source.code, source.source.code);
}

async function testBrowserSyncSourcesWithoutPreparation() {
	const esbuild = createRequire(import.meta.resolve("vite"))("esbuild");
	const bundle = await esbuild.build({
		stdin: {
			contents: [
				'export { ShaderSource } from "./src/shaders/ShaderSource";',
				'export { webglDirectiveAnimationShader } from "./src/shaders/webgl/sources";',
				'export { webgpuUtilityMipmapBlitShader } from "./src/shaders/webgpu/sources";',
			].join("\n"),
			resolveDir: REPO_ROOT,
		},
		bundle: true,
		write: false,
		platform: "browser",
		format: "iife",
		globalName: "shaderFixture",
		loader: { ".glsl": "text", ".wgsl": "text" },
		logLevel: "silent",
	});
	const context = {};
	runInNewContext(bundle.outputFiles[0].text, context);
	const {
		ShaderSource: sources,
		webglDirectiveAnimationShader: animation,
		webgpuUtilityMipmapBlitShader: mipmap,
	} = context.shaderFixture;
	for (const [scope, definition] of [["webgl", animation], ["webgpu", mipmap]]) {
		assert.equal(sources.has(definition), false);
		const result = sources.getSync(definition);
		assert.equal(result.source.code, readShaderFile(definition.path));
		assert.equal(result.source.sourceMap.segments[0].sourcePath, definition.path);
		assert.equal(sources.get(definition).source.code, result.source.code);
		sources.clearCache(scope);
		assert.equal(sources.getSync(definition).source.code, result.source.code);
		sources.clearCache(scope);
		assert.equal((await sources.load(definition)).source.code, result.source.code);
	}
}

async function testCustomAsyncLoaderOverridesBuiltInSource() {
	ShaderSource.configure({
		loader: async (descriptor) => {
			assert.equal(descriptor.path, "./webgpu/directives/srgb.wgsl");
			return "struct DirectionalLightData { value: f32, };";
		},
		preferCustomLoader: true,
	});

	try {
		const source = (await ShaderSource.load(webgpuDirectiveSrgbShader)).source;
		assert.equal(source.code, "struct DirectionalLightData { value: f32, };");
	} finally {
		ShaderSource.resetConfiguration();
	}
}

async function testCustomLoaderFailureFallsBackToBuiltIns() {
	ShaderSource.configure({
		loader: async () => {
			throw new Error("custom loader unavailable");
		},
	});

	try {
		const source = (await ShaderSource.load(webgpuDirectiveSrgbShader)).source;
		assert.ok(source.code.includes("fn srgbToLinear"));
	} finally {
		ShaderSource.resetConfiguration();
	}
}

function testCustomSyncLoaderOverridesBuiltInSource() {
	ShaderSource.configure({
		syncLoader: (descriptor) =>
			descriptor.path === "./webgpu/utility/mipmapBlit.wgsl" ?
				"@compute @workgroup_size(1) fn csMain() {}"
			:	undefined,
		preferCustomLoader: true,
	});

	try {
		const source = ShaderSource.getSync(webgpuUtilityMipmapBlitShader);
		assert.equal(source.source.code, "@compute @workgroup_size(1) fn csMain() {}");
	} finally {
		ShaderSource.resetConfiguration();
	}
}

function testMissingCustomSyncLoaderReportsClearError() {
	ShaderSource.configure({
		loader: async () => "unused",
		preferCustomLoader: true,
	});

	try {
		assert.throws(
			() => ShaderSource.getSync(webgpuUtilityMipmapBlitShader),
			/requires a syncLoader/
		);
	} finally {
		ShaderSource.resetConfiguration();
	}
}

function testClearCacheDoesNotTouchShaderRuntime() {
	ShaderSource.clearCache();
	const runtime = new ShaderRuntime({ mode: "warn" });
	const request = {
		code: "fn main() -> void {}",
		language: "wgsl",
		stage: "compute",
		entryPoint: "main",
		label: "shader-source-cache-isolation",
	};

	runtime.process(request);
	runtime.process(request);
	const before = runtime.getCacheStats("sync");
	ShaderSource.clearCache();
	const after = runtime.getCacheStats("sync");

	assert.equal(before.size, after.size);
	assert.equal(before.hits, after.hits);
}

async function testWebGLDepthAndShadowArtifacts() {
	const depthSpecialization = {
		alphaMask: true,
		baseMap: true,
		skinProfile: "skin8",
		morphPosition: true,
	};
	const shadowSpecialization = {
		skinProfile: "skin4",
		morphPosition: true,
	};
	const [depth, shadow] = await Promise.all([
		ShaderSource.load(webglSceneDepthShader, {
			specialization: depthSpecialization,
		}),
		ShaderSource.load(webglShadowDepthShader, {
			specialization: shadowSpecialization,
		}),
	]);
	assert.equal(depth.kind, "program");
	assert.match(depth.stages.vertex.code, /IGNIS_WEBGL_SKIN_INFLUENCES 8/);
	assert.match(depth.stages.fragment.code, /WEBGL_DEPTH_ALPHA_MASK 1/);
	assert.match(shadow.stages.vertex.code, /IGNIS_WEBGL_SKIN_INFLUENCES 4/);
	assert.doesNotMatch(shadow.stages.vertex.code, /__IGNIS_WEBGL_ANIMATION_DEFINES__/);
	assert.notEqual(depth.identity, shadow.identity);
}

function testShaderManifestValidation() {
	const profile = {
		baseId: "test-base",
		revision: 1,
		includes: [],
		overlay: {
			id: "test-overlay",
			includeId: "test/constants",
			sourcePath: "runtime://test/constants",
			parameters: { type: "record", fields: {} },
			defines: {},
		},
	};
	const base = {
		backend: "webgpu",
		language: "wgsl",
		assets: { main: { path: "./webgpu/test.wgsl" } },
		profile,
	};
	assert.throws(
		() => validateShaderBackendManifest({
			...base,
			sources: {
				broken: { kind: "module", sourceKind: "unknown", source: { asset: "missing" } },
			},
		}),
		/unknown asset "missing"/,
	);
	assert.throws(
		() => validateShaderBackendManifest({
			...base,
			sources: {
				a: { kind: "module", sourceKind: "unknown", source: { source: "b" } },
				b: { kind: "module", sourceKind: "unknown", source: { source: "a" } },
			},
		}),
		/composition cycle/,
	);
	assert.throws(
		() => validateShaderBackendManifest({
			...base,
			sources: {
				broken: {
					kind: "module",
					sourceKind: "unknown",
					source: {
						when: { unsupported: true },
						then: { asset: "main" },
					},
				},
			},
		}),
		/Unsupported shader manifest expression/,
	);
}

function testShaderManifestIdentityUsesNormalizedCanonicalParameters() {
	const definition = {
		kind: "module",
		sourceKind: "unknown",
		parameters: {
			type: "record",
			fields: {
				zeta: { type: "integer", default: 3, min: 0, max: 7 },
				nested: {
					type: "record",
					fields: {
						toggle: { type: "boolean", default: false },
						mode: {
							type: "enum",
							values: ["a", "b"],
							default: "a",
						},
					},
				},
			},
		},
		source: { asset: "main" },
	};
	const first = resolveShaderSourceRequest("test", definition, {
		zeta: 99,
		nested: { toggle: true, mode: "b", ignored: true },
	});
	const second = resolveShaderSourceRequest("test", definition, {
		nested: { mode: "b", toggle: true },
		zeta: 7,
	});

	assert.deepEqual(first.parameters, {
		nested: { mode: "b", toggle: true },
		zeta: 7,
	});
	assert.equal(first.identity, second.identity);
	assert.equal(
		first.identity,
		'test|{"nested":{"mode":"b","toggle":true},"zeta":7}',
	);
}

function readShaderFile(shaderPath) {
	return readFileSync(path.join(SHADER_ROOT, shaderPath), "utf8").replace(/\r\n/g, "\n");
}

function readMappedShaderFile(shaderPath) {
	return createInlineCompositeShaderSource(readShaderFile(shaderPath), shaderPath);
}

async function testRawFileImporterUsesOriginalPath() {
	const originalIsNodeRuntime = Platform.isNodeRuntime;
	Platform.isNodeRuntime = () => false;
	ShaderSource.clearCache();
	try {
		const path = "./webgpu/postprocess/toneMapping.wgsl";
		const source = await ShaderSource.loadFile(
			() => import("../../../src/shaders/webgpu/postprocess/toneMapping.wgsl?raw"),
			"webgpu.postprocess.toneMapping", path, "postprocess",
		);
		assert.equal(source.source.code, readShaderFile(path));
		assert.equal(source.source.sourceMap.segments[0].sourcePath, path);
		assert.equal(source.sourceKind, "postprocess");
	} finally {
		Platform.isNodeRuntime = originalIsNodeRuntime;
		ShaderSource.clearCache();
	}
}

function testPostProcessShaderConstantsMatchCPUContract() {
	const compactWGSLFXAA = readShaderFile("./webgpu/postprocess/fxaa.wgsl").replace(/\s+/g, "");
	const quality = FXAA_QUALITY
		.map((value) => value.toFixed(1))
		.join(",");
	assert.ok(
		compactWGSLFXAA.includes(
			`array<f32,${FXAA_QUALITY.length}>(${quality})`,
		),
	);
	const compactGLSLFXAA = readShaderFile("./webgl/postprocess/fxaaFragment.glsl").replace(/\s+/g, "");
	assert.ok(
		compactGLSLFXAA.includes(
			`constfloatIGNIS_FXAA_EDGE_THRESHOLD_MIN=${FXAA_EDGE_THRESHOLD_MIN};`,
		),
	);
	const compactVolumetric = readShaderFile("./webgpu/postprocess/volumetric.wgsl").replace(/\s+/g, "");
	assert.ok(
		compactVolumetric.includes(
			`constIGNIS_VOLUMETRIC_SIGMA_T_SCALE:f32=${VOLUMETRIC_SIGMA_T_SCALE};`,
		),
	);
}

function testShadowSamplingRotationIsSpatiallyStable() {
	const shadowSources = [
		readShaderFile("./webgpu/common/utils.wgsl"),
		readShaderFile("./webgl/scene/fragmentShadows.glsl"),
	];
	for (const source of shadowSources) {
		assert.equal(source.includes("floor(texelPosition)"), false);
		assert.match(source, /ShadowFilterDiskSample/i);
		assert.match(source, /ShadowSearchDiskSample/i);
	}
}

async function run() {
	testWebGLVariantKeysObserveMutableDescriptors();
	testWebGLNormalizedVariantsAreImmutableSnapshots();
	testShaderSourceTypes();
	testNodeShaderSourceLoading();
	await testLoadsRawAndCompositeParts();
	await testConcurrentLoadsShareResultCache();
	await testRawFileAndCompositionCannotShareAnArtifact();
	await testFileIdentityConflictsDuringAndAfterLoad();
	await testSyncLoaderCannotReplaceAnotherDefinitionStartedDuringItsRead();
	await testCompositionsRespectManifestAndNestedSourceOwnership();
	await testCompositionEntriesShareNestedModulesWithoutPreparingThem();
	await testStandaloneCompositionValidationBeforeReadingAssets();
	await testClearingAndReconfiguringIsolatesPendingLoads();
	await testRejectedSourceCanBeRetried();
	await testGetRequiresPrepare();
	await testWebGLSceneVariants();
	await testWebGLScenePrunedVariant();
	await testWebGLPhongSceneVariantIncludesMaterialBlock();
	await testWebGLPBRSceneVariantCompilesExactUniformBlocks();
	await testWebGPUCompositeIncludesSharedParts();
	testWebGPUFogCompilesWithoutSharedIncludes();
	testWebGLFogCompilesWithoutSharedIncludes();
	await testWebGPUAnimationConsumers();
	testGpuColorConsumersUseNativeDecoding();
	await testWebGPUSharedNumericalConstants();
	await testCompositeResultsAreCloned();
	testSyncLoadPopulatesPreparedCache();
	await testBrowserSyncSourcesWithoutPreparation();
	await testCustomAsyncLoaderOverridesBuiltInSource();
	await testCustomLoaderFailureFallsBackToBuiltIns();
	testCustomSyncLoaderOverridesBuiltInSource();
	testMissingCustomSyncLoaderReportsClearError();
	testClearCacheDoesNotTouchShaderRuntime();
	await testWebGLDepthAndShadowArtifacts();
	testShaderManifestValidation();
	testShaderManifestIdentityUsesNormalizedCanonicalParameters();
	testPostProcessShaderConstantsMatchCPUContract();
	testShadowSamplingRotationIsSpatiallyStable();
	await testRawFileImporterUsesOriginalPath();
	console.log("ShaderSource tests passed");
}

run().catch((error) => {
	console.error(error);
	process.exitCode = 1;
});
