import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { runInNewContext } from "node:vm";
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";
import { build } from "vite";

import { shaderFileEsbuildPlugin, shaderFileVitePlugin } from "../../../scripts/shaderFilePlugins.mjs";

const root = fileURLToPath(new URL("../../../", import.meta.url)).replaceAll("\\", "/");
const entry = "virtual:shader-tree-shaking";
const bloomOnly = 'import { BloomPass } from "/src/index.ts";' +
	'globalThis.fixture = new BloomPass();';
const bloomShaderModules = [
	"webgl/postprocess/bloomFragment.glsl?raw",
	"webgpu/postprocess/bloom.wgsl?raw",
];

async function buildEntry(source) {
	const result = await build({
		root,
		configFile: false,
		publicDir: false,
		logLevel: "error",
		worker: { format: "es" },
		plugins: [shaderFileVitePlugin(), {
			name: "shader-tree-shaking",
			resolveId(id) { if (id === entry) return "\0" + id; },
			load(id) { if (id === "\0" + entry) return source; },
		}],
		build: { write: false, rollupOptions: { input: entry } },
	});
	const chunks = result.output.filter((chunk) => chunk.type === "chunk");
	return {
		modules: chunks.flatMap((chunk) => Object.keys(chunk.modules)),
		lazyEntries: chunks.filter((chunk) => chunk.isDynamicEntry).map((chunk) => chunk.facadeModuleId),
	};
}

for (const entrySource of [
	bloomOnly,
	'import { BloomPass, Renderer, WebGLBackend, WebGPUBackend } from "/src/index.ts";' +
		'globalThis.fixture = [new BloomPass(), Renderer, WebGLBackend, WebGPUBackend];',
]) {
	const { modules, lazyEntries } = await buildEntry(entrySource);
	const excluded = /\/(?:ssr|fog|fogFragment|denoise)\.(wgsl|glsl)\?raw$|embedded(?:Sync)?ShaderSources/;
	assert.deepEqual(modules.filter((id) => excluded.test(id)), []);
	assert.equal(modules.filter((id) => /\/webgpu\/postprocess\/bloom\.wgsl\?raw$/.test(id)).length, 1);
	assert.equal(modules.filter((id) => /\/webgl\/postprocess\/bloomFragment\.glsl\?raw$/.test(id)).length, 1);
	if (entrySource === bloomOnly) {
		const shaderModules = modules.filter((id) => id.endsWith("?raw"))
			.map((id) => id.split("/src/shaders/").at(-1))
			.sort();
		assert.deepEqual(shaderModules, bloomShaderModules);
	}
	if (entrySource.includes("WebGPUBackend")) {
		assert.equal(modules.filter((id) => id.endsWith("/presentVertex.glsl?raw")).length, 1);
		assert.ok(lazyEntries.some((id) => id?.endsWith("/webgpu/utility/mipmapBlit.wgsl?raw")));
		assert.ok(lazyEntries.some((id) => id?.endsWith("/webgl/common/animation.glsl?raw")));
	}
}

const { modules: sharedAssets } = await buildEntry(
	'import { BloomPass, FastApproximateAntiAliasingPass } from "/src/index.ts";' +
	'globalThis.fixture = [new BloomPass(), new FastApproximateAntiAliasingPass()];',
);
assert.equal(sharedAssets.filter((id) => id.endsWith("/presentVertex.glsl?raw")).length, 0);
assert.ok(sharedAssets.some((id) => id.endsWith("/fxaaFragment.glsl?raw")));

const esbuild = createRequire(import.meta.resolve("vite"))("esbuild");
async function buildMinifiedEntry(entrySource) {
	const result = await esbuild.build({
		stdin: {
			contents: entrySource.replace('"/src/index.ts"', '"./src/index.ts"'),
			resolveDir: root,
		},
		bundle: true,
		write: false,
		minify: true,
		plugins: [shaderFileEsbuildPlugin()],
		metafile: true,
		platform: "browser",
		format: "esm",
		loader: { ".glsl": "text", ".wgsl": "text" },
		logLevel: "silent",
	});
	const modules = Object.values(result.metafile.outputs)
		.flatMap((output) => Object.entries(output.inputs))
		.filter(([, input]) => input.bytesInOutput > 0)
		.map(([id]) => id.replaceAll("\\", "/"));
	const rawModules = modules.filter((id) => id.endsWith("?raw"))
		.map((id) => id.split("src/shaders/").at(-1))
		.sort();
	return { code: result.outputFiles[0].text, modules, rawModules };
}

const bloom = await buildMinifiedEntry(bloomOnly);
assert.match(bloom.code, /fn csDownsample\(/);
assert.match(bloom.code, /uniform vec4 uBloomParams/);
assert.deepEqual(bloom.rawModules, bloomShaderModules);

const fog = await buildMinifiedEntry(
	'import { FogPass } from "/src/index.ts"; globalThis.fixture = new FogPass();',
);
assert.deepEqual(fog.rawModules, [
	"webgl/postprocess/fogFragment.glsl?raw",
	"webgpu/postprocess/fog.wgsl?raw",
]);

const vector = await buildMinifiedEntry(
	'import { Vector2 } from "/src/index.ts"; globalThis.fixture = new Vector2();',
);
assert.deepEqual(vector.rawModules, []);
assert.deepEqual(vector.modules.filter((id) => /src\/shaders\/Shader(?:Manifest|Source)\.ts$/.test(id)), []);
for (const [name, { code }] of [["BloomPass", bloom], ["FogPass", fog], ["Vector2", vector]]) {
	for (const marker of [
		"__WEBGL_MATERIAL_CLEARCOAT_UNIFORMS__", "<webgpu-scene-part>",
		"ignis/webgl-profile-base", "ignis/webgpu-profile-base",
	]) {
		assert.ok(!code.includes(marker), `${name} retained manifest data: ${marker}`);
	}
}

const reflections = await buildMinifiedEntry(
	'import { ScreenSpaceReflectionsPass } from "/src/index.ts";' +
	'globalThis.fixture = new ScreenSpaceReflectionsPass();',
);
assert.deepEqual(reflections.rawModules, [
	"webgpu/common/lightData.wgsl?raw",
	"webgpu/postprocess/denoise.wgsl?raw",
	"webgpu/postprocess/ssr.wgsl?raw",
]);

// Execute the browser loader without Node filesystem access or a global shader registry.
async function bundleViteFixture(entry) {
	const result = await build({
		root, configFile: false, publicDir: false, logLevel: "silent",
		plugins: [shaderFileVitePlugin()],
		build: { write: false, lib: { entry, name: "fixture", formats: ["iife"] } },
	});
	return result[0].output[0].code;
}

async function bundleEsbuildFixture(entry) {
	const result = await esbuild.build({
		entryPoints: [entry], bundle: true, write: false, platform: "browser",
		format: "iife", globalName: "fixture", loader: { ".wgsl": "text" },
		plugins: [shaderFileEsbuildPlugin()], logLevel: "silent",
	});
	return result.outputFiles[0].text;
}

const fixture = fileURLToPath(new URL("./fixtures/bundled_shader_file.ts", import.meta.url));
const runtimePath = fileURLToPath(new URL("./fixtures/runtime_shader_path.ts", import.meta.url));
const path = "./webgpu/postprocess/denoise.wgsl";
const expected = readFileSync(new URL("../../../src/shaders/" + path, import.meta.url), "utf8");
for (const bundle of [bundleViteFixture, bundleEsbuildFixture]) {
	await assert.rejects(bundle(runtimePath), /Expected a literal shader path/);
	const code = await bundle(fixture);
	const context = { URL, document: { baseURI: "https://example.test/" } };
	runInNewContext(code, context);
	assert.equal(context.fixture.callUnrelated({ loadFile: (path) => path }), "unrelated.txt");
	const artifact = await context.fixture.loadDenoise();
	assert.equal(artifact.source.code.replaceAll("\r\n", "\n"), expected.replaceAll("\r\n", "\n"));
	assert.equal(artifact.source.sourceMap.segments[0].sourcePath, path);
	assert.equal(artifact.sourceKind, "postprocess");
}
