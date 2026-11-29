import assert from "node:assert/strict";
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";
import { build } from "vite";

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
		plugins: [{
			name: "shader-tree-shaking",
			resolveId(id) { if (id === entry) return "\0" + id; },
			load(id) { if (id === "\0" + entry) return source; },
		}],
		build: { write: false, rollupOptions: { input: entry } },
	});
	return result.output.filter((chunk) => chunk.type === "chunk")
		.flatMap((chunk) => Object.keys(chunk.modules));
}

for (const entrySource of [
	bloomOnly,
	'import { BloomPass, Renderer, WebGLBackend, WebGPUBackend } from "/src/index.ts";' +
		'globalThis.fixture = [new BloomPass(), Renderer, WebGLBackend, WebGPUBackend];',
]) {
	const modules = await buildEntry(entrySource);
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
		assert.ok(modules.some((id) => id.endsWith("/mipmapBlit.wgsl?raw")));
		assert.ok(modules.some((id) => id.endsWith("/common/animation.glsl?raw")));
	}
}

const sharedAssets = await buildEntry(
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
