import assert from "node:assert/strict";
import fs from "node:fs";
import { syncBuiltinESMExports } from "node:module";

const shaderRoot = new URL("../../../../src/shaders/", import.meta.url);
const readFileSync = fs.readFileSync;
const syncReads = [];
fs.readFileSync = (file, ...args) => {
	if (/\.(?:glsl|wgsl)$/.test(String(file))) syncReads.push(String(file));
	return readFileSync(file, ...args);
};
syncBuiltinESMExports();

await import("../../../../src/index.ts");
const { ShaderSource } = await import("../../../../src/shaders/ShaderSource.ts");
const { webglDirectiveAnimationShader } = await import("../../../../src/shaders/webgl/sources.ts");
const { webgpuDirectiveSrgbShader } = await import("../../../../src/shaders/webgpu/sources.ts");
const { loadShader } = await import("./runtime_shader_path.ts");
assert.deepEqual(syncReads, []);

for (const definition of [webglDirectiveAnimationShader, webgpuDirectiveSrgbShader]) {
	const artifact = await ShaderSource.load(definition);
	assert.equal(artifact.source.code, await fs.promises.readFile(new URL(definition.path, shaderRoot), "utf8"));
}
for (const path of ["./webgpu/utility/mipmapBlit.wgsl", "./webgpu/postprocess/denoise.wgsl"]) {
	const artifact = await loadShader(path);
	assert.equal(artifact.source.code, await fs.promises.readFile(new URL(path, shaderRoot), "utf8"));
}
assert.deepEqual(syncReads, []);
