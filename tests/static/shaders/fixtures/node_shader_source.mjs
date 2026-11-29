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
const { webgpuDirectiveSrgbShader, webgpuUtilityMipmapBlitShader } =
	await import("../../../../src/shaders/webgpu/sources.ts");
assert.deepEqual(syncReads, []);

for (const definition of [webglDirectiveAnimationShader, webgpuUtilityMipmapBlitShader]) {
	const file = new URL(definition.path, shaderRoot);
	assert.equal(ShaderSource.getSync(definition).source.code, readFileSync(file, "utf8"));
}
const source = await ShaderSource.load(webgpuDirectiveSrgbShader);
const srgbFile = new URL(webgpuDirectiveSrgbShader.path, shaderRoot);
assert.equal(source.source.code, readFileSync(srgbFile, "utf8"));
