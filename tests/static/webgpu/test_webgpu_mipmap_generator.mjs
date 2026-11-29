import assert from "node:assert/strict";

import { Texture } from "../../../src/core/Texture.ts";
import { TextureFormat } from "../../../src/core/TextureFormat.ts";
import { ShaderSource } from "../../../src/shaders/ShaderSource.ts";
import { TextureUsage } from "../../../src/backends/types.ts";
import { WEBGPU_TEXTURE_SLOT } from "../../../src/backends/webgpu/constants.ts";
import { WebGPUMipmapGenerator } from "../../../src/backends/webgpu/WebGPUMipmapGenerator.ts";
import { WebGPUTextureRegistry } from "../../../src/backends/webgpu/WebGPUTextureRegistry.ts";

import { FakeWebGPUBackend } from "../../helpers/fakes.mjs";

async function waitForCondition(predicate, message, count = 32) {
	for (let i = 0; i < count; i++) {
		if (predicate()) {
			return;
		}
		await Promise.resolve();
		await new Promise((resolve) => setTimeout(resolve, 0));
	}
	assert.ok(predicate(), message);
}

async function testRegistryAutoGeneratesMipmapChainForMipmapMinFilter() {
	const backend = new FakeWebGPUBackend();
	const registry = new WebGPUTextureRegistry(backend);
	const texture = new Texture({
		data: new Uint8ClampedArray(8 * 4 * 4).fill(255),
		width: 8,
		height: 4,
		colorSpace: "sRGB",
	});
	texture.minFilter = "LinearMipmapLinear";

	registry.getTextureForSlot(texture, WEBGPU_TEXTURE_SLOT.BASE_COLOR);
	await waitForCondition(
		() => backend.recordedRenderPasses.length === 3,
		"Expected async mipmap generation to record all mip passes"
	);

	assert.equal(backend.createTextureCalls[0].mipLevelCount, 4);
	assert.ok(
		(backend.createTextureCalls[0].usage & TextureUsage.RenderAttachment) !==
			0
	);
	assert.equal(backend.textureWrites.length, 1);
	assert.equal(backend.recordedRenderPasses.length, 3);
	assert.deepEqual(
		backend.textureViews.map((view) => view.desc.baseMipLevel),
		[0, 1, 2, 3]
	);
	assert.equal(backend.submits, 1);
	assert.equal(backend.bindingGroupDestroyCalls, 3);

	registry.destroy();
}

function testRegistryKeepsExplicitMipmapsAuthoritative() {
	const backend = new FakeWebGPUBackend();
	const registry = new WebGPUTextureRegistry(backend);
	const texture = new Texture({
		data: new Uint8ClampedArray(8 * 4 * 4).fill(255),
		width: 8,
		height: 4,
		colorSpace: "sRGB",
	});
	texture.mipmaps = [
		texture.data,
		new Uint8ClampedArray(4 * 2 * 4).fill(128),
		new Uint8ClampedArray(2 * 1 * 4).fill(64),
	];
	texture.minFilter = "LinearMipmapLinear";

	registry.getTextureForSlot(texture, WEBGPU_TEXTURE_SLOT.BASE_COLOR);

	assert.equal(backend.createTextureCalls[0].mipLevelCount, 3);
	assert.equal(
		(backend.createTextureCalls[0].usage & TextureUsage.RenderAttachment),
		0
	);
	assert.equal(backend.textureWrites.length, 3);
	assert.equal(backend.recordedRenderPasses.length, 0);

	registry.destroy();
}

function testRegistrySkipsUnsupportedMipmapFormat() {
	const backend = new FakeWebGPUBackend();
	const registry = new WebGPUTextureRegistry(backend);
	const texture = new Texture({
		data: new Float32Array(4 * 4 * 4).fill(1),
		width: 4,
		height: 4,
		format: TextureFormat.RGBA32Float,
		colorSpace: "HDR",
	});
	texture.minFilter = "LinearMipmapLinear";

	registry.getTextureForSlot(texture, WEBGPU_TEXTURE_SLOT.BASE_COLOR);

	assert.equal(backend.createTextureCalls[0].mipLevelCount, 1);
	assert.equal(
		(backend.createTextureCalls[0].usage & TextureUsage.RenderAttachment),
		0
	);
	assert.equal(backend.textureWrites.length, 1);
	assert.equal(backend.recordedRenderPasses.length, 0);

	registry.destroy();
}

async function testGeneratorCachesPipelinePerFormat() {
	const backend = new FakeWebGPUBackend();
	const generator = new WebGPUMipmapGenerator(backend);
	const usage =
		TextureUsage.TextureBinding |
		TextureUsage.CopyDst |
		TextureUsage.RenderAttachment;
	const textureA = backend.createTexture({
		width: 8,
		height: 8,
		format: TextureFormat.RGBA8Unorm,
		usage,
		mipLevelCount: 4,
		label: "MipA",
	});
	const textureB = backend.createTexture({
		width: 4,
		height: 4,
		format: TextureFormat.RGBA8Unorm,
		usage,
		mipLevelCount: 3,
		label: "MipB",
	});

	assert.equal(
		await generator.generate(textureA, TextureFormat.RGBA8Unorm, 4),
		true
	);
	assert.equal(backend.renderPipelines.length, 1);
	assert.equal(
		await generator.generate(textureB, TextureFormat.RGBA8Unorm, 3),
		true
	);
	assert.equal(backend.renderPipelines.length, 1);
	assert.equal(backend.recordedRenderPasses.length, 5);
	assert.equal(backend.bindingGroupDestroyCalls, 5);

	generator.destroy();
}

async function testGeneratorCoalescesConcurrentPipelineCreation() {
	const backend = new FakeWebGPUBackend();
	const generator = new WebGPUMipmapGenerator(backend);
	const usage =
		TextureUsage.TextureBinding |
		TextureUsage.CopyDst |
		TextureUsage.RenderAttachment;
	const textureA = backend.createTexture({
		width: 8,
		height: 8,
		format: TextureFormat.RGBA8Unorm,
		usage,
		mipLevelCount: 4,
		label: "ConcurrentMipA",
	});
	const textureB = backend.createTexture({
		width: 4,
		height: 4,
		format: TextureFormat.RGBA8Unorm,
		usage,
		mipLevelCount: 3,
		label: "ConcurrentMipB",
	});

	const results = await Promise.all([
		generator.generate(textureA, TextureFormat.RGBA8Unorm, 4),
		generator.generate(textureB, TextureFormat.RGBA8Unorm, 3),
	]);

	assert.deepEqual(results, [true, true]);
	assert.equal(backend.shaderModules.length, 1);
	assert.equal(backend.renderPipelines.length, 1);
	assert.equal(backend.recordedRenderPasses.length, 5);
	assert.equal(backend.bindingGroupDestroyCalls, 5);

	generator.destroy();
}

async function testAsyncShaderReadCanRetryAndBeInvalidated() {
	const backend = new FakeWebGPUBackend();
	let generator = new WebGPUMipmapGenerator(backend);
	const formats = [TextureFormat.RGBA8Unorm, TextureFormat.BGRA8Unorm];
	const textures = formats.map((format) => backend.createTexture({
		width: 2, height: 2, format, mipLevelCount: 2,
		usage: TextureUsage.TextureBinding | TextureUsage.RenderAttachment,
	}));
	const generate = (index) => generator.generate(textures[index], formats[index], 2);
	const pendingRead = Promise.withResolvers();
	let reads = 0;
	ShaderSource.configure({
		preferCustomLoader: true,
		loader: async ({ path }) => {
			assert.equal(path, "./webgpu/utility/mipmapBlit.wgsl");
			if (++reads === 1) throw new Error("temporary mipmap read failure");
			return pendingRead.promise;
		},
	});
	try {
		await assert.rejects(generate(0), /temporary mipmap read failure/);
		const pending = Promise.all([generate(0), generate(1)]);
		await waitForCondition(() => reads === 2, "Expected one shared retry");
		assert.equal(backend.shaderModules.length, 0);
		generator.destroy();
		pendingRead.resolve("// mipmap test source");
		assert.deepEqual(await pending, [false, false]);
		assert.equal(backend.shaderModules.length, 0);
		assert.equal(backend.samplers.length, 0);

		generator = new WebGPUMipmapGenerator(backend);
		assert.deepEqual(await Promise.all([generate(0), generate(1)]), [true, true]);
		assert.equal(reads, 2);
		assert.equal(backend.shaderModules.length, 1);
		assert.equal(backend.shaderModules[0].desc.code, "// mipmap test source");
		assert.equal(backend.renderPipelines.length, 2);
	} finally {
		pendingRead.resolve("// mipmap test source");
		generator.destroy();
		ShaderSource.configure({});
	}
}

async function run() {
	await testRegistryAutoGeneratesMipmapChainForMipmapMinFilter();
	testRegistryKeepsExplicitMipmapsAuthoritative();
	testRegistrySkipsUnsupportedMipmapFormat();
	await testGeneratorCachesPipelinePerFormat();
	await testGeneratorCoalescesConcurrentPipelineCreation();
	await testAsyncShaderReadCanRetryAndBeInvalidated();
	console.log("WebGPU mipmap generator tests passed");
}

run();
