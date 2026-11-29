import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";

import {
	WebGLFrameServiceTestHarness as WebGLFrameExecutor,
} from "../../helpers/webgl-frame-services.mjs";
import { Logger } from "../../../src/foundation/Logger.ts";
import { Matrix4 } from "../../../src/maths/Matrix4.ts";
import {
	FastApproximateAntiAliasingPass,
	GammaPass,
	ScreenSpaceAmbientOcclusionPass,
	TemporalAntiAliasingPass,
	ToneMappingPass,
	WebGLBloomImplementation,
} from "../../../src/postprocess/index.ts";
import { ShaderSource } from "../../../src/shaders/ShaderSource.ts";
import { WebGLProgramCompiler } from "../../../src/backends/webgl/WebGLProgramCompiler.ts";
import { createProgramCaptureGL } from "../../helpers/webgl-backend.mjs";
import {
	createPostProcessTestImplementations,
	createResolvedPostProcess,
} from "../../helpers/postprocess.mjs";
import { createTestDrawPacket } from "../helpers/drawPacket.mjs";

const testImplementations = createPostProcessTestImplementations();

function createExecutionContext(executor, request, implementation) {
	const resolvedImplementation = implementation ?? request.implementation ??
		testImplementations.get(request.pass, "webgl");
	request.implementation = resolvedImplementation;
	request.transients ??= {};
	request.gBuffer = {
		channels: {
			depth: {
				handle: { backend: "webgl", texture: executor._targets._sceneMotionTexture },
			},
			motion: {
				handle: { backend: "webgl", texture: executor._targets._sceneMotionTexture },
			},
			normal: {
				handle: { backend: "webgl", texture: executor._targets._sceneNormalTexture },
			},
		},
	};
	request.declaration = resolvedImplementation.describeExecution({
		backend: "webgl",
		frameContext: request.frameContext,
		postProcess: request.postProcess,
		gBuffer: request.gBuffer,
		width: executor._session.width,
		height: executor._session.height,
		options: request.options,
	});
	executor.beginPostProcessFrame();
	return executor.createPassExecutionContext(request);
}

function completeExecution(executor, request, result) {
	const completion = executor.completePostProcessPass(request, result);
	executor.endPostProcessFrame();
	return completion;
}

function testPostProcessColorDomainTracksSuccessfulPasses() {
	const executor = new WebGLFrameExecutor(createFXAATestGL());
	const toneMapping = new ToneMappingPass({ enabled: true });
	const gamma = new GammaPass({ enabled: true });
	const complete = (pass, ran) => {
		executor.beginPostProcessFrame();
		executor.completePostProcessPass({
			pass,
			declaration: { color: { access: "read-write", output: "preserve" } },
		}, { ran });
		executor.endPostProcessFrame();
	};

	executor._postProcess.setInitialColorDomain("scene-linear-hdr");
	complete(toneMapping, false);
	assert.equal(executor._postProcess.outputColorDomain, "scene-linear-hdr");
	complete(toneMapping, true);
	assert.equal(executor._postProcess.outputColorDomain, "display-linear");
	complete(toneMapping, true);
	assert.equal(
		executor._postProcess.outputColorDomain,
		"display-linear",
		"a mismatched color contract must not advance the domain",
	);
	complete(gamma, true);
	assert.equal(executor._postProcess.outputColorDomain, "display-encoded");
}

function createFXAATestGL() {
	const calls = [];
	return {
		calls,
		MAX_TEXTURE_SIZE: 0x0d33,
		MAX_RENDERBUFFER_SIZE: 0x84e8,
		FRAMEBUFFER: 0x8d40,
		COLOR_ATTACHMENT0: 0x8ce0,
		COLOR_ATTACHMENT1: 0x8ce1,
		COLOR_ATTACHMENT2: 0x8ce2,
		COLOR_ATTACHMENT3: 0x8ce3,
		COLOR_ATTACHMENT4: 0x8ce4,
		MAX_DRAW_BUFFERS: 0x8824,
		MAX_COLOR_ATTACHMENTS: 0x8cdf,
		NONE: 0,
		TEXTURE_2D: 0x0de1,
		TEXTURE0: 0x84c0,
		TEXTURE1: 0x84c1,
		TEXTURE2: 0x84c2,
		TEXTURE3: 0x84c3,
		TRIANGLES: 0x0004,
		CULL_FACE: 0x0b44,
		DEPTH_TEST: 0x0b71,
		BLEND: 0x0be2,
		SCISSOR_TEST: 0x0c11,
		LESS: 0x0201,
		LEQUAL: 0x0203,
		ZERO: 0,
		ONE: 1,
		SRC_ALPHA: 0x0302,
		ONE_MINUS_SRC_ALPHA: 0x0303,
		getParameter(parameter) {
			if (
				parameter === this.MAX_TEXTURE_SIZE ||
				parameter === this.MAX_RENDERBUFFER_SIZE
			) {
				return 4096;
			}
			if (
				parameter === this.MAX_DRAW_BUFFERS ||
				parameter === this.MAX_COLOR_ATTACHMENTS
			) {
				return 4;
			}
			return 0;
		},
		getExtension() {
			return null;
		},
		createVertexArray() {
			return {};
		},
		deleteVertexArray() {},
		deleteFramebuffer() {},
		deleteTexture() {},
		deleteRenderbuffer() {},
		bindFramebuffer(target, framebuffer) {
			calls.push({ name: "bindFramebuffer", target, framebuffer });
		},
		framebufferTexture2D(target, attachment, textarget, texture, level) {
			calls.push({
				name: "framebufferTexture2D",
				target,
				attachment,
				textarget,
				texture,
				level,
			});
		},
		drawBuffers(buffers) {
			calls.push({ name: "drawBuffers", buffers: [...buffers] });
		},
		viewport(x, y, width, height) {
			calls.push({ name: "viewport", x, y, width, height });
		},
		useProgram(program) {
			calls.push({ name: "useProgram", program });
		},
		bindVertexArray(vao) {
			calls.push({ name: "bindVertexArray", vao });
		},
		disable(cap) {
			calls.push({ name: "disable", cap });
		},
		enable(cap) {
			calls.push({ name: "enable", cap });
		},
		depthMask(flag) {
			calls.push({ name: "depthMask", flag });
		},
		depthFunc(func) {
			calls.push({ name: "depthFunc", func });
		},
		colorMask(r, g, b, a) {
			calls.push({ name: "colorMask", r, g, b, a });
		},
		blendFuncSeparate(srcRgb, dstRgb, srcAlpha, dstAlpha) {
			calls.push({
				name: "blendFuncSeparate",
				srcRgb,
				dstRgb,
				srcAlpha,
				dstAlpha,
			});
		},
		activeTexture(unit) {
			calls.push({ name: "activeTexture", unit });
		},
		bindTexture(target, texture) {
			calls.push({ name: "bindTexture", target, texture });
		},
		uniform1i(location, value) {
			calls.push({ name: "uniform1i", location, value });
		},
		uniform1f(location, value) {
			calls.push({ name: "uniform1f", location, value });
		},
		uniform2f(location, x, y) {
			calls.push({ name: "uniform2f", location, x, y });
		},
		uniform3f(location, x, y, z) {
			calls.push({ name: "uniform3f", location, x, y, z });
		},
		uniform4f(location, x, y, z, w) {
			calls.push({ name: "uniform4f", location, x, y, z, w });
		},
		uniform4fv(location, values) {
			calls.push({ name: "uniform4fv", location, values: Array.from(values) });
		},
		uniformMatrix4fv(location, transpose, values) {
			calls.push({
				name: "uniformMatrix4fv",
				location,
				transpose,
				values: Array.from(values),
			});
		},
		drawArrays(mode, first, count) {
			calls.push({ name: "drawArrays", mode, first, count });
		},
	};
}

function createFrameTargetTestGL(options = {}) {
	const frameStatuses =
		options.frameStatuses ?? [0x8cd5, 0x8cd5];
	let statusIndex = 0;
	let textureId = 0;
	let framebufferId = 0;
	let renderbufferId = 0;

	const createdTextures = [];
	const deletedTextures = [];
	const createdFramebuffers = [];
	const deletedFramebuffers = [];
	const createdRenderbuffers = [];
	const deletedRenderbuffers = [];
	const texImage2DCalls = [];

	return {
		MAX_TEXTURE_SIZE: 0x0d33,
		MAX_RENDERBUFFER_SIZE: 0x84e8,
		FRAMEBUFFER: 0x8d40,
		FRAMEBUFFER_COMPLETE: 0x8cd5,
		FRAMEBUFFER_INCOMPLETE_ATTACHMENT: 0x8cd6,
		RENDERBUFFER: 0x8d41,
		COLOR_ATTACHMENT0: 0x8ce0,
		COLOR_ATTACHMENT1: 0x8ce1,
		COLOR_ATTACHMENT2: 0x8ce2,
		COLOR_ATTACHMENT3: 0x8ce3,
		COLOR_ATTACHMENT4: 0x8ce4,
		MAX_DRAW_BUFFERS: 0x8824,
		MAX_COLOR_ATTACHMENTS: 0x8cdf,
		DEPTH_ATTACHMENT: 0x8d00,
		DEPTH_COMPONENT24: 0x81a6,
		TEXTURE_2D: 0x0de1,
		TEXTURE_MIN_FILTER: 0x2801,
		TEXTURE_MAG_FILTER: 0x2800,
		TEXTURE_WRAP_S: 0x2802,
		TEXTURE_WRAP_T: 0x2803,
		LINEAR: 0x2601,
		CLAMP_TO_EDGE: 0x812f,
		RGBA: 0x1908,
		RGBA8: 0x8058,
		RGBA16F: 0x881a,
		HALF_FLOAT: 0x140b,
		UNSIGNED_BYTE: 0x1401,
		createVertexArray() {
			return {};
		},
		deleteVertexArray() {},
		getParameter(parameter) {
			if (
				parameter === this.MAX_TEXTURE_SIZE ||
				parameter === this.MAX_RENDERBUFFER_SIZE
			) {
				return 4096;
			}
			if (
				parameter === this.MAX_DRAW_BUFFERS ||
				parameter === this.MAX_COLOR_ATTACHMENTS
			) {
				return options.materialGBufferLimit ?? 4;
			}
			return 0;
		},
		getExtension(name) {
			if (name === "EXT_color_buffer_float") {
				return options.floatExtension ? {} : null;
			}
			return null;
		},
		createTexture() {
			const texture = { id: `tex-${++textureId}` };
			createdTextures.push(texture);
			return texture;
		},
		deleteTexture(texture) {
			deletedTextures.push(texture);
		},
		createFramebuffer() {
			const framebuffer = { id: `fbo-${++framebufferId}` };
			createdFramebuffers.push(framebuffer);
			return framebuffer;
		},
		deleteFramebuffer(framebuffer) {
			deletedFramebuffers.push(framebuffer);
		},
		createRenderbuffer() {
			const renderbuffer = { id: `rbo-${++renderbufferId}` };
			createdRenderbuffers.push(renderbuffer);
			return renderbuffer;
		},
		deleteRenderbuffer(renderbuffer) {
			deletedRenderbuffers.push(renderbuffer);
		},
		bindTexture() {},
		texParameteri() {},
		texImage2D(_target, _level, internalFormat, width, height, _border, _format, type) {
			texImage2DCalls.push({ internalFormat, type, width, height });
		},
		bindRenderbuffer() {},
		renderbufferStorage() {},
		bindFramebuffer() {},
		framebufferTexture2D() {},
		framebufferRenderbuffer() {},
		drawBuffers() {},
		checkFramebufferStatus() {
			const index = Math.min(statusIndex, frameStatuses.length - 1);
			statusIndex++;
			return frameStatuses[index];
		},
		createdTextures,
		deletedTextures,
		createdFramebuffers,
		deletedFramebuffers,
		createdRenderbuffers,
		deletedRenderbuffers,
		texImage2DCalls,
	};
}

function createProgramCompilerStub(resources = {}, calls = []) {
	const warmupHandles = [];
	return {
		createFullscreenSlot(descriptor) {
			const slot = this.createSlot(descriptor);
			return { ...slot, tryGetAsync: slot.tryGet, warmupAsync: slot.warmup };
		},
		createSlot(descriptor) {
			const label = descriptor.label;
			let destroyed = false;
			const resolve = () => {
				assert.equal(destroyed, false);
				const resource = resources[label];
				return typeof resource === "function" ? resource() : resource ?? null;
			};
			return {
				label,
				get() {
					const resource = resolve();
					if (!resource) throw new Error(`Missing test program ${label}`);
					return resource;
				},
				tryGet: resolve,
				warmup() {
					calls.push(label);
					const handle = {
						label,
						isComplete: () => true,
						finalize: () => {},
					};
					warmupHandles.push(handle);
					return handle;
				},
				invalidate() {},
				destroy() {
					destroyed = true;
				},
			};
		},
		beginFrame() {},
		markWarmupHandles() {
			return warmupHandles.length;
		},
		collectWarmupHandlesSince(mark) {
			const handles = warmupHandles.slice(mark);
			warmupHandles.length = mark;
			return handles;
		},
		destroy() {},
	};
}

function captureWarnMessages(run) {
	const warnings = [];
	Logger.configure({
		level: "warn",
		sink: {
			warn: (...args) => {
				warnings.push(args.map((arg) => String(arg)).join(" "));
			},
		},
		resetOnceKeys: true,
	});
	try {
		run();
	} finally {
		Logger.reset();
	}
	return warnings;
}

async function testFXAAPassUsesLatestPostSourceAndRebindsPostTarget() {
	const gl = createFXAATestGL();
	const executor = new WebGLFrameExecutor(gl);
	const sceneColor = { id: "scene-color" };
	const taaHistory = { id: "taa-history" };
	const postColor = { id: "post-color" };
	const postFramebuffer = { id: "post-fbo" };
	const fullscreenVao = { id: "fullscreen-vao" };

	executor._programCompiler = createProgramCompilerStub({
		WebGLFXAAProgram: {
				program: { id: "fxaa-program" },
				uniforms: {
					sourceMap: { id: "uSourceMap" },
					texelSize: { id: "uTexelSize" },
				},
		},
	});
	executor._targets._sceneColorTexture = sceneColor;
	executor._targets._presentSourceTexture = taaHistory;
	executor._targets._postColorTexture = postColor;
	executor._targets._postFramebuffer = postFramebuffer;
	executor._fullscreen._vao = fullscreenVao;
	executor._session.width = 1280;
	executor._session.height = 720;

	const frameContext = {
		postProcess: createResolvedPostProcess(
			{ fxaa: { enabled: true } },
			"webgl"
		),
		transient: new Map(),
	};
	const pass = new FastApproximateAntiAliasingPass({ enabled: true });
	const request = {
		frameContext,
		postProcess: frameContext.postProcess,
		gBuffer: {},
		histories: {},
		pass,
		passId: "fxaa",
		options: frameContext.postProcess.getOptions("fxaa"),
	};
	const context = createExecutionContext(executor, request);
	const result = await testImplementations.get(pass, "webgl").execute(
		request,
		context
	);
	assert.deepEqual(result, { ran: true });
	completeExecution(executor, request, result);

	const attachmentWrite = gl.calls.find(
		(call) =>
			call.name === "framebufferTexture2D" &&
			call.attachment === gl.COLOR_ATTACHMENT0
	);
	assert.equal(attachmentWrite?.texture, postColor);

	const sourceBindCalls = gl.calls.filter(
		(call) => call.name === "bindTexture" && call.target === gl.TEXTURE_2D
	);
	const sourceBind = sourceBindCalls[sourceBindCalls.length - 1];
	assert.equal(sourceBind?.texture, taaHistory);

	assert.equal(executor._targets._presentSourceTexture, postColor);
}

async function testFXAAPassSkipsWhileProgramPending() {
	const gl = createFXAATestGL();
	const executor = new WebGLFrameExecutor(gl);
	const sceneColor = { id: "scene-color" };
	const sourceColor = { id: "source-color" };
	const postColor = { id: "post-color" };
	let tryCalls = 0;

	executor._programCompiler = createProgramCompilerStub({
		WebGLFXAAProgram() {
			tryCalls++;
			return null;
		},
	});
	executor._targets._sceneColorTexture = sceneColor;
	executor._targets._presentSourceTexture = sourceColor;
	executor._targets._postColorTexture = postColor;
	executor._targets._postFramebuffer = { id: "post-fbo" };
	executor._fullscreen._vao = { id: "fullscreen-vao" };
	executor._session.width = 1280;
	executor._session.height = 720;

	const frameContext = {
		postProcess: createResolvedPostProcess(
			{ fxaa: { enabled: true } },
			"webgl"
		),
		transient: new Map(),
	};
	const pass = new FastApproximateAntiAliasingPass({ enabled: true });
	const request = {
		frameContext,
		postProcess: frameContext.postProcess,
		gBuffer: {},
		histories: {},
		pass,
		passId: "fxaa",
		options: frameContext.postProcess.getOptions("fxaa"),
	};
	const context = createExecutionContext(executor, request);
	const result = await testImplementations.get(pass, "webgl").execute(request, context);
	completeExecution(executor, request, result);

	assert.deepEqual(result, { ran: false });
	assert.equal(tryCalls, 1);
	assert.equal(executor._targets._presentSourceTexture, sourceColor);
	assert.equal(
		gl.calls.some((call) => call.name === "framebufferTexture2D"),
		false
	);
}

async function testToneMappingPassUsesLatestPostSourceAndRebindsPostTarget() {
	const gl = createFXAATestGL();
	const executor = new WebGLFrameExecutor(gl);
	const sceneColor = { id: "scene-color" };
	const bloomColor = { id: "bloom-color" };
	const postColor = { id: "post-color" };
	const postFramebuffer = { id: "post-fbo" };
	const fullscreenVao = { id: "fullscreen-vao" };

	executor._programCompiler = createProgramCompilerStub({
		WebGLToneMappingProgram: {
				program: { id: "tonemap-program" },
				uniforms: {
					sourceMap: { id: "uSourceMap" },
				},
		},
	});
	executor._targets._sceneColorTexture = sceneColor;
	executor._targets._presentSourceTexture = bloomColor;
	executor._targets._postColorTexture = postColor;
	executor._targets._postFramebuffer = postFramebuffer;
	executor._fullscreen._vao = fullscreenVao;
	executor._session.width = 1280;
	executor._session.height = 720;

	const frameContext = {
		postProcess: createResolvedPostProcess({
			tonemap: { enabled: true },
		}),
		transient: new Map(),
	};
	const pass = new ToneMappingPass({ enabled: true });
	const request = {
		frameContext,
		postProcess: frameContext.postProcess,
		gBuffer: {},
		histories: {},
		pass,
		passId: "tonemap",
		options: {},
	};
	const result = await testImplementations.get(pass, "webgl")
		.execute(request, createExecutionContext(executor, request));
	assert.deepEqual(result, { ran: true });
	completeExecution(executor, request, result);

	const attachmentWrite = gl.calls.find(
		(call) =>
			call.name === "framebufferTexture2D" &&
			call.attachment === gl.COLOR_ATTACHMENT0
	);
	assert.equal(attachmentWrite?.texture, postColor);

	const sourceBindCalls = gl.calls.filter(
		(call) => call.name === "bindTexture" && call.target === gl.TEXTURE_2D
	);
	const sourceBind = sourceBindCalls[sourceBindCalls.length - 1];
	assert.equal(sourceBind?.texture, bloomColor);

	assert.equal(executor._targets._presentSourceTexture, postColor);
}

function testWebGLContextUsesDeclarationForCustomPassId() {
	const gl = createFXAATestGL();
	const executor = new WebGLFrameExecutor(gl);
	const sceneColor = { id: "scene-color" };
	const sourceColor = { id: "source-color" };
	const postColor = { id: "post-color" };
	const postFramebuffer = { id: "post-fbo" };
	const fullscreenVao = { id: "fullscreen-vao" };

	executor._targets._sceneColorTexture = sceneColor;
	executor._targets._presentSourceTexture = sourceColor;
	executor._targets._postColorTexture = postColor;
	executor._targets._postFramebuffer = postFramebuffer;
	executor._fullscreen._vao = fullscreenVao;
	executor._session.width = 640;
	executor._session.height = 360;

	const implementation = {
		describeExecution: () => ({
			color: { access: "read", output: "new-version" },
		}),
		execute: () => ({ ran: true }),
	};
	const request = {
		frameContext: { transient: new Map() },
		postProcess: createResolvedPostProcess({}, "webgl"),
		gBuffer: {},
		histories: {},
		transients: {},
		pass: { id: "custom-pass" },
		passId: "custom-pass",
		implementation,
		options: {},
	};
	const context = createExecutionContext(executor, request, implementation);

	assert.equal(context.gl, gl);
	assert.equal(context.sceneColorTexture, sceneColor);
	assert.equal(context.getSourceTexture(), sourceColor);
	assert.equal(context.resources.color.input, sourceColor);
	assert.equal(context.resources.color.output, postColor);
	completeExecution(executor, request, { ran: true });
	assert.equal(executor._targets._presentSourceTexture, postColor);
}

function testWebGLContextRejectsUndeclaredResourceAccess() {
	const gl = createFXAATestGL();
	const executor = new WebGLFrameExecutor(gl);
	executor._targets._sceneColorTexture = { id: "scene-color" };
	executor._targets._presentSourceTexture = { id: "source-color" };
	executor._targets._postColorTexture = { id: "post-color" };
	const request = {
		frameContext: { transient: new Map() },
		postProcess: createResolvedPostProcess({}, "webgl"),
		gBuffer: {},
		histories: {},
		transients: {},
		pass: { id: "custom-pass" },
		passId: "custom-pass",
		options: {},
	};

	const implementation = {
		describeExecution: () => ({
			color: { access: "read", output: "new-version" },
		}),
		execute: () => ({ ran: true }),
	};
	const context = createExecutionContext(executor, request, implementation);
	assert.throws(
		() => context.resources.getHistory("missing"),
		/undeclared history/
	);
	executor.abortPostProcessFrame();
}

function testPostProcessPublicationLifecycle() {
	const gl = createFXAATestGL();
	const executor = new WebGLFrameExecutor(gl);
	const sceneColor = { id: "scene-color" };
	const sourceColor = { id: "source-color" };
	const postColor = { id: "post-color" };
	executor._targets._sceneColorTexture = sceneColor;
	executor._targets._presentSourceTexture = sourceColor;
	executor._targets._postColorTexture = postColor;
	const implementation = {
		describeExecution: () => ({
			color: { access: "read", output: "new-version" },
		}),
	};
	const request = {
		frameContext: { transient: new Map() },
		postProcess: createResolvedPostProcess({}, "webgl"),
		gBuffer: {},
		histories: {},
		transients: {},
		pass: { id: "custom-pass" },
		passId: "custom-pass",
		options: {},
	};

	createExecutionContext(executor, request, implementation);
	executor.abortPostProcessFrame();
	assert.deepEqual(executor.completePostProcessPass(request, { ran: true }), {});
	assert.equal(executor._targets._presentSourceTexture, sourceColor);

	createExecutionContext(executor, request, implementation);
	executor.endPostProcessFrame();
	assert.deepEqual(executor.completePostProcessPass(request, { ran: true }), {});
	assert.equal(executor._targets._presentSourceTexture, sourceColor);

	createExecutionContext(executor, request, implementation);
	const first = completeExecution(executor, request, { ran: true });
	assert.equal(first.committed, true);
	assert.equal(executor._targets._presentSourceTexture, postColor);

	executor._targets._presentSourceTexture = sourceColor;
	createExecutionContext(executor, request, implementation);
	const second = completeExecution(executor, request, { ran: true });
	assert.equal(second.physicalId, first.physicalId);

	const warmup = executor._postProcess.getPassWarmupExecutionContext(
		request.passId,
		request.declaration,
	);
	const callCount = gl.calls.length;
	assert.equal(warmup.getSourceTexture(), null);
	assert.equal(warmup.resources.color.output, null);
	warmup.drawFullscreen();
	assert.equal(gl.calls.length, callCount);
	assert.equal(executor._targets._presentSourceTexture, postColor);
}

async function testGammaPassUsesScreenPostProcessFlow() {
	const gl = createFXAATestGL();
	const executor = new WebGLFrameExecutor(gl);
	const sceneColor = { id: "scene-color" };
	const sourceColor = { id: "source-color" };
	const postColor = { id: "post-color" };
	const postFramebuffer = { id: "post-fbo" };
	const fullscreenVao = { id: "fullscreen-vao" };

	executor._programCompiler = createProgramCompilerStub({
		WebGLGammaProgram: {
			program: { id: "gamma-program" },
			uniforms: {
				sourceMap: { id: "uSourceMap" },
			},
		},
	});
	executor._targets._sceneColorTexture = sceneColor;
	executor._targets._presentSourceTexture = sourceColor;
	executor._targets._postColorTexture = postColor;
	executor._targets._postFramebuffer = postFramebuffer;
	executor._fullscreen._vao = fullscreenVao;
	executor._session.width = 640;
	executor._session.height = 360;

	const pass = new GammaPass({ enabled: true });
	const frameContext = {
		postProcess: createResolvedPostProcess({ gamma: { enabled: true } }, "webgl"),
		transient: new Map(),
	};
	const request = {
		frameContext,
		postProcess: frameContext.postProcess,
		gBuffer: {},
		histories: {},
		transients: {},
		pass,
		passId: "renamed-gamma-stage",
		options: {},
		implementation: testImplementations.get(pass, "webgl"),
	};
	const context = createExecutionContext(executor, request);
	const result = await testImplementations.get(pass, "webgl").execute(request, context);

	assert.deepEqual(result, { ran: true });
	completeExecution(executor, request, result);

	const attachmentWrite = gl.calls.find(
		(call) =>
			call.name === "framebufferTexture2D" &&
			call.attachment === gl.COLOR_ATTACHMENT0
	);
	assert.equal(attachmentWrite?.texture, postColor);

	const sourceBindCalls = gl.calls.filter(
		(call) => call.name === "bindTexture" && call.target === gl.TEXTURE_2D
	);
	const sourceBind = sourceBindCalls[sourceBindCalls.length - 1];
	assert.equal(sourceBind?.texture, sourceColor);
	assert.equal(executor._targets._presentSourceTexture, postColor);
}

function testFrameTargetsRejectMissingFloatExtension() {
	const gl = createFrameTargetTestGL({ floatExtension: false });
	const executor = new WebGLFrameExecutor(gl);
	assert.throws(
		() => executor._ensureFrameTargets(320, 180, false),
		(error) => error?.code === "hdr-float-color-buffer-unavailable",
	);
	assert.equal(gl.createdTextures.length, 0);
}

function testFrameTargetsCreateOITResourcesWithFloatExtension() {
	const gl = createFrameTargetTestGL({ floatExtension: true });
	const executor = new WebGLFrameExecutor(gl);

	executor._ensureFrameTargets(320, 180, false);

	assert.ok(executor._targets._oitFramebuffer);
	assert.ok(executor._targets._oitAccumTexture);
	assert.ok(executor._targets._oitRevealTexture);
	assert.equal(
		gl.createdTextures.length,
		8,
		"float frame targets include OIT, transmission background, and depth copies"
	);
	const bridge = executor.createGBufferBridge({
		attachments: { width: 320, height: 180 },
	});
	assert.equal(bridge.channels.color.format, "rgba16float");
	assert.equal(bridge.channels.depth.format, "rgba16float");
	assert.equal(bridge.channels.motion.format, "rgba16float");
	assert.equal(bridge.channels.normal.format, "rgba16float");
}

function testMaterialGBufferBridgeUsesFiveAttachmentsWhenSupported() {
	const gl = createFrameTargetTestGL({
		floatExtension: true,
		materialGBufferLimit: 5,
	});
	const executor = new WebGLFrameExecutor(gl);

	executor._ensureFrameTargets(320, 180, true);
	const bridge = executor.createGBufferBridge({
		attachments: { width: 320, height: 180 },
	});

	assert.equal(executor._targets._materialGBufferEnabled, true);
	assert.equal(bridge.channels.albedo.format, "rgba8unorm");
	assert.equal(bridge.channels.albedo.encoding, "linear-rgb-alpha");
	assert.equal(bridge.channels.roughness.format, "rgba16float");
	assert.equal(bridge.channels.roughness.encoding, "normal-roughness-metallic.z");
	assert.equal(bridge.channels.metallic.encoding, "normal-roughness-metallic.w");
	assert.equal(bridge.channels.specular.format, "rgba16float");
	assert.equal(bridge.channels.specular.encoding, "specular-color-factor.rgba");
}

function testMaterialGBufferFallsBackBelowFiveAttachments() {
	const gl = createFrameTargetTestGL({
		floatExtension: true,
		materialGBufferLimit: 4,
	});
	let executor;
	const warnings = captureWarnMessages(() => {
		executor = new WebGLFrameExecutor(gl);
		executor._ensureFrameTargets(320, 180, true);
	});
	const bridge = executor.createGBufferBridge({
		attachments: { width: 320, height: 180 },
	});

	assert.equal(executor._targets._materialGBufferEnabled, false);
	assert.equal(bridge.channels.albedo, undefined);
	assert.equal(bridge.channels.roughness, undefined);
	assert.equal(bridge.channels.metallic, undefined);
	assert.equal(bridge.channels.specular, undefined);
	assert.ok(
		warnings.some((warning) =>
			warning.includes("[webgl-gbuffer-material-semantics-unsupported]")
		)
	);
}

function testPostProcessResourceFormatIsAlwaysFloat() {
	const hdrGL = createFrameTargetTestGL({ floatExtension: true });
	const executor = new WebGLFrameExecutor(hdrGL);
	const hdrResource = executor.createPostProcessResource({
		id: "hdr-history",
		width: 16,
		height: 8,
		format: "rgba16float",
		usage: ["sampled", "render-target"],
	});

	assert.equal(hdrResource.format, "rgba16float");
	assert.equal(hdrGL.texImage2DCalls.at(-1).internalFormat, hdrGL.RGBA16F);
}

function testConfigureOITWarnsWithoutRuntimeTargets() {
	const gl = createFrameTargetTestGL({ floatExtension: false });
	const executor = new WebGLFrameExecutor(gl);
	const warnings = captureWarnMessages(() => {
		executor.transparency.beginFrame({
			features: {
				enableOIT: true,
			},
		});
	});

	assert.equal(executor.transparency.isActive(), false);
	assert.ok(
		warnings.some((warning) =>
			warning.includes("[webgl-oit-disabled-runtime]")
		)
	);
}

function testOITTransparentAndParticleExecutionOrder() {
	const gl = createFXAATestGL();
	const executor = new WebGLFrameExecutor(gl);
	const events = [];

	executor.transparency._active = true;
	executor._targets._oitFramebuffer = { id: "oit-fbo" };
	executor._targets._sceneFramebuffer = { id: "scene-fbo" };
	executor._targets._sceneColorTexture = { id: "scene-color" };
	executor._targets._postFramebuffer = { id: "post-fbo" };
	executor._targets._postColorTexture = { id: "post-color" };
	executor._targets._oitAccumTexture = { id: "oit-accum" };
	executor._targets._oitRevealTexture = { id: "oit-reveal" };
	executor._fullscreen._vao = { id: "fullscreen-vao" };

	executor.transparency._clearTargets = () => {
		events.push("clear");
	};
	executor.transparency._resolveComposition = () => {
		events.push("resolve");
	};
	executor.transparency._copySceneColor = () => {
		events.push("copy-scene-color");
		return true;
	};
	executor.scene.renderPackets = (_context, packets, _transparent, options = {}) => {
		events.push(
			`packets:${options.blendMode ?? "legacy"}:${options.oitPassMode ?? 0}:${packets.length}`
		);
	};
	executor._renderParticles = (_context, options = {}) => {
		const blendModes = options.includeBlendModes ?? [];
		const label =
			blendModes.length === 0 ? "all" : blendModes.map(String).join(",");
		events.push(`particles:${label}:${options.oitPassMode ?? 0}`);
	};

	const context = {
		scene: {
			transparentPackets: [
				createTestDrawPacket({ id: "oit-packet", material: {} }),
				createTestDrawPacket({ id: "legacy-packet", material: { transmissionFactor: 1 } }),
			],
			particleSystems: [{ id: "ps-0" }],
		},
	};

	executor._transparency.prepareTransparent(context);
	executor._transparency.renderTransparentAccum(context);
	executor._transparency.renderTransparentReveal(context);
	executor._transparency.prepareParticles();
	executor._transparency.renderParticleAccum(context);
	executor._transparency.renderParticleReveal(context);
	executor._transparency.copySceneColor(context);
	executor._transparency.resolve(context);
	executor._transparency.renderLegacy(context);
	executor._transparency.renderAdditiveParticles(context);

	assert.deepEqual(events, [
		"clear",
		"packets:oit-accum:1:1",
		"packets:oit-reveal:2:1",
		"particles:alpha:1",
		"particles:alpha:2",
		"copy-scene-color",
		"resolve",
		"packets:legacy:0:1",
		"particles:additive:0",
	]);
}

function testOITTransparentResolvesImmediatelyWithoutParticles() {
	const gl = createFXAATestGL();
	const executor = new WebGLFrameExecutor(gl);
	const events = [];

	executor.transparency._active = true;
	executor._targets._oitFramebuffer = { id: "oit-fbo" };
	executor._targets._sceneFramebuffer = { id: "scene-fbo" };
	executor._targets._sceneColorTexture = { id: "scene-color" };
	executor._targets._postFramebuffer = { id: "post-fbo" };
	executor._targets._postColorTexture = { id: "post-color" };
	executor._targets._oitAccumTexture = { id: "oit-accum" };
	executor._targets._oitRevealTexture = { id: "oit-reveal" };
	executor._fullscreen._vao = { id: "fullscreen-vao" };

	executor.transparency._clearTargets = () => {
		events.push("clear");
	};
	executor.transparency._resolveComposition = () => {
		events.push("resolve");
	};
	executor.transparency._copySceneColor = () => {
		events.push("copy-scene-color");
		return true;
	};
	executor.scene.renderPackets = (_context, packets, _transparent, options = {}) => {
		events.push(
			`packets:${options.blendMode ?? "legacy"}:${options.oitPassMode ?? 0}:${packets.length}`
		);
	};

	const context = {
		scene: {
			transparentPackets: [
				createTestDrawPacket({ id: "oit-packet", material: {} }),
				createTestDrawPacket({ id: "legacy-packet", material: { transmissionFactor: 1 } }),
			],
			particleSystems: [],
		},
	};

	executor._transparency.prepareTransparent(context);
	executor._transparency.renderTransparentAccum(context);
	executor._transparency.renderTransparentReveal(context);
	executor._transparency.copySceneColor(context);
	executor._transparency.resolve(context);
	executor._transparency.renderLegacy(context);

	assert.deepEqual(events, [
		"clear",
		"packets:oit-accum:1:1",
		"packets:oit-reveal:2:1",
		"copy-scene-color",
		"resolve",
		"packets:legacy:0:1",
	]);
}

function testMainOpaqueRunsEarlyZPrepassBeforeColorPass() {
	const gl = createFXAATestGL();
	const executor = new WebGLFrameExecutor(gl);
	const events = [];
	const packet = createTestDrawPacket({ id: "opaque-0", material: {} });
	const context = {
		scene: {
			opaquePackets: [packet],
		},
	};

	executor.scene.renderEarlyZ = (_context, packets) => {
		events.push(`prepass:${packets.length}`);
		return new Set(["opaque-0"]);
	};
	executor.scene.renderPackets = (_context, packets, transparent, options = {}) => {
		events.push(
			`color:${packets.length}:${transparent}:${options.earlyZPacketIds?.has("opaque-0")}`
		);
	};

	const earlyZPacketIds = executor.scene.renderOpaqueDepthPrepass(context);
	executor.scene.renderOpaque(context, earlyZPacketIds);

	assert.deepEqual(events, [
		"prepass:1",
		"color:1:false:true",
	]);
}

function testMainOpaqueCanDisableEarlyZPrepass() {
	const gl = createFXAATestGL();
	const executor = new WebGLFrameExecutor(gl, undefined, undefined, {
		enableEarlyZPrepass: false,
	});
	const events = [];
	const packet = createTestDrawPacket({ id: "opaque-0", material: {} });
	const context = {
		scene: {
			opaquePackets: [packet],
		},
	};

	executor.scene.renderPackets = (_context, packets, transparent, options = {}) => {
		events.push(
			`color:${packets.length}:${transparent}:${options.earlyZPacketIds?.size ?? 0}`
		);
	};

	const earlyZPacketIds = executor.scene.renderOpaqueDepthPrepass(context);
	executor.scene.renderOpaque(context, earlyZPacketIds);

	assert.deepEqual(events, [
		"color:1:false:0",
	]);
	assert.equal(executor._enableEarlyZPrepass, false);
}

function testSceneFramebufferFailureCleansAllAllocatedTargets() {
	const gl = createFrameTargetTestGL({
		floatExtension: true,
		frameStatuses: [0x8cd6],
	});
	const executor = new WebGLFrameExecutor(gl);

	assert.throws(
		() => executor._ensureFrameTargets(256, 256),
		/WebGL scene framebuffer is incomplete/
	);
	assert.equal(gl.deletedTextures.length, gl.createdTextures.length);
	assert.equal(gl.deletedFramebuffers.length, gl.createdFramebuffers.length);
	assert.equal(gl.deletedRenderbuffers.length, gl.createdRenderbuffers.length);
}

function testEndFramePrunesStaleModelMatrixCache() {
	const gl = createFXAATestGL();
	const executor = new WebGLFrameExecutor(gl);

	executor._scene.modelMatrixCache.set("keep", new Float32Array(16));
	executor._scene.modelMatrixCache.set("drop", new Float32Array(16));
	executor._scene.modelMatrixKeysThisFrame.add("keep");
	executor._session.presented = true;
	executor.finishFrame();

	assert.equal(executor._scene.modelMatrixCache.has("keep"), true);
	assert.equal(executor._scene.modelMatrixCache.has("drop"), false);
}

function testShadowSamplingStateIsTheSingleStableDependency() {
	const gl = createFXAATestGL();
	const executor = new WebGLFrameExecutor(gl);
	const first = executor.getShadowSamplingState();
	const second = executor.getShadowSamplingState();
	assert.equal(first, second);
	assert.equal(first.enabled, false);
}

function testTransparentRenderPacketsConfiguresBlendAndDepthState() {
	const gl = createFXAATestGL();
	const executor = new WebGLFrameExecutor(gl);
	executor._targets._sceneFramebuffer = { id: "scene-fbo" };
	executor._targets._sceneNormalTexture = { id: "normal" };
	executor._sceneDeps.scenePrograms = {
		getSceneProgram() {
			return {
				program: { id: "scene-program" },
				uniforms: {},
				samplerLayout: {
					units: {},
					activeSamplerNames: [],
					required: 0,
					available: 16,
				},
			};
		},
	};
	executor._sceneDeps.bindGlobalUniforms = () => {};
	executor._sceneDeps.drawPacket = () => {};

	executor.scene.renderPackets(
		{
			scene: {
				camera: {
					viewProjectionMatrix: [
						[1, 0, 0, 0],
						[0, 1, 0, 0],
						[0, 0, 1, 0],
						[0, 0, 0, 1],
					],
				},
			},
		},
		[createTestDrawPacket({ material: {} })],
		true
	);

	const drawBuffersCall = gl.calls.find((call) => call.name === "drawBuffers");
	assert.deepEqual(drawBuffersCall?.buffers, [
		gl.COLOR_ATTACHMENT0,
		gl.COLOR_ATTACHMENT1,
	]);
	const depthMaskCalls = gl.calls.filter((call) => call.name === "depthMask");
	assert.equal(depthMaskCalls[0]?.flag, false);
	assert.equal(depthMaskCalls[depthMaskCalls.length - 1]?.flag, true);
	const blendCall = gl.calls.find((call) => call.name === "blendFuncSeparate");
	assert.equal(blendCall?.srcRgb, gl.SRC_ALPHA);
	assert.equal(blendCall?.dstRgb, gl.ONE_MINUS_SRC_ALPHA);
	assert.equal(blendCall?.srcAlpha, gl.ONE);
	assert.equal(blendCall?.dstAlpha, gl.ONE_MINUS_SRC_ALPHA);
	assert.ok(
		gl.calls.some((call) => call.name === "enable" && call.cap === gl.BLEND)
	);
	assert.ok(
		gl.calls.some((call) => call.name === "disable" && call.cap === gl.BLEND)
	);
}

async function testTAAPassDetachesMotionAttachmentAndSanitizesOptions() {
	const gl = createFXAATestGL();
	const executor = new WebGLFrameExecutor(gl);
	executor._programCompiler = createProgramCompilerStub({
		WebGLTAAProgram: {
				program: { id: "taa-program" },
				uniforms: {
					sceneColor: "uSceneColor",
					historyMap: "uHistoryMap",
					motionMap: "uMotionMap",
					motionHistory: "uMotionHistory",
					texelSize: "uTexelSize",
					historyWeight: "uHistoryWeight",
					depthThreshold: "uDepthThreshold",
					motionFactor: "uMotionFactor",
					varianceClampGamma: "uVarianceClampGamma",
					sharpen: "uSharpen",
					historyValid: "uHistoryValid",
				},
		},
	});
	executor._targets._postFramebuffer = { id: "post-fbo" };
	executor._targets._sceneColorTexture = { id: "scene-color" };
	executor._targets._sceneMotionTexture = { id: "scene-motion" };
	executor._targets._postColorTexture = { id: "post-color" };
	executor._fullscreen._vao = { id: "fullscreen-vao" };
	executor._session.width = 1920;
	executor._session.height = 1080;

	const frameContext = {
		postProcess: createResolvedPostProcess(
			{
				taa: {
					enabled: true,
					options: {
						historyWeight: Number.POSITIVE_INFINITY,
						disocclusionDepthThreshold: Number.NaN,
						motionFactor: 1e9,
						varianceClampGamma: -5,
						sharpen: 4,
					},
				},
			},
			"webgl"
		),
		transient: new Map(),
	};
	const pass = new TemporalAntiAliasingPass({ enabled: true });
	const request = {
		frameContext,
		postProcess: frameContext.postProcess,
		gBuffer: {},
		histories: {
			taa: {
				valid: false,
				read: { resource: { id: "history-a" } },
				write: { resource: { id: "history-b" } },
			},
			motion: {
				valid: false,
				read: { resource: { id: "motion-a" } },
				write: { resource: { id: "motion-b" } },
			},
		},
		pass,
		passId: "taa",
		options: frameContext.postProcess.getOptions("taa"),
	};
	const context = createExecutionContext(executor, request);
	assert.equal(context.resources.getHistory("taa").read.id, "history-a");
	assert.equal(context.resources.getHistory("taa").write.id, "history-b");
	assert.equal(context.resources.getHistory("motion").read.id, "motion-a");
	assert.equal(context.resources.getHistory("motion").write.id, "motion-b");
	const result = await testImplementations.get(pass, "webgl").execute(
		request,
		context
	);
	assert.deepEqual(result, { ran: true, updatedHistoryIds: ["taa", "motion"] });
	completeExecution(executor, request, result);

	const attachment0Writes = gl.calls.filter(
		(call) =>
			call.name === "framebufferTexture2D" &&
			call.attachment === gl.COLOR_ATTACHMENT0
	);
	assert.equal(attachment0Writes[attachment0Writes.length - 1]?.texture.id, "post-color");

	const attachment1Writes = gl.calls.filter(
		(call) =>
			call.name === "framebufferTexture2D" &&
			call.attachment === gl.COLOR_ATTACHMENT1
	);
	assert.equal(attachment1Writes[attachment1Writes.length - 1]?.texture, null);
	assert.equal(attachment1Writes[0]?.texture.id, "history-b");

	const attachment2Writes = gl.calls.filter(
		(call) =>
			call.name === "framebufferTexture2D" &&
			call.attachment === gl.COLOR_ATTACHMENT2
	);
	assert.equal(attachment2Writes[0]?.texture.id, "motion-b");
	assert.equal(attachment2Writes[attachment2Writes.length - 1]?.texture, null);

	const drawBuffersCalls = gl.calls.filter((call) => call.name === "drawBuffers");
	assert.deepEqual(drawBuffersCalls[0]?.buffers, [
		gl.COLOR_ATTACHMENT0,
		gl.COLOR_ATTACHMENT1,
		gl.COLOR_ATTACHMENT2,
	]);
	assert.deepEqual(drawBuffersCalls[drawBuffersCalls.length - 1]?.buffers, [
		gl.COLOR_ATTACHMENT0,
	]);
	assert.equal(executor._targets._presentSourceTexture.id, "post-color");

	const uniform1fCalls = gl.calls.filter((call) => call.name === "uniform1f");
	const uniformMap = new Map(uniform1fCalls.map((call) => [call.location, call.value]));
	assert.equal(uniformMap.get("uHistoryWeight"), 0.9);
	assert.equal(uniformMap.get("uDepthThreshold"), 0.02);
	assert.equal(uniformMap.get("uMotionFactor"), 512);
	assert.equal(uniformMap.get("uVarianceClampGamma"), 0);
	assert.equal(uniformMap.get("uSharpen"), 2);
	assert.equal(uniformMap.get("uHistoryValid"), 0);
}

async function testSSAOPassDetachesSecondaryAttachmentForDownsampleTargets() {
	const gl = createFXAATestGL();
	const executor = new WebGLFrameExecutor(gl);
	let programsReady = false;
	executor._programCompiler = createProgramCompilerStub({
		WebGLSSAORawProgram: { program: { id: "ssao-raw" }, uniforms: {} },
		WebGLSSAOBlurProgram: () => programsReady ?
			{ program: { id: "ssao-blur" }, uniforms: {} }
		: null,
		WebGLSSAOCombineProgram: {
			program: { id: "ssao-combine" },
			uniforms: {},
		},
	});
	executor._targets._postFramebuffer = { id: "post-fbo" };
	executor._targets._postColorTexture = { id: "post-color" };
	executor._targets._sceneColorTexture = { id: "scene-color" };
	executor._targets._sceneMotionTexture = { id: "scene-motion" };
	executor._targets._sceneNormalTexture = { id: "scene-normal" };
	executor._fullscreen._vao = { id: "fullscreen-vao" };
	executor._session.width = 1280;
	executor._session.height = 720;
	const ssaoRawTexture = { id: "ssao-raw" };
	const ssaoBlurTexture = { id: "ssao-blur" };

	const identity = [
		[1, 0, 0, 0],
		[0, 1, 0, 0],
		[0, 0, 1, 0],
		[0, 0, 0, 1],
	];
	const context = {
		scene: {
			camera: {
				type: "perspective",
				fov: 60,
				projectionMatrix: Matrix4.perspective(60, 1280 / 720, 0.1, 100),
				aspectRatio: 1280 / 720,
				viewMatrix: { elements: identity },
				getWorldPosition() {
					return { x: 0, y: 0, z: 5 };
				},
			},
		},
		postProcess: createResolvedPostProcess({
			ssao: { enabled: true },
		}),
	};

	const pass = new ScreenSpaceAmbientOcclusionPass({ enabled: true });
	const request = {
		frameContext: context,
		postProcess: context.postProcess,
		gBuffer: {},
		histories: {},
		transients: {
			"ssao:raw": {
				id: "ssao:raw",
				handle: { resource: ssaoRawTexture },
			},
			"ssao:blur": {
				id: "ssao:blur",
				handle: { resource: ssaoBlurTexture },
			},
		},
		pass,
		passId: "ssao",
		options: context.postProcess.getOptions("ssao"),
	};
	const passContext = createExecutionContext(executor, request);
	assert.equal(passContext.resources.getGBuffer("normal").id, "scene-normal");
	assert.equal(passContext.resources.getTransient("ssao:raw").id, "ssao-raw");
	assert.equal(passContext.resources.getTransient("ssao:blur").id, "ssao-blur");
	const pendingResult = await testImplementations.get(pass, "webgl").execute(
		request,
		passContext
	);
	assert.deepEqual(pendingResult, { ran: false });
	completeExecution(executor, request, pendingResult);
	assert.equal(
		gl.calls.some((call) => call.name === "framebufferTexture2D"),
		false
	);
	programsReady = true;
	const readyContext = createExecutionContext(executor, request);
	const result = await testImplementations.get(pass, "webgl").execute(request, readyContext);
	assert.equal(result.ran, true);
	completeExecution(executor, request, result);

	const detachCalls = gl.calls.filter(
		(call) =>
			call.name === "framebufferTexture2D" &&
			call.attachment === gl.COLOR_ATTACHMENT1 &&
			call.texture === null
	);
	assert.ok(detachCalls.length > 0);
}

function testGlobalUniformsBindLightProbeIBLTextures() {
	const gl = createFXAATestGL();
	const executor = new WebGLFrameExecutor(gl);
	const envTexture = { id: "env-specular" };
	const brdfTexture = { id: "brdf-lut" };
	const envProbeMap = {
		mipmaps: [new Float32Array(4), new Float32Array(4), new Float32Array(4)],
	};
	let envSpecularMapCalls = 0;
	let fallbackMapCalls = 0;

	executor._textures = {
		getEnvironmentSpecularTexture(texture) {
			if (texture === envProbeMap) {
				envSpecularMapCalls++;
				return { texture: envTexture };
			}
			assert.equal(texture, null);
			fallbackMapCalls++;
			return { texture: null };
		},
		getBRDFLUTTexture(texture) {
			assert.ok(texture);
			return { texture: brdfTexture };
		},
	};
	executor._session.lightState = {
		ambientColor: [0, 0, 0],
		directionalLights: [],
		directionalShadows: [],
		pointLights: [],
		spotLights: [],
		spotShadows: [],
		envSpecularMap: envProbeMap,
	};
	const sceneProgram = {
		samplerLayout: {
			units: { uEnvSpecularMap: 0, uBrdfLUT: 1 },
			activeSamplerNames: ["uEnvSpecularMap", "uBrdfLUT"],
			required: 2,
			available: 16,
		},
		uniforms: {
			envSpecularMap: "uEnvSpecularMap",
			hasEnvSpecularMap: "uHasEnvSpecularMap",
			envSpecularMapIsLinear: "uEnvSpecularMapIsLinear",
			envSpecularMaxMipLevel: "uEnvSpecularMaxMipLevel",
			brdfLUT: "uBrdfLUT",
		},
	};
	const context = {
		features: {
			enableShadows: false,
		},
		postProcess: createResolvedPostProcess(),
	};

	executor._bindGlobalUniforms(sceneProgram, context);

	const uniform1i = new Map(
		gl.calls
			.filter((call) => call.name === "uniform1i")
			.map((call) => [call.location, call.value])
	);
	assert.equal(uniform1i.get("uEnvSpecularMap"), 0);
	assert.equal(uniform1i.get("uHasEnvSpecularMap"), 1);
	assert.equal(uniform1i.get("uEnvSpecularMapIsLinear"), undefined);
	assert.equal(uniform1i.get("uBrdfLUT"), 1);

	const uniform1f = new Map(
		gl.calls
			.filter((call) => call.name === "uniform1f")
			.map((call) => [call.location, call.value])
	);
	assert.equal(uniform1f.get("uEnvSpecularMaxMipLevel"), 2);

	const activeTextureUnits = gl.calls
		.filter((call) => call.name === "activeTexture")
		.map((call) => call.unit);
	assert.ok(activeTextureUnits.includes(gl.TEXTURE0));
	assert.ok(activeTextureUnits.includes(gl.TEXTURE1));
	assert.equal(envSpecularMapCalls, 1);
	assert.equal(fallbackMapCalls, 1);
}

function testGlobalUniformsSanitizeNonFiniteCameraAndLightValues() {
	const gl = createFXAATestGL();
	const executor = new WebGLFrameExecutor(gl);

	executor._session.lightState = {
		ambientColor: [0, 0, 0],
		directionalLights: [
			{
				direction: [Number.NaN, 1, 0],
				color: [Number.POSITIVE_INFINITY, 1, 0.5],
			},
		],
		directionalShadows: [
			{
				viewProjectionMatrix: [
					[1, 0, 0, 0],
					[0, Number.NaN, 0, 0],
					[0, 0, 1, 0],
					[0, 0, 0, 1],
				],
			},
		],
		pointLights: [],
		spotLights: [],
		spotShadows: [],
	};

	const sceneProgram = {
		samplerLayout: { units: {}, activeSamplerNames: [], required: 0, available: 16 },
		uniforms: {
			viewProjection: "uViewProjection",
			viewMatrix: "uViewMatrix",
			cameraPosition: "uCameraPosition",
			dirLightDirection: "uDirLightDirection",
			dirLightColor: "uDirLightColor",
			dirShadowViewProjection: "uDirShadowViewProjection",
		},
	};
	const context = {
		scene: {
			camera: {
				viewProjectionMatrix: {
					elements: [
						[Number.NaN, 0, 0, 0],
						[0, 1, 0, 0],
						[0, 0, 1, 0],
						[0, 0, 0, 1],
					],
				},
				viewMatrix: {
					elements: [
						[1, 0, 0, 0],
						[0, Number.POSITIVE_INFINITY, 0, 0],
						[0, 0, 1, 0],
						[0, 0, 0, 1],
					],
				},
				getWorldPosition() {
					return { x: Number.NaN, y: Number.POSITIVE_INFINITY, z: 3 };
				},
			},
		},
		features: {
			enableShadows: true,
		},
		postProcess: createResolvedPostProcess(),
	};

	const warnings = captureWarnMessages(() => {
		executor._bindGlobalUniforms(sceneProgram, context);
	});

	const matrixUploads = gl.calls.filter(
		(call) =>
			call.name === "uniformMatrix4fv" &&
			(call.location === "uViewProjection" ||
				call.location === "uViewMatrix" ||
				call.location === "uDirShadowViewProjection")
	);
	for (const upload of matrixUploads) {
		assert.equal(upload.values.every(Number.isFinite), true);
	}

	const vecUploads = gl.calls.filter(
		(call) =>
			(call.name === "uniform3f" && call.location === "uCameraPosition") ||
			(call.name === "uniform4fv" &&
				(call.location === "uDirLightDirection" ||
					call.location === "uDirLightColor"))
	);
	for (const upload of vecUploads) {
		const values =
			upload.name === "uniform3f" ? [upload.x, upload.y, upload.z] : upload.values;
		assert.equal(values.every(Number.isFinite), true);
	}

	assert.ok(
		warnings.some(
			(warning) => warning.includes("[webgl-camera-view-projection-invalid]")
		)
	);
}

async function testWarmupCollectsPostProcessHintsFromPlanOrder() {
	const gl = createFXAATestGL();
	const executor = new WebGLFrameExecutor(gl);
	const calls = [];
	executor._programCompiler = createProgramCompilerStub({}, calls);

	await executor.warmupCoordinator.warmup(
		{
			features: {
				enableOIT: false,
			},
			postProcess: createResolvedPostProcess({
				ssao: { enabled: true },
				fxaa: { enabled: true },
				gamma: { enabled: true },
				bloom: { enabled: true },
				tonemap: { enabled: true },
			}),
		},
		{
			materials: [],
			shaderMaterials: [],
			enableShadows: false,
			enableParticles: false,
			includePostProcess: true,
			postProcessPasses: ["ssao", "bloom", "fxaa", "custom-pass"],
			sceneTargetMode: "mrt",
		}
	);

	assert.deepEqual(calls, [
		"WebGLSSAORawProgram",
		"WebGLSSAOBlurProgram",
		"WebGLSSAOCombineProgram",
		"WebGLBloomProgram",
		"WebGLFXAAProgram",
	]);
}

async function testBloomLoadsSourcesThroughFullscreenSlot() {
	for (const warmup of [false, true]) {
		const reads = [];
		ShaderSource.configure({
			preferCustomLoader: true,
			async loader(file) {
				reads.push(file.key);
				return readFile(new URL(`../../../src/shaders/${file.path}`, import.meta.url), "utf8");
			},
		});
		const implementation = new WebGLBloomImplementation();
		const gl = createFXAATestGL();
		const compileGL = createProgramCaptureGL();
		const compiler = new WebGLProgramCompiler(compileGL);
		let draws = 0;
		const context = {
			gl,
			programCompiler: compiler,
			postFramebuffer: {},
			sceneColorTexture: {},
			fullscreenVao: {},
			resources: { color: { input: {}, output: {} } },
			width: 2,
			height: 2,
			bindColorTarget() {},
			drawFullscreen() { draws++; },
		};
		try {
			assert.deepEqual(reads, []);
			if (warmup) {
				const mark = compiler.markWarmupHandles();
				await implementation.warmup(context);
				for (const handle of compiler.collectWarmupHandlesSince(mark)) handle.finalize();
			} else {
				assert.deepEqual(await implementation.execute({ options: {} }, context), { ran: false });
				compiler.beginFrame();
				compiler.beginFrame();
			}
			assert.deepEqual(reads.toSorted(), ["part.bloomFragment", "part.presentVertex"]);
			assert.equal(compileGL.programCount, 1);
			assert.deepEqual(await implementation.execute({ options: {} }, context), { ran: true });
			assert.equal(reads.length, 2);
			assert.equal(compileGL.programCount, 1);
			assert.match(compileGL.shaderSources.find(s => s.type === compileGL.FRAGMENT_SHADER).source,
				/uniform vec4 uBloomParams/);
			assert.equal(draws, 1);
		} finally {
			implementation.destroy();
			compiler.destroy();
			ShaderSource.resetConfiguration();
		}
	}
}

async function run() {
	await testBloomLoadsSourcesThroughFullscreenSlot();
	testPostProcessColorDomainTracksSuccessfulPasses();
	await testFXAAPassUsesLatestPostSourceAndRebindsPostTarget();
	await testFXAAPassSkipsWhileProgramPending();
	await testToneMappingPassUsesLatestPostSourceAndRebindsPostTarget();
	testWebGLContextUsesDeclarationForCustomPassId();
	testWebGLContextRejectsUndeclaredResourceAccess();
	testPostProcessPublicationLifecycle();
	await testGammaPassUsesScreenPostProcessFlow();
	testFrameTargetsRejectMissingFloatExtension();
	testFrameTargetsCreateOITResourcesWithFloatExtension();
	testMaterialGBufferBridgeUsesFiveAttachmentsWhenSupported();
	testMaterialGBufferFallsBackBelowFiveAttachments();
	testPostProcessResourceFormatIsAlwaysFloat();
	testConfigureOITWarnsWithoutRuntimeTargets();
	testOITTransparentAndParticleExecutionOrder();
	testOITTransparentResolvesImmediatelyWithoutParticles();
	testMainOpaqueRunsEarlyZPrepassBeforeColorPass();
	testMainOpaqueCanDisableEarlyZPrepass();
	testSceneFramebufferFailureCleansAllAllocatedTargets();
	testEndFramePrunesStaleModelMatrixCache();
	testShadowSamplingStateIsTheSingleStableDependency();
	testTransparentRenderPacketsConfiguresBlendAndDepthState();
	await testTAAPassDetachesMotionAttachmentAndSanitizesOptions();
	await testSSAOPassDetachesSecondaryAttachmentForDownsampleTargets();
	testGlobalUniformsBindLightProbeIBLTextures();
	testGlobalUniformsSanitizeNonFiniteCameraAndLightValues();
	await testWarmupCollectsPostProcessHintsFromPlanOrder();
	testImplementations.destroy();
	console.log("WebGL FXAA frame executor tests passed");
}

await run();
