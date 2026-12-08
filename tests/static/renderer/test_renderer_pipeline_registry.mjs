import assert from "node:assert/strict";
import { Camera } from "../../../src/cameras/Camera.ts";
import { Logger } from "../../../src/foundation/Logger.ts";
import { Renderer } from "../../../src/rendering/Renderer.ts";
import { Material } from "../../../src/materials/Material.ts";
import { MeshAsset } from "../../../src/meshes/MeshAsset.ts";
import { MeshInstance } from "../../../src/meshes/MeshInstance.ts";
import { DirectionalLight } from "../../../src/lights/DirectionalLight.ts";
import { installNoopPostProcessAdapter } from "../../helpers/postprocess.mjs";
import { TestRenderBackend } from "../../helpers/TestRenderBackend.mjs";

class RegistryBackend extends TestRenderBackend {
	constructor() {
		super();
		this.type = "webgpu";
		this.capabilities = {
			sh: false,
			shadows: false,
			reflection: false,
			environment: false,
			clusteredLighting: false,
			oit: false,
			postProcess: false,
		};
		installNoopPostProcessAdapter(
			this,
			"webgpu"
		);
		this.frameScheduling = "always";
		this.contexts = [];
		this.executedPasses = [];
		this.skippedPasses = [];
		this.beginFrameCalls = 0;
		this.endFrameCalls = 0;
		this.abortFrameCalls = 0;
		this.abortErrors = [];
		this.throwInBeginFrame = null;
		this.throwOnPass = null;
	}

	resize() {}

	getAttachments({ width, height }) {
		return {
			width,
			height,
			pixels: new Uint8ClampedArray(width * height * 4),
			depthBuffer: new Float32Array(width * height),
			normalBuffer: new Float32Array(width * height * 3),
		};
	}

	beginFrame(context) {
		this.beginFrameCalls++;
		this.contexts.push(context);
		if (this.throwInBeginFrame) {
			throw this.throwInBeginFrame;
		}
	}

	executePass(pass) {
		this.executedPasses.push(pass.stage);
		if (this.throwOnPass && pass.stage === this.throwOnPass.stage) {
			throw this.throwOnPass.error;
		}
	}

	skipPass(pass) {
		this.skippedPasses.push(pass.stage);
	}

	endFrame() {
		this.endFrameCalls++;
	}

	abortFrame(error) {
		this.abortFrameCalls++;
		this.abortErrors.push(error);
	}
}

function createRenderer(backend, { postProcess = false } = {}) {
	const canvas = {
		width: 320,
		height: 180,
		getBoundingClientRect() {
			return { width: 320, height: 180 };
		},
	};
	const renderer = new Renderer(canvas, backend, new Camera());
	if (!postProcess) {
		renderer.postProcess.getPass("tonemap").disable();
		renderer.postProcess.getPass("gamma").disable();
	}
	renderer.features.enableReflection = false;
	renderer.scene.environment.backgroundEnabled = false;
	return renderer;
}

async function testRendererAbortsBackendFrameOnPassFailure() {
	const backend = new RegistryBackend();
	const renderer = createRenderer(backend);
	const error = new Error("main pass failed");
	backend.throwOnPass = {
		stage: "main-opaque",
		error,
	};

	let caught = null;
	try {
		await renderer.renderFrame(16);
	} catch (caughtError) {
		caught = caughtError;
	}
	assert.strictEqual(caught, error);
	assert.equal(backend.beginFrameCalls, 1);
	assert.equal(backend.endFrameCalls, 0);
	assert.equal(backend.abortFrameCalls, 1);
	assert.strictEqual(backend.abortErrors[0], error);
}

async function testRendererAbortsPartialBeginFrameFailure() {
	const backend = new RegistryBackend();
	const renderer = createRenderer(backend);
	const error = new Error("begin frame failed");
	backend.throwInBeginFrame = error;

	let caught = null;
	try {
		await renderer.renderFrame(16);
	} catch (caughtError) {
		caught = caughtError;
	}
	assert.strictEqual(caught, error);
	assert.equal(backend.beginFrameCalls, 1);
	assert.equal(backend.endFrameCalls, 0);
	assert.equal(backend.abortFrameCalls, 1);
	assert.strictEqual(backend.abortErrors[0], error);
}

async function testRendererSuccessfulFrameEndsWithoutScheduling() {
	const backend = new RegistryBackend();
	const renderer = createRenderer(backend, { postProcess: true });
	let frameEndEvents = 0;
	let scheduledFrames = 0;
	renderer.on("frameend", () => {
		frameEndEvents++;
	});
	globalThis.requestAnimationFrame = () => {
		scheduledFrames++;
		return scheduledFrames;
	};

	const result = await renderer.renderFrame(16);
	assert.equal(result.rendered, true);
	assert.equal(result.incremental.plannedCoverage.mode, "full");
	assert.equal(result.incremental.finalOutputCoverage.mode, "full");

	assert.equal(backend.beginFrameCalls, 1);
	assert.equal(backend.endFrameCalls, 1);
	assert.equal(backend.abortFrameCalls, 0);
	assert.equal(frameEndEvents, 1);
	assert.equal(scheduledFrames, 0);
	const context = backend.contexts.at(-1);
	assert.ok(context.framePlan);
	assert.ok(
		context.framePlan.backendPasses.some(
			(pass) => pass.stage === "main-opaque"
		)
	);
	assert.equal(
		context.framePlan.stageOrder.find(
			(stage) => stage.id === "main-opaque"
		)?.kind,
		"backend-pass"
	);
	assert.deepEqual(
		context.framePlan.backendPasses.find(
			(pass) => pass.stage === "main-opaque"
		)?.dependsOn,
		["reflection", "shadow"]
	);
	assert.equal(
		context.framePlan.backendPasses.some(
			(pass) => pass.stage === "postprocess"
		),
		true
	);
	assert.equal(
		context.framePlan.stageOrder.find(
			(stage) => stage.id === "postprocess"
		)?.kind,
		"backend-pass"
	);
	assert.deepEqual(
		context.framePlan.backendPasses.find(
			(pass) => pass.stage === "postprocess"
		)?.dependsOn,
		["particles"]
	);
}

async function testBackendDirtyRectsProducePartialCoverage() {
	const backend = new RegistryBackend();
	const renderer = createRenderer(backend);
	await renderer.renderFrame(0);

	backend.attachContext.events.emit({
		type: "render-invalidated",
		reason: "texture",
		dirtyRects: [{ x: 64, y: 32, width: 8, height: 8 }],
	});
	const result = await renderer.renderFrame(16);

	assert.equal(result.rendered, true);
	assert.equal(result.incremental.plan.forceFullFrame, false);
	assert.equal(result.incremental.plannedCoverage.mode, "partial");
	assert.ok(result.incremental.plan.dirtyAreaRatio > 0);
	assert.ok(result.incremental.plan.dirtyAreaRatio < 1);
}

async function testRendererReturnsUnchangedCoverageForCleanFrame() {
	const backend = new RegistryBackend();
	backend.frameScheduling = "on-demand";
	const renderer = createRenderer(backend);
	await renderer.renderFrame(0);
	const result = await renderer.renderFrame(16);
	assert.equal(result.rendered, false);
	assert.equal(result.reason, "clean");
	assert.equal(result.incremental.plannedCoverage.mode, "unchanged");
	assert.equal(result.incremental.finalOutputCoverage.mode, "unchanged");
}

async function testFailedFramesRetryWithFullCoverage() {
	const attempts = ["begin", "main-opaque", "end"].flatMap((stage) =>
		[false, true].map((invalidateDuringFailure) => [stage, invalidateDuringFailure]),
	);
	for (const [failureStage, invalidateDuringFailure] of attempts) {
		const backend = new RegistryBackend();
		backend.frameScheduling = "on-demand";
		const renderer = createRenderer(backend);
		try {
			await renderer.renderFrame(0);
			const completedStats = renderer.getLastIncrementalFrameStats();
			backend.attachContext.events.emit({
				type: "render-invalidated",
				reason: "texture",
				dirtyRects: [{ x: 64, y: 32, width: 8, height: 8 }],
			});
			const error = new Error(`failed ${failureStage}`);
			const operation = failureStage === "begin" ? "beginFrame" :
				failureStage === "end" ? "endFrame" : "executePass";
			const original = backend[operation];
			backend[operation] = function (...args) {
				if (operation !== "executePass" || args[0].stage === failureStage) {
					if (invalidateDuringFailure) {
						this.attachContext.events.emit({
							type: "render-invalidated",
							reason: "material",
							dirtyRects: [{ x: 192, y: 96, width: 8, height: 8 }],
						});
					}
					throw error;
				}
				return original.apply(this, args);
			};
			await assert.rejects(() => renderer.renderFrame(16), (caught) => caught === error);
			assert.deepEqual(renderer.getLastIncrementalFrameStats(), completedStats);
			backend[operation] = original;

			const retry = await renderer.renderFrame(32);
			assert.equal(retry.rendered, true, `${failureStage}: failed work must be retried`);
			assert.equal(retry.incremental.plan.forceFullFrame, true);
			assert.equal(retry.incremental.plan.dirtyAreaRatio, 1);
			assert.ok(retry.incremental.plan.reasonMask & (1 << 5), "retain consumed texture work");
			if (invalidateDuringFailure) {
				assert.ok(retry.incremental.plan.reasonMask & (1 << 4),
					"retain requests during failure");
			}
			assert.equal((await renderer.renderFrame(48)).rendered, false);

			backend.attachContext.events.emit({
				type: "render-invalidated", reason: "texture",
				dirtyRects: [{ x: 64, y: 32, width: 8, height: 8 }],
			});
			const partial = await renderer.renderFrame(64);
			assert.equal(partial.incremental.plan.forceFullFrame, false);
			assert.ok(partial.incremental.plan.dirtyAreaRatio < 1);
		} finally {
			await renderer.destroy();
		}
	}
}

async function testRendererRegistrationsRemainIndependent() {
	const backends = [new RegistryBackend(), new RegistryBackend()];
	const renderers = backends.map(createRenderer);
	try {
		for (const renderer of renderers) await renderer.renderFrame(0);

		for (const [index, renderer] of renderers.entries()) {
			const stage = `isolated-stage-${index}`;
			renderer.pipeline.registerPipelineStage({
				id: stage, kind: "backend-pass", dependsOn: ["main-opaque"],
				shouldRun: () => true,
			});
		}
		for (const [index, renderer] of renderers.entries()) {
			backends[index].executedPasses.length = 0;
			renderer.requestRender("unknown");
			await renderer.renderFrame(16);
			assert.ok(backends[index].executedPasses.includes(`isolated-stage-${index}`));
			assert.equal(
				backends[index].executedPasses.includes(`isolated-stage-${1 - index}`),
				false,
			);
		}
	} finally {
		for (const renderer of renderers) await renderer.destroy();
	}
}

async function testUnknownSceneReasonTriggersConservativeFullFrame() {
	const renderer = createRenderer(new RegistryBackend());
	try {
		await renderer.renderFrame(0);
		let now = 0;
		for (const reason of [
			"unrecognized-scene-reason", "reflection-probe",
			"postfx-light", "postfx-standard", "postfx-cinematic",
		]) {
			renderer.scene.invalidate(reason);
			now += 16;
			const { incremental } = await renderer.renderFrame(now);
			assert.equal(incremental.plan.reasonMask, 1, reason);
			assert.equal(incremental.plan.forceFullFrame, true, reason);
			assert.equal(incremental.plan.temporalHistoryReset, true, reason);
			assert.equal(incremental.plan.firstPass, null, reason);
		}
	} finally {
		await renderer.destroy();
	}
}

async function testIncrementalDecisionsOnRenderedFrames() {
	const renderer = createRenderer(new RegistryBackend());
	try {
		let now = 0;
		await renderer.renderFrame(now);
		const cases = [
			// Reasons, accumulated mask, first pass, full replay, history reset.
			[[], 0, null, false, false],
			[["interaction"], 1 << 9, "main-opaque", false, false],
			[["texture", "physics"], (1 << 5) | (1 << 10), "particle-sim", false, true],
			[["decal"], 1 << 12, "main-opaque", false, true],
			[["probe-capture"], 1 << 13, null, true, true],
			[["render-target"], 1 << 14, null, true, true],
			[["particles"], 1 << 11, null, true, true],
			[["postfx", "physics"], (1 << 8) | (1 << 10), null, true, true],
		];
		for (const [reasons, reasonMask, firstPass, forceFullFrame, temporalHistoryReset] of cases) {
			for (const reason of reasons) renderer.requestRender(reason);
			now += 16;
			const { incremental } = await renderer.renderFrame(now);
			const plan = incremental.plan;
			assert.equal(plan.reasonMask, reasonMask);
			assert.equal(plan.firstPass, firstPass);
			assert.equal(plan.forceFullFrame, forceFullFrame);
			assert.equal(plan.temporalHistoryReset, temporalHistoryReset);
		}
		renderer.setIncrementalRendering({ enabled: false });
		await renderer.renderFrame(now + 16);
		renderer.requestRender("texture");
		const { incremental } = await renderer.renderFrame(now + 32);
		assert.equal(incremental.plan.forceFullFrame, true);
		assert.equal(incremental.plan.temporalHistoryReset, true);
		assert.equal(incremental.plan.firstPass, null);
	} finally {
		await renderer.destroy();
	}
}

async function testNonLocalSceneEffectsReplayProducersAndReceivers() {
	for (const effect of ["shadow", "reflection"]) {
		for (const explicitReason of [false, true]) {
			const backend = new RegistryBackend();
			backend.capabilities.shadows = true;
			backend.capabilities.reflection = true;
			const renderer = createRenderer(backend);
			renderer.camera.position.set(0, 0, 4);
			renderer.features.enableReflection = effect === "reflection";
			const mesh = (material) => renderer.scene.add(new MeshInstance({
				mesh: MeshAsset.fromFaces([{
					material,
					vertices: [
						{ x: -0.1, y: -0.1, z: 0 },
						{ x: 0.1, y: -0.1, z: 0 },
						{ x: 0, y: 0.1, z: 0 },
					],
				}]),
			}));
			const moving = mesh(new Material());
			moving.position.x = -0.5;
			const receiver = mesh(new Material(effect === "reflection" ? {
				reflectivity: 0.5,
				mirrorPlane: { normal: { x: 0, y: 0, z: 1 }, constant: 0 },
			} : {}));
			receiver.position.x = 0.5;
			if (effect === "shadow") {
				const light = renderer.scene.add(new DirectionalLight());
				renderer.scene.shadows.bind(light, renderer.scene.shadows.createSingle());
			}
			try {
				await renderer.renderFrame(0);
				backend.executedPasses.length = 0;
				moving.position.x += 0.05;
				if (explicitReason) renderer.requestRender("transform");
				const result = await renderer.renderFrame(16);
				if (!explicitReason) assert.equal(result.incremental.plan.reasonMask, 0);
				assert.equal(result.incremental.plan.forceFullFrame, true,
					`${effect}: receiver influence is not limited to the moving packet's bounds`);
				assert.equal(result.incremental.plan.dirtyAreaRatio, 1);
				assert.ok(backend.executedPasses.includes(effect));
				assert.ok(backend.executedPasses.indexOf(effect) <
					backend.executedPasses.indexOf("main-opaque"));

				if (effect === "shadow") {
					moving.position.x = 100;
					await renderer.renderFrame(32);
					moving.position.x++;
					const offscreen = await renderer.renderFrame(48);
					assert.equal(offscreen.incremental.plan.forceFullFrame, true,
						"offscreen caster changes must still redraw visible receivers");
				}
			} finally {
				await renderer.destroy();
			}
		}
	}
}

async function testRendererWarnsForMissingRendererStageExecutor() {
	const backend = new RegistryBackend();
	const renderer = createRenderer(backend);
	const warnings = [];

	Logger.configure({
		level: "warn",
		resetOnceKeys: true,
		sink: {
			warn: (...args) => {
				warnings.push(args.map((arg) => String(arg)).join(" "));
			},
		},
	});
	try {
		renderer.pipeline.registerPipelineStage({
			id: "custom-renderer-stage",
			kind: "renderer",
			dependsOn: ["postprocess"],
		});
		await renderer.renderFrame(16);
	} finally {
		Logger.reset();
	}

	assert.ok(
		warnings.some((message) =>
			message.includes("renderer-stage-executor-missing-custom-renderer-stage")
		)
	);
}

async function run() {
	const originalWindow = globalThis.window;
	const originalRAF = globalThis.requestAnimationFrame;

	try {
		globalThis.window = { devicePixelRatio: 1 };
		globalThis.requestAnimationFrame = () => 0;

		await testRendererAbortsBackendFrameOnPassFailure();
		await testRendererAbortsPartialBeginFrameFailure();
		await testRendererSuccessfulFrameEndsWithoutScheduling();
		await testBackendDirtyRectsProducePartialCoverage();
		await testRendererReturnsUnchangedCoverageForCleanFrame();
		await testFailedFramesRetryWithFullCoverage();
		await testRendererRegistrationsRemainIndependent();
		await testUnknownSceneReasonTriggersConservativeFullFrame();
		await testIncrementalDecisionsOnRenderedFrames();
		await testNonLocalSceneEffectsReplayProducersAndReceivers();
		await testRendererWarnsForMissingRendererStageExecutor();

		const backend = new RegistryBackend();
		const renderer = createRenderer(backend);

		await renderer.renderFrame(0);
		backend.executedPasses.length = 0;
		backend.skippedPasses.length = 0;

		const customPassId = "custom-registry-pass";
		renderer.pipeline.registerPipelineStage({
			id: customPassId,
			kind: "backend-pass",
			dependsOn: ["main-opaque"],
			shouldRun: () => true,
		});

		try {
			backend.attachContext.events.emit({
				type: "render-invalidated",
				reason: "texture",
				dirtyRects: [{ x: 64, y: 32, width: 8, height: 8 }],
			});
			const result = await renderer.renderFrame(16);

			const stats = renderer.getLastIncrementalFrameStats();
			assert.equal(stats.firstPass, "main-opaque");
			assert.equal(stats.forceFullFrame, false);
			assert.equal(result.incremental.plannedCoverage.mode, "partial");
			assert.ok(stats.dirtyAreaRatio > 0 && stats.dirtyAreaRatio < 1);
			assert.equal(result.incremental.finalOutputCoverage.mode, "full");
			assert.equal(backend.skippedPasses.includes("postprocess"), true);
			assert.ok(backend.executedPasses.includes("main-opaque"));
			assert.ok(backend.executedPasses.includes(customPassId));
			const framePlan = backend.contexts.at(-1).framePlan;
			assert.ok(framePlan);
			assert.ok(
				framePlan.backendPasses.some(
					(pass) => pass.stage === customPassId && pass.enabled
				)
			);
		} finally {
			renderer.pipeline.unregisterPipelineStage(customPassId);
		}

		console.log("Renderer pipeline registry tests passed");
	} finally {
		globalThis.window = originalWindow;
		globalThis.requestAnimationFrame = originalRAF;
	}
}

await run();
