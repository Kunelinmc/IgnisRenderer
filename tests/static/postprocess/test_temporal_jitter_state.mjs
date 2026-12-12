import assert from "node:assert/strict";

import { Camera } from "../../../src/cameras/Camera.ts";
import { OrthographicCamera } from "../../../src/cameras/OrthographicCamera.ts";
import { Scene } from "../../../src/core/Scene.ts";
import { Renderer } from "../../../src/rendering/Renderer.ts";
import { SoftwareBackend } from "../../../src/backends/software/SoftwareBackend.ts";
import { TemporalAntiAliasingPass } from "../../../src/postprocess/passes/TemporalAntiAliasingPass.ts";
import { computeHaltonJitterNDC, halton } from "../../../src/maths/Misc.ts";

if (!globalThis.window) {
	globalThis.window = { devicePixelRatio: 1 };
}

function createCanvas(width = 100, height = 50) {
	return {
		width,
		height,
		clientWidth: width,
		clientHeight: height,
		getBoundingClientRect() {
			return { width, height };
		},
		getContext() {
			return null;
		},
	};
}

function createRecordingBackend(options = {}) {
	const captured = [];
	let failNextEndFrame = false;
	const baseBackend = new SoftwareBackend();
	return {
		type: "webgpu",
		profile: { ...baseBackend.profile, id: "webgpu" },
		extensions: baseBackend.extensions,
		captured,
		setFailNextEndFrame(value) {
			failNextEndFrame = value;
		},
		attach() {},
		async initialize() {},
		resize() {},
		getAttachments({ width, height }) {
			return { width, height };
		},
		beginFrame(context) {
			captured.push(context.scene.temporalCamera);
		},
		executePass() {},
		skipPass() {},
		endFrame() {
			if (failNextEndFrame) {
				failNextEndFrame = false;
				throw new Error("simulated endFrame failure");
			}
		},
		abortFrame() {},
		destroy() {},
		...options,
	};
}

function createRendererWithBackend(backend, camera, width = 100, height = 50) {
	const renderer = new Renderer(createCanvas(width, height), backend, camera);
	camera.updateMatrices();
	renderer.postProcess.registerPass(
		new TemporalAntiAliasingPass({ enabled: true, options: { jitterScale: 2 } }),
	);
	return { renderer, scene: renderer.scene };
}

async function testPerspectiveJitterTracksPreviousSampleAndCommits() {
	const backend = createRecordingBackend();
	const camera = new Camera();
	camera.position.set(0, 0, 5);
	const { renderer } = createRendererWithBackend(backend, camera, 100, 50);
	await renderer.initialize();

	await renderer.renderFrame();
	const firstMatrix = camera.viewProjectionMatrix.clone();
	const expectedFirst = computeHaltonJitterNDC(0, 100, 50, 2);
	assert.deepEqual(backend.captured[0].jitterCurrentPrev, [
		expectedFirst[0],
		expectedFirst[1],
		0,
		0,
	]);
	assert.equal(backend.captured[0].previousViewProjection, null);

	// Frame 1 commits and advances jitter + previousViewProjection.
	renderer.requestRender("interaction");
	await renderer.renderFrame();
	const expectedSecond = computeHaltonJitterNDC(1, 100, 50, 2);
	assert.deepEqual(backend.captured[1].jitterCurrentPrev, [
		expectedSecond[0],
		expectedSecond[1],
		expectedFirst[0],
		expectedFirst[1],
	]);
	assert.deepEqual(
		backend.captured[1].previousViewProjection?.elements,
		firstMatrix.elements,
	);

	// Aborted frame must not commit temporal camera state; subsequent recovery
	// frame replays with reset history.
	backend.setFailNextEndFrame(true);
	renderer.requestRender("interaction");
	await assert.rejects(() => renderer.renderFrame(), /simulated endFrame failure/);
	const expectedThird = computeHaltonJitterNDC(2, 100, 50, 2);
	assert.deepEqual(backend.captured[2].jitterCurrentPrev, [
		expectedThird[0],
		expectedThird[1],
		expectedSecond[0],
		expectedSecond[1],
	]);

	renderer.requestRender("interaction");
	await renderer.renderFrame();
	assert.deepEqual(backend.captured[3].jitterCurrentPrev, [
		expectedFirst[0],
		expectedFirst[1],
		0,
		0,
	]);
	assert.equal(backend.captured[3].previousViewProjection, null);
}

async function testOrthographicAndResizeResetHistory() {
	const backend = createRecordingBackend();
	const camera = new Camera();
	camera.position.set(0, 0, 5);
	const { renderer, scene } = createRendererWithBackend(backend, camera, 64, 64);
	renderer.postProcess.getPass("taa")?.setOptions({ jitterScale: 1 });
	await renderer.initialize();

	await renderer.renderFrame();
	assert.notDeepEqual(backend.captured[0].jitterCurrentPrev, [0, 0, 0, 0]);

	// Switching to an orthographic camera resets history and produces zero jitter.
	const ortho = new OrthographicCamera(-10, 10, 10, -10, 0.1, 100);
	scene.add(ortho);
	ortho.updateMatrices();
	renderer.setCamera(ortho);
	await renderer.renderFrame();
	assert.deepEqual(backend.captured[1].jitterCurrentPrev, [0, 0, 0, 0]);
	assert.equal(backend.captured[1].previousViewProjection, null);

	// Switching back to perspective restarts from frame index 0 with zero previous jitter.
	renderer.setCamera(camera);
	await renderer.renderFrame();
	const expected = computeHaltonJitterNDC(0, 64, 64, 1);
	assert.deepEqual(backend.captured[2].jitterCurrentPrev, [
		expected[0],
		expected[1],
		0,
		0,
	]);
	assert.equal(backend.captured[2].previousViewProjection, null);
}

function testHaltonSequenceAndJitterRange() {
	assert.equal(halton(1, 2), 0.5);
	assert.equal(halton(2, 2), 0.25);
	assert.equal(halton(3, 2), 0.75);
	assert.equal(halton(1, 3), 1 / 3);
	assert.equal(halton(2, 3), 2 / 3);

	const jA = computeHaltonJitterNDC(5, 1920, 1080, 1);
	const jB = computeHaltonJitterNDC(5, 1920, 1080, 1);
	const jCycleA = computeHaltonJitterNDC(0, 1920, 1080, 1, 16);
	const jCycleB = computeHaltonJitterNDC(16, 1920, 1080, 1, 16);
	assert.deepEqual(jA, jB);
	assert.notDeepEqual(jCycleA, jCycleB);
	assert.ok(Number.isFinite(jA[0]) && Number.isFinite(jA[1]));
	assert.ok(Math.abs(jA[0]) <= 1 / 1920);
	assert.ok(Math.abs(jA[1]) <= 1 / 1080);
}

testHaltonSequenceAndJitterRange();
await testPerspectiveJitterTracksPreviousSampleAndCommits();
await testOrthographicAndResizeResetHistory();
console.log("Temporal jitter state tests passed");
