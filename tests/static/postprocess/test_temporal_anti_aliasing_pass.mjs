import assert from "node:assert/strict";

import {
	TemporalAntiAliasingPass,
} from "../../../src/postprocess/index.ts";
import { BackendPostProcessRuntime } from "../../../src/postprocess/BackendPostProcessRuntime.ts";
import {
	clampHistoryToNeighborhoodYCoCg,
	reprojectHistoryUv,
	rgbToYCoCg,
} from "../../../src/maths/Misc.ts";
import {
	createPostProcessTestImplementations,
	createResolvedPostProcess,
} from "../../helpers/postprocess.mjs";

const testImplementations = createPostProcessTestImplementations();

function createSoftwareExecutor() {
	return {
		backend: "software",
		created: [],
		fallbackCalls: [],
		createResource(desc) {
			const handle = {
				id: desc.id,
				backend: "software",
				width: desc.width,
				height: desc.height,
				format: desc.format,
				resource: new Float32Array(desc.width * desc.height * 4),
			};
			this.created.push(handle);
			return handle;
		},
		destroyResource() {},
		createGBufferBridge(context) {
			return createGBuffer(context);
		},
		createPassExecutionContext(request) {
			if (request.passId !== "taa") {
				return undefined;
			}
			return {
				attachments: request.frameContext.attachments,
				resources: {
					color: {
						input: request.frameContext.sceneColor,
						output: request.frameContext.sceneColor,
					},
				},
			};
		},
		executePass(passId) {
			this.fallbackCalls.push(passId);
			return { ran: true };
		},
	};
}

function createFrameContext() {
	const width = 2;
	const height = 2;
	const pixels = new Uint8ClampedArray([
		64, 32, 16, 255,
		64, 32, 16, 255,
		64, 32, 16, 255,
		64, 32, 16, 255,
	]);
	const motionBuffer = new Float32Array(width * height * 4);
	const sceneColor = new Float32Array(width * height * 4);
	for (let i = 0; i < width * height; i++) {
		sceneColor[i << 2] = 4;
		sceneColor[(i << 2) + 1] = 0.5;
		sceneColor[(i << 2) + 2] = 0.25;
		sceneColor[(i << 2) + 3] = 1;
	}
	for (let i = 0; i < width * height; i++) {
		motionBuffer[(i << 2) + 2] = 1;
	}
	return {
		sceneColor,
		attachments: {
			width,
			height,
			pixels,
			depthBuffer: new Float32Array(width * height),
			normalBuffer: new Float32Array(width * height * 3),
			motionBuffer,
		},
		features: {},
		postProcess: createResolvedPostProcess(
			{
				taa: { enabled: true, options: { sharpen: 0 } },
				gamma: { enabled: false },
			},
			"software"
		),
		shadowMaps: new Map(),
		scene: {
			camera: {
				type: "perspective",
				fov: 60,
				aspectRatio: 1,
				near: 0.1,
				far: 100,
			},
		},
		shAmbientCoeffs: [],
		incremental: {
			enabled: false,
			forceFullFrame: true,
			dirtyRects: [{ x: 0, y: 0, width, height }],
			dirtyTileSize: 64,
			dirtyTileColumns: 1,
			dirtyTileRows: 1,
			dirtyTiles: [0],
			dirtyAreaRatio: 1,
			firstPass: null,
			reasonMask: 0,
			temporalHistoryReset: false,
		},
		transient: new Map(),
	};
}

function createGBuffer(context) {
	return {
		width: context.attachments.width,
		height: context.attachments.height,
		normalSpace: "view",
		depthEncoding: "linear-view-z",
		motionEncoding: "ndc-delta",
		channels: {
			motion: {
				semantic: "motion",
				width: context.attachments.width,
				height: context.attachments.height,
				handle: {
					backend: "software",
					data: context.attachments.motionBuffer,
					stride: 4,
				},
			},
		},
		worldPosition: {
			source: "derived",
			available: true,
		},
	};
}

async function testTAADescriptorAndImplementationRoute() {
	const pass = new TemporalAntiAliasingPass({ enabled: true });
	assert.equal(pass.id, "taa");
	assert.equal(pass.supportsBackend("software"), false);
	assert.equal(pass.supportsBackend("webgpu"), true);
	assert.equal(pass.supportsBackend("webgl"), true);

	for (const backend of ["webgpu", "webgl"]) {
		const implementation = testImplementations.get(pass, backend);
		const declaration = implementation.describeExecution({});
		assert.deepEqual(
			declaration.gBuffer.map((entry) => entry.semantic),
			["motion"]
		);
		assert.deepEqual(
			declaration.histories.map((history) => history.descriptor.id),
			["taa", "motion"]
		);
		assert.equal(typeof implementation.execute, "function");
	}
	assert.deepEqual(pass.resolveFrameRequirements({ options: pass.normalizeOptions() }), {
		cameraJitter: { sequence: "halton-2-3", scale: 1 },
	});

	const executor = createSoftwareExecutor();
	const frameContext = createFrameContext();
	const runtime = new BackendPostProcessRuntime({
		executor,
		backend: { type: "software" },
	});
	await runtime.execute(frameContext);

	assert.deepEqual(executor.fallbackCalls, []);
	assert.deepEqual(executor.created, []);
	assert.equal(frameContext.sceneColor[0], 4);
}

function testTAAReprojection() {
	const uv = reprojectHistoryUv([0.4, 0.6], [0.2, -0.4]);
	assert.ok(Math.abs(uv[0] - 0.3) < 1e-6);
	assert.ok(Math.abs(uv[1] - 0.4) < 1e-6);
}

function testTAANeighborhoodClamp() {
	const neighborhood = [
		[0.2, 0.2, 0.2],
		[0.3, 0.3, 0.3],
		[0.4, 0.4, 0.4],
		[0.5, 0.5, 0.5],
	];
	const clamped = clampHistoryToNeighborhoodYCoCg([2, 0, 0], neighborhood, 0);
	const clampedYCoCg = rgbToYCoCg(clamped);
	const neighborhoodYCoCg = neighborhood.map((rgb) => rgbToYCoCg(rgb));

	const minY = Math.min(...neighborhoodYCoCg.map((v) => v[0]));
	const maxY = Math.max(...neighborhoodYCoCg.map((v) => v[0]));
	const minCo = Math.min(...neighborhoodYCoCg.map((v) => v[1]));
	const maxCo = Math.max(...neighborhoodYCoCg.map((v) => v[1]));
	const minCg = Math.min(...neighborhoodYCoCg.map((v) => v[2]));
	const maxCg = Math.max(...neighborhoodYCoCg.map((v) => v[2]));

	assert.ok(clampedYCoCg[0] >= minY && clampedYCoCg[0] <= maxY);
	assert.ok(clampedYCoCg[1] >= minCo && clampedYCoCg[1] <= maxCo);
	assert.ok(clampedYCoCg[2] >= minCg && clampedYCoCg[2] <= maxCg);

	const meanNeighborhood = [
		[0.2, 0.2, 0.2],
		[0.8, 0.8, 0.8],
	];
	const toMean = clampHistoryToNeighborhoodYCoCg(
		[5, 5, 5],
		meanNeighborhood,
		0
	);
	assert.ok(Math.abs(toMean[0] - 0.5) < 1e-6);
	assert.ok(Math.abs(toMean[1] - 0.5) < 1e-6);
	assert.ok(Math.abs(toMean[2] - 0.5) < 1e-6);
}

testTAAReprojection();
testTAANeighborhoodClamp();
await testTAADescriptorAndImplementationRoute();
testImplementations.destroy();
console.log("TemporalAntiAliasingPass tests passed");
