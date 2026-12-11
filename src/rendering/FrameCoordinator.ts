import { Camera, CameraType } from "../cameras/Camera";
import {
	LightProbe,
	LightType,
	ReflectionProbe,
} from "../lights";
import { Matrix4 } from "../maths/Matrix4";
import { computeHaltonJitterNDC } from "../maths/Misc";
import { SH } from "../maths/SH";
import { Scene } from "../core/Scene";
import { Logger } from "../foundation/Logger";
import type { TransientStore } from "../foundation/TransientStore";
import { LODMeshInstance } from "../meshes/LODMeshInstance";
import { ShaderMaterial } from "../materials/ShaderMaterial";
import { resolveFeatureState } from "../pipeline/FeatureResolver";
import {
	DEFAULT_RENDERER_STAGE_IDS,
	type DefaultRendererStageId,
} from "../pipeline/defaultPipeline";
import {
	hasPostProcessExecutionPasses,
	PostProcessPassRegistry,
	resolvePostProcessFrameRequirements,
	type ResolvedPostProcessState,
} from "../postprocess";
import {
	type RenderTargetJobRegistrySnapshot,
	type RenderTargetHandle,
	type RenderTargetManager,
} from "./CustomRenderTargets";
import { AnimationRuntime } from "../simulation/animation/AnimationRuntime";
import { ANIMATION_DEFORMATION_STATES_KEY } from "../simulation/animation/types";
import { PreparedSceneBuilder } from "../pipeline/PreparedSceneBuilder";
import {
	PreparedSceneCache,
	type PreparedSceneCacheBuildResult,
} from "../pipeline/PreparedSceneCache";
import { ProbeCaptureRuntime } from "../lights/runtime/ProbeCaptureRuntime";
import type {
	ProbeCaptureFaceRequest,
	ProbeCaptureSource,
} from "../lights/runtime/ProbeCaptureRuntime";
import { TextureFormat } from "../core/TextureFormat";
import type { RendererStageDefinition } from "../pipeline/RendererStageGraph";
import { isLocalizedLightProbe } from "../lights/runtime/lightProbeRuntime";
import { refreshReflectionProbeCaches } from "../lights/runtime/reflectionProbeRuntime";
import {
	type FrameContext,
	type FramePassStage,
	type FrameTemporalCamera,
} from "../pipeline/types";
import { RenderPipelineRegistry } from "../pipeline/RenderPipelineRegistry";
import { resolveFramePassRequirements } from "../pipeline/FramePassRequirements";
import { ShadowPlanner } from "../lights/shadows/ShadowPlanner";
import type { RendererFeatures } from "./Renderer";
import type { AnimationSystem } from "../animation/AnimationSystem";
import type { PhysicsSystem } from "../physics";
import type { SHCoefficients } from "../maths/types";
import {
	buildDirtyTileCoverage,
	createIncrementalTileCoverage,
	makeFullScreenRect,
	RENDER_DIRTY_REASON_MASK,
	type IncrementalFrameContext,
	type DirtyRect,
	type DirtyTileCoverage,
	type IncrementalFrameStats,
	type IncrementalFrameStatus,
	type IncrementalRenderingOptions,
} from "../pipeline/incremental";
import type {
	IRenderBackend,
	PresentationAlphaMode,
	WarmupOptions,
	WarmupReport,
} from "../backends/IRenderBackend";
import {
	type RenderBackendExtensionKey,
} from "../backends/BackendExtensions";
import { RendererOcclusionCullingController } from "./RendererOcclusionCullingController";

const _tmpRendererCameraWorldPosition = { x: 0, y: 0, z: 0 };

// Reasons outside this mask require a complete scene replay, including unknown bits.
const LOCAL_DIRTY_REASONS =
	RENDER_DIRTY_REASON_MASK.transform |
	RENDER_DIRTY_REASON_MASK.material |
	RENDER_DIRTY_REASON_MASK.texture |
	RENDER_DIRTY_REASON_MASK.interaction |
	RENDER_DIRTY_REASON_MASK.physics |
	RENDER_DIRTY_REASON_MASK.decal;

const HISTORY_PRESERVING_DIRTY_REASONS =
	RENDER_DIRTY_REASON_MASK.texture | RENDER_DIRTY_REASON_MASK.interaction;

const PROBE_FACE_DIRECTIONS = [
	{ x: 1, y: 0, z: 0 }, { x: -1, y: 0, z: 0 },
	{ x: 0, y: 1, z: 0 }, { x: 0, y: -1, z: 0 },
	{ x: 0, y: 0, z: 1 }, { x: 0, y: 0, z: -1 },
];
const PROBE_FACE_UP_VECTORS = [
	{ x: 0, y: -1, z: 0 }, { x: 0, y: -1, z: 0 },
	{ x: 0, y: 0, z: 1 }, { x: 0, y: 0, z: -1 },
	{ x: 0, y: -1, z: 0 }, { x: 0, y: -1, z: 0 },
];

type RenderSceneFrame = ReturnType<typeof PreparedSceneBuilder.build>;
type RenderSceneFeatureState = ReturnType<typeof resolveFeatureState>;
type RendererStageExecutor = (
	delegate: FrameCoordinatorDelegate,
	state: RenderSceneFrameState
) => void | Promise<void>;
type DefaultRendererStageExecutors = Record<
	DefaultRendererStageId,
	RendererStageExecutor
>;

export interface FrameCoordinatorDelegate {
	readonly canvas: HTMLCanvasElement;
	readonly alphaMode: PresentationAlphaMode;
	readonly scene: Scene;
	readonly camera: Camera;
	readonly animationSystem: AnimationSystem;
	readonly physicsSystem: PhysicsSystem | null;
	readonly pipeline: RenderPipelineRegistry;
	readonly postProcess: PostProcessPassRegistry;
	readonly renderTargets: RenderTargetManager;
	readonly features: RendererFeatures;
	readonly incrementalOptions: IncrementalRenderingOptions;
	readonly animationAutoRender: boolean;

	setSHAmbientCoefficients(coeffs: SHCoefficients): void;
	setLastIncrementalFrameStats(stats: IncrementalFrameStats | null): void;

	getBackendExtension<T>(key: RenderBackendExtensionKey<T>): T | null;
	emitPostAnimation(now: number, deltaTime: number, transient: TransientStore): void;
}

function flipProbeFaceRows(data: Float32Array, size: number): Float32Array {
	const rowStride = size * 4;
	const flipped = new Float32Array(data.length);
	for (let row = 0; row < size; row++) {
		const source = row * rowStride;
		const target = (size - row - 1) * rowStride;
		flipped.set(data.subarray(source, source + rowStride), target);
	}
	return flipped;
}

function isRetryableTargetFrameError(error: unknown): boolean {
	const code = (error as { code?: unknown } | null)?.code;
	return code === "context-lost" || code === "device-lost";
}

interface RenderSceneFrameState {
	now: number;
	deltaTimeSeconds: number;
	frameDirtyReasonMask: number;
	backendDirtyRects: readonly DirtyRect[];
	backendInvalidationRequiresFullFrame: boolean;
	transient: TransientStore;
	resolved: RenderSceneFeatureState;
	resolvedPostProcess: ResolvedPostProcessState;
	frame: RenderSceneFrame | null;
	context: FrameContext | null;
	frameStarted: boolean;
	renderTargetJobs: RenderTargetJobRegistrySnapshot | null;
	emittedPostAnimation: boolean;
	stageOrder: RendererStageDefinition[];
	stageIndexById: Map<string, number>;
	hasAnimationStage: boolean;
	initialFullFrameRect: ReturnType<typeof makeFullScreenRect>;
	initialFullFrameTiles: DirtyTileCoverage;
	incrementalFrameContext: IncrementalFrameContext;
	incrementalStartStageIndex: number;
	pendingTemporalCamera: {
		frameIndex: number;
		jitter: [number, number];
		viewProjection: Matrix4;
	} | null;
}

export class FrameCoordinator {
	private readonly _backend: IRenderBackend;
	private readonly _preparedSceneCache = new PreparedSceneCache();
	private readonly _probeCaptureRuntime = new ProbeCaptureRuntime();
	private readonly _occlusionCullingController: RendererOcclusionCullingController;
	private readonly _animationRuntime = new AnimationRuntime();
	private readonly _shadowPlannerState = ShadowPlanner.createState();
	private _probeRenderTarget: { size: number; handle: RenderTargetHandle } | null = null;
	private readonly _stageExecutors: Map<string, RendererStageExecutor>;
	private _temporalJitterFrameIndex = 0;
	private _temporalPreviousJitter: [number, number] = [0, 0];
	private _temporalPreviousViewProjection: Matrix4 | null = null;

	constructor(backend: IRenderBackend) {
		this._backend = backend;
		this._occlusionCullingController = new RendererOcclusionCullingController(
			backend.extensions,
		);
		this._stageExecutors = this._createStageExecutors();
	}

	public reset(): void {
		this._preparedSceneCache.reset();
		this._occlusionCullingController.reset();
		this._temporalJitterFrameIndex = 0;
		this._temporalPreviousJitter = [0, 0];
		this._temporalPreviousViewProjection = null;
	}

	public async warmup(
		delegate: FrameCoordinatorDelegate,
		context: FrameContext,
		options: WarmupOptions,
	): Promise<WarmupReport> {
		if (!this._backend.warmup) {
			const startedAt = Date.now();
			return {
				backend: this._backend.profile.id,
				startedAt,
				finishedAt: startedAt,
				durationMs: 0,
				total: 0,
				compiled: 0,
				skipped: 0,
				failed: 0,
				phases: [],
				errors: [],
			};
		}
		return this._backend.warmup(context, options);
	}

	public async executeFrame(
		delegate: FrameCoordinatorDelegate,
		now: number,
		deltaTime: number,
		frameDirtyReasonMask: number,
		backendDirtyRects: readonly DirtyRect[],
		backendInvalidationRequiresFullFrame: boolean,
		hasParticleSystems: boolean,
		hasActiveAnimations: boolean,
		deltaTimeSeconds: number,
		transient: TransientStore,
	): Promise<IncrementalFrameStatus> {
		const state = this._createRenderSceneFrameState(delegate, {
			now,
			deltaTimeSeconds,
			frameDirtyReasonMask,
			backendDirtyRects,
			backendInvalidationRequiresFullFrame,
			transient,
			hasActiveAnimations,
			hasParticleSystems,
		});

		try {
			for (const stage of state.stageOrder) {
				await this._executeRenderStage(delegate, stage.id, state, deltaTime);
			}

			if (state.frameStarted) {
				await this._backend.endFrame();
				state.frameStarted = false;
			}
			if (state.pendingTemporalCamera) {
				this._temporalJitterFrameIndex = state.pendingTemporalCamera.frameIndex;
				this._temporalPreviousJitter = state.pendingTemporalCamera.jitter;
				this._temporalPreviousViewProjection =
					state.pendingTemporalCamera.viewProjection;
				state.pendingTemporalCamera = null;
			}
			if (state.context?.renderTargetJobs) {
				await delegate.renderTargets.commitFrame(state.context.renderTargetJobs);
			}
			const status = this._createIncrementalFrameStatus(state.incrementalFrameContext);
			delegate.setLastIncrementalFrameStats(status.plan);
			return status;
		} catch (error) {
			if (state.context?.renderTargetJobs) {
				delegate.renderTargets.abortFrame(
					state.context.renderTargetJobs,
					isRetryableTargetFrameError(error) ? undefined : error,
				);
			}
			await this._abortFailedFrame(error, state.frameStarted);
			this._preparedSceneCache.reset();
			throw error;
		}
	}

	/**
	 * Creates the no-op incremental status returned by an on-demand clean frame.
	 *
	 * @internal Owned by `Renderer.renderFrame()`.
	 */
	public createCleanIncrementalFrameStatus(
		delegate: FrameCoordinatorDelegate,
	): IncrementalFrameStatus {
		const { fullFrameTiles } = this._createFullFrameCoverage(delegate);
		const plan: IncrementalFrameStats = {
			enabled: delegate.incrementalOptions.enabled,
			reasonMask: 0,
			forceFullFrame: false,
			temporalHistoryReset: false,
			firstPass: null,
			dirtyRectCount: 0,
			dirtyTileCount: 0,
			dirtyTileSize: fullFrameTiles.tileSize,
			dirtyTileColumns: fullFrameTiles.tileColumns,
			dirtyTileRows: fullFrameTiles.tileRows,
			dirtyAreaRatio: 0,
			dirtyRects: [],
			dirtyTiles: [],
		};
		const coverage = createIncrementalTileCoverage(
			fullFrameTiles.tileSize,
			fullFrameTiles.tileColumns,
			fullFrameTiles.tileRows,
			[],
			"unchanged",
		);
		return {
			plan,
			plannedCoverage: coverage,
			finalOutputCoverage: coverage,
		};
	}

	private _createRenderSceneFrameState(
		delegate: FrameCoordinatorDelegate,
		options: {
			now: number;
			deltaTimeSeconds: number;
			frameDirtyReasonMask: number;
			backendDirtyRects: readonly DirtyRect[];
			backendInvalidationRequiresFullFrame: boolean;
			transient: TransientStore;
			hasActiveAnimations: boolean;
			hasParticleSystems: boolean;
		},
	): RenderSceneFrameState {
		const resolved = resolveFeatureState(
			delegate.features,
			this._backend.profile.capabilities,
			this._backend.profile.id,
		);
		const resolvedPostProcess = delegate.postProcess.createSnapshot(this._backend.profile.id);
		const { fullFrameRect: initialFullFrameRect, fullFrameTiles: initialFullFrameTiles } =
			this._createFullFrameCoverage(delegate);
		const incrementalFrameContext = this._createInitialIncrementalFrameContext(
			options.frameDirtyReasonMask,
			initialFullFrameRect,
			initialFullFrameTiles,
		);
		const stageOrder = delegate.pipeline.getExecutionOrder(
			{
				hasActiveAnimations: options.hasActiveAnimations && delegate.animationAutoRender,
				hasParticleSystems: options.hasParticleSystems,
			},
		);
		const stageIndexById = new Map<string, number>();
		for (let index = 0; index < stageOrder.length; index++) {
			stageIndexById.set(stageOrder[index].id, index);
		}

		return {
			now: options.now,
			deltaTimeSeconds: options.deltaTimeSeconds,
			frameDirtyReasonMask: options.frameDirtyReasonMask,
			backendDirtyRects: options.backendDirtyRects,
			backendInvalidationRequiresFullFrame:
				options.backendInvalidationRequiresFullFrame,
			transient: options.transient,
			resolved,
			resolvedPostProcess,
			frame: null,
			context: null,
			frameStarted: false,
			renderTargetJobs: null,
			emittedPostAnimation: false,
			stageOrder,
			stageIndexById,
			hasAnimationStage: stageOrder.some((stage) => stage.id === "animation-sim"),
			initialFullFrameRect,
			initialFullFrameTiles,
			incrementalFrameContext,
			incrementalStartStageIndex: -1,
			pendingTemporalCamera: null,
		};
	}

	private async _executeRenderStage(
		delegate: FrameCoordinatorDelegate,
		stageId: string,
		state: RenderSceneFrameState,
		deltaTime: number,
	): Promise<void> {
		const executor = this._stageExecutors.get(stageId);
		if (executor) {
			await executor(delegate, state);
			return;
		}
		const stageKind = delegate.pipeline.getStageKind(stageId as FramePassStage);
		if (stageKind === "backend-pass") {
			await this._executeFramePassStage(delegate, stageId, state);
			return;
		}
		if (stageKind === "renderer") {
			const key = `renderer-stage-executor-missing-${stageId}`;
			Logger.warn(
				`[${key}] Renderer pipeline stage "${stageId}" has no internal executor; skipping stage`,
				{ scope: "Renderer", onceKey: key },
			);
			return;
		}
		const key = `renderer-stage-kind-missing-${stageId}`;
		Logger.warn(
			`[${key}] Renderer pipeline stage "${stageId}" is not registered; skipping stage`,
			{ scope: "Renderer", onceKey: key },
		);
	}

	private _createStageExecutors(): Map<string, RendererStageExecutor> {
		const stageIds = DEFAULT_RENDERER_STAGE_IDS;
		const executors: DefaultRendererStageExecutors = {
			[stageIds.featureResolution]: (delegate, state) => {
				state.resolved = resolveFeatureState(
					delegate.features,
					this._backend.profile.capabilities,
					this._backend.profile.id,
				);
				state.resolvedPostProcess = delegate.postProcess.createSnapshot(
					this._backend.profile.id,
				);
				for (const warning of [
					...state.resolved.warnings,
					...state.resolvedPostProcess.getWarnings(),
				]) {
					Logger.warn(
						`[${warning.key}] ${warning.message}`,
						{ scope: "Renderer", onceKey: warning.key },
					);
				}
			},
			[stageIds.animationSim]: (delegate, state) =>
				this._executeAnimationStage(delegate, state),
			[stageIds.physicsSim]: (delegate, state) =>
				this._executePhysicsStage(delegate, state),
			[stageIds.transformUpdate]: (delegate, state) =>
				this._executeTransformUpdateStage(delegate, state),
			[stageIds.deformationUpdate]: (delegate, state) =>
				this._executeDeformationStage(delegate, state),
			[stageIds.lodResolve]: (delegate) => this._resolveLODMeshes(delegate),
			[stageIds.preparedSceneBuild]: (delegate, state) =>
				this._executePreparedSceneBuildStage(delegate, state),
			[stageIds.probeCapture]: (delegate, state) =>
				this._executeProbeCaptureStage(delegate, state),
		};
		return new Map(Object.entries(executors));
	}

	private _executeAnimationStage(
		delegate: FrameCoordinatorDelegate,
		state: RenderSceneFrameState,
	): void {
		const dt = state.deltaTimeSeconds * 1000;
		this._animationRuntime.updatePose(
			delegate.animationSystem,
			state.deltaTimeSeconds,
			state.transient,
			delegate.scene,
		);
		if (!state.emittedPostAnimation) {
			this._emitPostAnimation(delegate, state, dt);
		}
	}

	private async _executePhysicsStage(
		delegate: FrameCoordinatorDelegate,
		state: RenderSceneFrameState,
	): Promise<void> {
		if (delegate.physicsSystem) {
			await delegate.physicsSystem.stepAsync(state.deltaTimeSeconds);
		}
	}

	private _executeTransformUpdateStage(
		delegate: FrameCoordinatorDelegate,
		state: RenderSceneFrameState,
	): void {
		if (!state.emittedPostAnimation) {
			this._emitPostAnimation(delegate, state, state.deltaTimeSeconds * 1000);
		}
		delegate.scene.updateWorldMatrices();
		this._assertCameraInScene(delegate.scene, delegate.camera, "renderScene");
		delegate.camera.updateMatrices();
		refreshReflectionProbeCaches(delegate.scene.getLights());
	}

	private _executeDeformationStage(
		delegate: FrameCoordinatorDelegate,
		state: RenderSceneFrameState
	): void {
		this._animationRuntime.resolveDeformations(
			delegate.animationSystem,
			state.transient,
			delegate.scene,
		);
	}

	private _resolveLODMeshes(delegate: FrameCoordinatorDelegate): void {
		const cameraWorldPosition = delegate.camera.getWorldPosition(
			_tmpRendererCameraWorldPosition,
		);
		const meshInstances = delegate.scene.getMeshInstances();
		for (const meshInstance of meshInstances) {
			if (!(meshInstance instanceof LODMeshInstance)) continue;
			meshInstance.updateLODForCamera(cameraWorldPosition, {
				notifyScene: false,
			});
		}
	}

	private async _executePreparedSceneBuildStage(
		delegate: FrameCoordinatorDelegate,
		state: RenderSceneFrameState,
	): Promise<void> {
		const preparedResult = this._preparedSceneCache.build({
			source: {
				scene: delegate.scene,
				camera: delegate.camera,
				hasActiveAnimations: delegate.animationSystem.hasActiveActions(),
				deformationStates:
					state.transient.get(ANIMATION_DEFORMATION_STATES_KEY) ?? null,
			},
			viewportWidth: delegate.canvas.width,
			viewportHeight: delegate.canvas.height,
			features: state.resolved,
			incrementalOptions: delegate.incrementalOptions,
			occlusionVisibilityProvider: this._occlusionCullingController.getVisibilityProvider(
				state.resolved,
			),
			occlusionCullingOptions: state.resolved.occlusionCullingOptions,
			additionalDirtyRects: state.backendDirtyRects,
			forceFullFrame: state.backendInvalidationRequiresFullFrame,
		});
		state.frame = preparedResult.frame;
		state.incrementalFrameContext = this._buildIncrementalFrameContext(
			delegate, state, preparedResult,
		);
		state.incrementalStartStageIndex =
			state.incrementalFrameContext.enabled &&
			!state.incrementalFrameContext.forceFullFrame &&
			state.incrementalFrameContext.firstPass
				? (state.stageIndexById.get(state.incrementalFrameContext.firstPass) ?? -1)
				: -1;
		const context = this._createFrameContext(
			delegate,
			state.frame,
			state.resolved,
			state.resolvedPostProcess,
			state.transient,
			state.incrementalFrameContext,
		);
		const capabilities = this._backend.profile.capabilities;
		const frameRequirements = capabilities.postProcess
			? resolvePostProcessFrameRequirements(state.resolvedPostProcess, {
				backend: this._backend.profile.id,
				frameContext: context,
			})
			: {};
		const resetHistory = state.incrementalFrameContext.temporalHistoryReset;
		const baseIndex = resetHistory ? 0 : this._temporalJitterFrameIndex;
		const prevJitter: [number, number] = resetHistory
			? [0, 0]
			: this._temporalPreviousJitter;
		const prevViewProjection = resetHistory
			? null
			: this._temporalPreviousViewProjection;
		const jitterReq = frameRequirements.cameraJitter;
		const width = context.attachments.width;
		const height = context.attachments.height;
		const jitterEnabled =
			!!jitterReq &&
			state.frame.camera.type !== CameraType.Orthographic &&
			width > 0 &&
			height > 0;
		const currentJitter: [number, number] = jitterEnabled
			? computeHaltonJitterNDC(baseIndex, width, height, jitterReq.scale)
			: [0, 0];
		const temporalCamera: FrameTemporalCamera = {
			jitterCurrentPrev: jitterEnabled
				? [currentJitter[0], currentJitter[1], prevJitter[0], prevJitter[1]]
				: [0, 0, 0, 0],
			previousViewProjection: prevViewProjection,
		};
		state.pendingTemporalCamera = {
			frameIndex: jitterEnabled ? baseIndex + 1 : 0,
			jitter: currentJitter,
			viewProjection: state.frame.camera.viewProjectionMatrix.clone(),
		};
		const contextWithTemporal: FrameContext = {
			...context,
			scene: {
				...context.scene,
				temporalCamera,
			},
		};
		const requirements = resolveFramePassRequirements({
			frame: state.frame,
			features: state.resolved,
			support: {
				meshParticles: capabilities.meshParticles,
				postProcess: capabilities.postProcess,
			},
			hasPostProcessWork:
				capabilities.postProcess &&
				hasPostProcessExecutionPasses(state.resolvedPostProcess, {
					backend: this._backend.profile.id,
					frameContext: contextWithTemporal,
				}),
		});
		state.context = {
			...contextWithTemporal,
			framePlan: delegate.pipeline.createFramePlan({
				stageOrder: state.stageOrder,
				frame: state.frame,
				features: state.resolved,
				postProcess: state.resolvedPostProcess,
				transient: state.transient,
				requirements,
				backendType: this._backend.profile.id,
				backendCapabilities: this._backend.profile.capabilities,
				incremental: state.incrementalFrameContext,
				frameContext: contextWithTemporal,
				incrementalStartStageIndex: state.incrementalStartStageIndex,
			}),
		};
		state.frameStarted = true;
		await this._backend.beginFrame(state.context);
	}

	private async _executeProbeCaptureStage(
		delegate: FrameCoordinatorDelegate,
		state: RenderSceneFrameState,
	): Promise<void> {
		const cameraWorldPosition = delegate.camera.getWorldPosition(
			_tmpRendererCameraWorldPosition,
		);
		const captureRuntime = (delegate as any)._probeCaptureRuntime || this._probeCaptureRuntime;
		await captureRuntime.execute({
			scene: delegate.scene,
			frameDirtyReasonMask: state.frameDirtyReasonMask,
			frameContext: state.context,
			cameraWorldPosition,
			captureSource: this._createProbeRenderTargetSource(delegate),
			backend: this._backend,
		});
	}

	private _createProbeRenderTargetSource(
		delegate: FrameCoordinatorDelegate,
	): ProbeCaptureSource | null {
		const capabilities = this._backend.profile.capabilities;
		if (!capabilities.renderTargets) {
			return null;
		}
		return {
			deferred: true,
			captureProbeFace: (request) => this._enqueueProbeFace(delegate, request),
		};
	}

	private async _enqueueProbeFace(
		delegate: FrameCoordinatorDelegate,
		request: ProbeCaptureFaceRequest,
	): Promise<Float32Array | null> {
		const size = Math.max(1, Math.floor(request.faceSize));
		if (!this._probeRenderTarget || this._probeRenderTarget.size !== size) {
			this._probeRenderTarget?.handle.destroy();
			this._probeRenderTarget = {
				size,
				handle: delegate.renderTargets.createInternal({
					size: { mode: "fixed", width: size, height: size },
					color: [{ format: TextureFormat.RGBA16Float }],
					depth: { format: TextureFormat.Depth32Float },
					sampleCount: 1,
					label: "ProbeFaceRenderTarget",
				}, {
					frameReason: "probe-capture",
				}),
			};
		}
		const faceIndex = Number.isFinite(request.faceIndex)
			? Math.max(0, Math.min(5, Math.floor(request.faceIndex)))
			: 0;
		const position = request.captureWorldPosition;
		const direction = PROBE_FACE_DIRECTIONS[faceIndex];
		const camera = new Camera({
			position,
			fov: 90,
			aspectRatio: 1,
			near: 0.1,
			far: Math.max(1, request.captureFar),
		});
		camera.up.copy(PROBE_FACE_UP_VECTORS[faceIndex]);
		camera.viewMatrix = Matrix4.lookAt(position, {
			x: position.x + direction.x,
			y: position.y + direction.y,
			z: position.z + direction.z,
		}, camera.up);
		camera.viewProjectionMatrix = Matrix4.multiply(
			camera.projectionMatrix, camera.viewMatrix,
		);
		camera.frustum.setFromMatrix(camera.viewProjectionMatrix);
		const ticket = this._probeRenderTarget.handle.enqueueJob({
			kind: "scene-view",
			camera,
			allowDetachedCamera: true,
			content: {
				environment: request.includeEnvironment,
				opaque: request.includeMeshes,
				transparent: request.includeMeshes && request.includeTransparent,
				particles: request.includeParticles,
				shadows: request.includeShadows ? "reuse" : "disabled",
			},
			excludedLightId: request.targetId,
			readback: { attachmentIndex: 0, width: size, height: size },
		});
		const completion = await ticket.done;
		const pixels = completion.readback?.toRGBAFloat32() ?? null;
		return pixels ? flipProbeFaceRows(pixels, size) : null;
	}

	private async _executeFramePassStage(
		delegate: FrameCoordinatorDelegate,
		stageId: string,
		state: RenderSceneFrameState,
	): Promise<void> {
		if (!state.context || !state.frame) return;
		if (!delegate.pipeline.isFramePassStage(stageId as FramePassStage)) return;

		const pass =
			state.context.framePlan?.backendPasses.find(
				(candidate) => candidate.stage === stageId,
			) ?? delegate.pipeline.createFramePass(stageId as FramePassStage);
		if (!pass.enabled) {
			this._backend.skipPass?.(pass);
			return;
		}
		await this._backend.executePass(pass, state.context);
	}

	private _emitPostAnimation(
		delegate: FrameCoordinatorDelegate,
		state: RenderSceneFrameState,
		deltaTime: number,
	): void {
		delegate.emitPostAnimation(state.now, deltaTime, state.transient);
		state.emittedPostAnimation = true;
	}

	private _createIncrementalFrameStatus(
		incrementalFrameContext: IncrementalFrameContext,
	): IncrementalFrameStatus {
		const plan: IncrementalFrameStats = {
			enabled: incrementalFrameContext.enabled,
			reasonMask: incrementalFrameContext.reasonMask,
			forceFullFrame: incrementalFrameContext.forceFullFrame,
			temporalHistoryReset: incrementalFrameContext.temporalHistoryReset,
			firstPass: incrementalFrameContext.firstPass,
			dirtyRectCount: incrementalFrameContext.dirtyRects.length,
			dirtyTileCount: incrementalFrameContext.dirtyTiles.length,
			dirtyTileSize: incrementalFrameContext.dirtyTileSize,
			dirtyTileColumns: incrementalFrameContext.dirtyTileColumns,
			dirtyTileRows: incrementalFrameContext.dirtyTileRows,
			dirtyAreaRatio: incrementalFrameContext.dirtyAreaRatio,
			dirtyRects: incrementalFrameContext.dirtyRects.map((rect) => ({
				x: rect.x,
				y: rect.y,
				width: rect.width,
				height: rect.height,
			})),
			dirtyTiles: incrementalFrameContext.dirtyTiles.slice(),
		};
		const plannedCoverage = createIncrementalTileCoverage(
			incrementalFrameContext.dirtyTileSize,
			incrementalFrameContext.dirtyTileColumns,
			incrementalFrameContext.dirtyTileRows,
			incrementalFrameContext.dirtyTiles,
			incrementalFrameContext.forceFullFrame ||
			!incrementalFrameContext.enabled ||
			incrementalFrameContext.temporalHistoryReset ?
				"full"
			: incrementalFrameContext.dirtyTiles.length === 0 ?
				"unchanged"
			: "partial",
		);
		const finalOutputCoverage =
			this._backend.getCompletedFrameCoverage?.() === "dirty-tiles" &&
			plannedCoverage.mode === "partial" ?
				plannedCoverage
			: createIncrementalTileCoverage(
					incrementalFrameContext.dirtyTileSize,
					incrementalFrameContext.dirtyTileColumns,
					incrementalFrameContext.dirtyTileRows,
					[],
					plannedCoverage.mode === "unchanged" ? "unchanged" : "full",
				);
		return { plan, plannedCoverage, finalOutputCoverage };
	}

	private _createFullFrameCoverage(delegate: FrameCoordinatorDelegate): {
		fullFrameRect: ReturnType<typeof makeFullScreenRect>;
		fullFrameTiles: DirtyTileCoverage;
	} {
		const fullFrameRect = makeFullScreenRect(delegate.canvas.width, delegate.canvas.height);
		const fullFrameTiles = buildDirtyTileCoverage(
			[fullFrameRect],
			fullFrameRect.width,
			fullFrameRect.height,
			delegate.incrementalOptions.dirtyTileSize,
		);
		return {
			fullFrameRect,
			fullFrameTiles,
		};
	}

	private _createInitialIncrementalFrameContext(
		reasonMask: number,
		fullFrameRect: ReturnType<typeof makeFullScreenRect>,
		fullFrameTiles: DirtyTileCoverage,
	): IncrementalFrameContext {
		return {
			enabled: true,
			forceFullFrame: true,
			dirtyRects: [fullFrameRect],
			dirtyTileSize: fullFrameTiles.tileSize,
			dirtyTileColumns: fullFrameTiles.tileColumns,
			dirtyTileRows: fullFrameTiles.tileRows,
			dirtyTiles: fullFrameTiles.dirtyTiles.slice(),
			dirtyAreaRatio: 1,
			firstPass: null,
			reasonMask,
			temporalHistoryReset: true,
		};
	}

	public createWarmupContext(
		delegate: FrameCoordinatorDelegate,
		frame: RenderSceneFrame,
		resolved: RenderSceneFeatureState,
		postProcess: ResolvedPostProcessState,
		transient: TransientStore,
		incremental: IncrementalFrameContext,
	): FrameContext {
		return this._createFrameContext(
			delegate,
			frame,
			resolved,
			postProcess,
			transient,
			incremental,
		);
	}

	private _createFrameContext(
		delegate: FrameCoordinatorDelegate,
		frame: RenderSceneFrame,
		resolved: RenderSceneFeatureState,
		postProcess: ResolvedPostProcessState,
		transient: TransientStore,
		incremental: IncrementalFrameContext,
	): FrameContext {
		const shadowPlan = ShadowPlanner.plan({
			manager: delegate.scene.shadows,
			lights: frame.lights,
			backendKey: this._backend.profile.id,
			camera: delegate.camera,
			sceneBounds: frame.sceneBounds,
			casterIntent: {
				meshSubmissions: frame.shadowCasterSubmissions,
			},
			hasTransmissionCasters: frame.shadowTransmitterSubmissions.length > 0,
		}, this._shadowPlannerState);
		for (const diagnostic of shadowPlan.diagnostics) {
			if (diagnostic.severity !== "warning") continue;
			const key = `${this._backend.profile.id}-shadow-${diagnostic.code}-` +
				`${diagnostic.lightId}-${diagnostic.definitionId}`;
			Logger.warn(
				`[${key}] ${diagnostic.message}`,
				{ scope: "Renderer", onceKey: key },
			);
		}
		frame.shadowPlan = shadowPlan;
		this._validatePresentationMaterials(delegate.alphaMode, frame);

		const attachments = this._backend.getAttachments({
			width: delegate.canvas.width,
			height: delegate.canvas.height,
		});

		let shAmbientCoeffs: SHCoefficients;
		if (resolved.enableSH && delegate.scene.version !== 0) {
			shAmbientCoeffs = this.updateSH(delegate);
		} else {
			shAmbientCoeffs = SH.empty();
			delegate.setSHAmbientCoefficients(shAmbientCoeffs);
		}

		return {
			backendProfile: this._backend.profile,
			alphaMode: delegate.alphaMode,
			attachments,
			features: resolved,
			postProcess,
			renderTargets: delegate.renderTargets.createTargetSnapshot(),
			renderTargetJobs: delegate.renderTargets.createJobSnapshot((descriptor) => {
				if (!descriptor.allowDetachedCamera && !delegate.scene.contains(descriptor.camera)) {
					throw new Error(
						"Render-target scene-view camera must belong to the active renderer scene.",
					);
				}
				const rebuilt = PreparedSceneBuilder.buildView(frame, descriptor.camera, {
					visibilityScene: delegate.scene,
				});
				const layerMask = descriptor.layerMask ?? 0xffffffff;
				const accepts = (packet: (typeof rebuilt.opaquePackets)[number]): boolean =>
					(packet.submission.instance.renderLayers & layerMask) !== 0;
				const content = descriptor.content ?? {};
				return {
					...rebuilt,
					lights: descriptor.excludedLightId ?
						rebuilt.lights.filter((light) => light.id !== descriptor.excludedLightId)
					: rebuilt.lights,
					environment: {
						...rebuilt.environment,
						backgroundEnabled:
							content.environment !== false && rebuilt.environment.backgroundEnabled,
					},
					opaquePackets:
						content.opaque === false ? [] : rebuilt.opaquePackets.filter(accepts),
					transparentPackets:
						content.transparent === false ? [] :
							rebuilt.transparentPackets.filter(accepts),
					particleSystems:
						content.particles === false ? [] : rebuilt.particleSystems,
				};
			}),
			shadowPlan,
			scene: frame,
			shAmbientCoeffs,
			incremental,
			transient,
		};
	}

	private _validatePresentationMaterials(
		alphaMode: PresentationAlphaMode,
		frame: RenderSceneFrame,
	): void {
		if (alphaMode !== "premultiplied") return;
		const materials = new Set<ShaderMaterial>();
		for (const packets of [
			frame.opaquePackets,
			frame.transparentPackets,
			frame.reflectivePackets,
		]) {
			for (const packet of packets) {
				if (packet.submission.material.effective instanceof ShaderMaterial) {
					materials.add(packet.submission.material.effective);
				}
			}
		}
		for (const system of frame.particleSystems) {
			if (system.visible === false) continue;
			for (const template of system.templates) {
				if (template.shape.kind !== "mesh") continue;
				for (const primitive of template.shape.mesh.primitives) {
					if (
						primitive.visible !== false &&
						primitive.material instanceof ShaderMaterial
					) {
						materials.add(primitive.material);
					}
				}
			}
		}
		for (const material of materials) {
			if (material.transparentOutputCompatible) continue;
			throw new Error(
				`ShaderMaterial "${material.name}" is not compatible with transparent output; ` +
					"set transparentOutputCompatible: true after ensuring opaque/mask outputs " +
					"alpha 1 and blend outputs straight alpha.",
			);
		}
	}

	private _buildIncrementalFrameContext(
		delegate: FrameCoordinatorDelegate,
		state: RenderSceneFrameState,
		prepared: PreparedSceneCacheBuildResult,
	): IncrementalFrameContext {
		const enabled = delegate.incrementalOptions.enabled;
		const reasonMask = state.frameDirtyReasonMask >>> 0;
		const requiresSceneReplay = !enabled || prepared.forceFullFrame ||
			(reasonMask & ~LOCAL_DIRTY_REASONS) !== 0 ||
			delegate.scene.shadows.hasEnabledBinding(prepared.frame.lights) ||
			(state.resolved.enableReflection && prepared.frame.reflectivePackets.length > 0);
		// Enabled post-processing needs full scene input but can reuse valid history.
		const forceFullFrame = requiresSceneReplay || (
			this._backend.profile.capabilities.postProcess &&
			state.resolvedPostProcess.getEnabledPasses().length > 0
		);
		let firstPass: FramePassStage | null = null;
		if (!forceFullFrame && reasonMask !== 0) {
			firstPass = (reasonMask & RENDER_DIRTY_REASON_MASK.physics) !== 0
				? "particle-sim" : "main-opaque";
		}
		// An explicit reason without a bounded region covers the viewport from its start pass.
		const useFullCoverage = forceFullFrame ||
			(firstPass !== null && prepared.dirtyRects.length === 0);
		const fullTiles = state.initialFullFrameTiles;
		return {
			enabled,
			forceFullFrame,
			dirtyRects: useFullCoverage ? [state.initialFullFrameRect] : prepared.dirtyRects.slice(),
			dirtyTiles: (useFullCoverage ? fullTiles.dirtyTiles : prepared.dirtyTiles).slice(),
			dirtyTileSize: useFullCoverage ? fullTiles.tileSize : prepared.dirtyTileSize,
			dirtyTileColumns: useFullCoverage ? fullTiles.tileColumns : prepared.dirtyTileColumns,
			dirtyTileRows: useFullCoverage ? fullTiles.tileRows : prepared.dirtyTileRows,
			dirtyAreaRatio: useFullCoverage ? 1 : prepared.dirtyAreaRatio,
			firstPass,
			reasonMask,
			temporalHistoryReset: requiresSceneReplay ||
				(reasonMask & ~HISTORY_PRESERVING_DIRTY_REASONS) !== 0,
		};
	}

	/**
	 * Aggregates frame-global probe radiance without analytical lights.
	 * @internal Owned by frame preparation; applications author `LightProbe.sh`.
	 */
	public updateSH(delegate: FrameCoordinatorDelegate): SHCoefficients {
		const shAmbientCoeffs = SH.empty();
		for (const light of delegate.scene.getLights()) {
			if (light.type === LightType.LightProbe) {
				const probe = light as LightProbe;
				if (
					this._backend.profile.lighting.localizedProbeMode === "backend-local" &&
					isLocalizedLightProbe(probe)
				) {
					continue;
				}
				const probeSH = probe.sh;
				const coeffCount = Math.min(shAmbientCoeffs.length, probeSH.length);
				for (let i = 0; i < coeffCount; i++) {
					shAmbientCoeffs[i].r += probeSH[i].r;
					shAmbientCoeffs[i].g += probeSH[i].g;
					shAmbientCoeffs[i].b += probeSH[i].b;
				}
			}
		}

		delegate.setSHAmbientCoefficients(shAmbientCoeffs);
		return shAmbientCoeffs;
	}

	private _assertCameraInScene(
		scene: Scene,
		camera: Camera,
		caller: "setScene" | "setCamera" | "renderScene",
	): void {
		if (scene.contains(camera)) return;
		throw new Error(
			`Renderer.${caller} requires the active camera to belong to the active scene graph`,
		);
	}

	private async _abortFailedFrame(error: unknown, frameStarted: boolean): Promise<void> {
		if (!frameStarted) {
			return;
		}
		try {
			await this._backend.abortFrame(error);
		} catch (abortError) {
			Logger.warn(
				`[renderer-backend-abort-failed] Failed to abort backend frame state: ${String(abortError)}`,
				{ scope: "Renderer" },
			);
		}
	}
}
