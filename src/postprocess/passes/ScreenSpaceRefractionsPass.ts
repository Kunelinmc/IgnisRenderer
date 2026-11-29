import { materialUsesTransmission } from "../../materials/transparency";
import {
	BufferUsage,
	type IBindingGroup,
	type IComputePipeline,
	type IRenderBuffer,
	type IRenderTexture,
	type IShaderModule,
} from "../../backends/types";
import {
	WEBGPU_2D_COMPUTE_WORKGROUP_SIZE as WORKGROUP_SIZE,
} from "../../backends/webgpu/constants";
import type {
	WebGPUPostProcessFrameTargets,
	WebGPUPostProcessServices,
} from "../../backends/webgpu/WebGPUPostProcessContracts";
import type { ICommandEncoder } from "../../backends/ICommandEncoder";
import { ceilDiv, finiteOr } from "../../maths/Misc";
import { WebGPUDenoiser } from "../../backends/webgpu/WebGPUDenoiser";
import { ShaderSource } from "../../shaders/ShaderSource";
import {
	PostProcessPass,
	type PostProcessPassConfig,
	type PostProcessPassResolveRequest,
} from "../PostProcessPass";
import type { PostProcessScheduleEntry } from "../ordering";
import {
	POST_PROCESS_SHARED_RESOURCE_IDS,
	POST_PROCESS_SAMPLED_READ,
	POST_PROCESS_STORAGE_WRITE,
	WEBGPU_VERSIONED_EXECUTION,
} from "../executionDeclarations";
import type {
	PostProcessExecutionDeclaration,
	PostProcessPassImplementation,
	PostProcessPassRequest,
	PostProcessResourceAccessor,
	PostProcessPassResult,
	PostProcessTransientDescriptor,
} from "../types";

export const SCREEN_SPACE_REFRACTIONS_PASS_ID = "ssrefraction";
export const SCREEN_SPACE_REFRACTIONS_PASS_ORDER = {
	id: SCREEN_SPACE_REFRACTIONS_PASS_ID,
	placement: "temporal",
	order: 215,
} as const satisfies PostProcessScheduleEntry;
const WEBGPU_SSREFRACTION_RAW_TRANSIENT_ID = "ssrefraction:raw";
const WEBGPU_SSREFRACTION_DENOISE_SCRATCH_ID =
	"ssrefraction:denoise-scratch";
const WEBGPU_TRANSMISSION_SCENE_COLOR =
	POST_PROCESS_SHARED_RESOURCE_IDS.transmissionSceneColor;
const WEBGPU_TRANSMISSION_LIGHTING =
	POST_PROCESS_SHARED_RESOURCE_IDS.transmissionLighting;
const WEBGPU_TRANSMISSION_SURFACE_1 =
	POST_PROCESS_SHARED_RESOURCE_IDS.transmissionSurface1;
const WEBGPU_TRANSMISSION_SURFACE_2 =
	POST_PROCESS_SHARED_RESOURCE_IDS.transmissionSurface2;

export interface SSRefractionOptions {
	/** Maximum ray-march iterations per refraction ray. */
	maxSteps?: number;
	/** Maximum world/view-space ray distance for screen-space refractions. */
	maxDistance?: number;
	/** Depth tolerance used when matching refracted rays to opaque surfaces. */
	thickness?: number;
	/** Ray step stride. Higher values improve speed but can skip thin details. */
	stride?: number;
	/** Refraction contribution multiplier mixed into the scene color. */
	intensity?: number;
	/** Screen-edge fade distance that hides unreliable offscreen hits. */
	edgeFade?: number;
	/** Screen-space cone spread used for rough transmitted background sampling. */
	roughnessMipScale?: number;
	/** Internal trace buffer scale divisor. Higher values improve speed. */
	downsample?: number;
	/** Refinement iterations after a ray hit is found. */
	binarySearchSteps?: number;
	/** Tangent-plane refinement iterations after a Hi-Z ray hit is found. */
	planeRefinementSteps?: number;
	/** Allows backend-specific experimental refraction options. */
	[key: string]: unknown;
}

export const DEFAULT_SSREFRACTION_OPTIONS: Required<
	Pick<
		SSRefractionOptions,
		| "downsample"
		| "maxSteps"
		| "binarySearchSteps"
		| "planeRefinementSteps"
		| "maxDistance"
		| "thickness"
		| "stride"
		| "intensity"
		| "edgeFade"
		| "roughnessMipScale"
	>
> = {
	downsample: 1,
	maxSteps: 64,
	binarySearchSteps: 5,
	planeRefinementSteps: 3,
	maxDistance: 50,
	thickness: 0.2,
	stride: 1,
	intensity: 1,
	edgeFade: 0.1,
	roughnessMipScale: 4,
};

export type ResolvedSSRefractionOptions = Required<
	Pick<
		SSRefractionOptions,
		| "downsample"
		| "maxSteps"
		| "binarySearchSteps"
		| "planeRefinementSteps"
		| "maxDistance"
		| "thickness"
		| "stride"
		| "intensity"
		| "edgeFade"
		| "roughnessMipScale"
	>
>;

/** @internal WebGPU context supplied to the built-in screen-space refraction implementation. */
export interface WebGPUSSRefractionContext {
	readonly encoder?: ICommandEncoder;
	readonly targets?: WebGPUPostProcessFrameTargets;
	readonly shared: WebGPUPostProcessServices;
	readonly frameBinding?: IBindingGroup;
	readonly resources: PostProcessResourceAccessor<IRenderTexture>;
}

interface WebGPUSSRefractionResources {
	shared: WebGPUPostProcessServices;
	module: IShaderModule | null;
	tracePipeline: IComputePipeline | null;
	composePipeline: IComputePipeline | null;
	traceParams: IRenderBuffer | null;
	composeParams: IRenderBuffer | null;
	traceGroupLayout0: GPUBindGroupLayout | null;
	tracePipelineLayout: GPUPipelineLayout | null;
}

/**
 * Resolves SSRf options with backend-independent clamping.
 *
 * @param options User-provided screen-space refraction options.
 * @returns Fully resolved screen-space refraction options.
 * @sideEffects None.
 */
export function resolveSSRefractionOptions(
	options?: SSRefractionOptions | null
): ResolvedSSRefractionOptions {
	return {
		downsample: clampDownsample(
			options?.downsample,
			DEFAULT_SSREFRACTION_OPTIONS.downsample
		),
		maxSteps: clampInteger(
			options?.maxSteps,
			DEFAULT_SSREFRACTION_OPTIONS.maxSteps,
			1,
			256
		),
		binarySearchSteps: clampInteger(
			options?.binarySearchSteps,
			DEFAULT_SSREFRACTION_OPTIONS.binarySearchSteps,
			0,
			16
		),
		planeRefinementSteps: clampInteger(
			options?.planeRefinementSteps,
			DEFAULT_SSREFRACTION_OPTIONS.planeRefinementSteps,
			0,
			8
		),
		maxDistance: clampNumber(
			options?.maxDistance,
			DEFAULT_SSREFRACTION_OPTIONS.maxDistance,
			0.01,
			10_000
		),
		thickness: clampNumber(
			options?.thickness,
			DEFAULT_SSREFRACTION_OPTIONS.thickness,
			0.001,
			100
		),
		stride: clampNumber(
			options?.stride,
			DEFAULT_SSREFRACTION_OPTIONS.stride,
			0.01,
			100
		),
		intensity: clampNumber(
			options?.intensity,
			DEFAULT_SSREFRACTION_OPTIONS.intensity,
			0,
			1
		),
		edgeFade: clampNumber(
			options?.edgeFade,
			DEFAULT_SSREFRACTION_OPTIONS.edgeFade,
			0.001,
			0.5
		),
		roughnessMipScale: clampNumber(
			options?.roughnessMipScale,
			DEFAULT_SSREFRACTION_OPTIONS.roughnessMipScale,
			0,
			32
		),
	};
}

/**
 * Creates packed SSRf trace shader parameters.
 *
 * @param width Trace target width.
 * @param height Trace target height.
 * @param options Resolved options.
 * @param maxHiZMip Maximum available Hi-Z mip index.
 * @returns Twelve float parameters expected by the SSRf trace shader.
 * @sideEffects None.
 */
export function createSSRefractionTraceParams(
	width: number,
	height: number,
	options: ResolvedSSRefractionOptions,
	maxHiZMip: number
): Float32Array {
	return new Float32Array([
		1 / Math.max(width, 1),
		1 / Math.max(height, 1),
		options.maxDistance,
		options.thickness,
		options.stride,
		options.intensity,
		options.edgeFade,
		options.maxSteps,
		options.binarySearchSteps,
		maxHiZMip,
		options.roughnessMipScale,
		options.planeRefinementSteps,
	]);
}

/**
 * Resolves dynamic transient resources required by SSRf.
 *
 * @param request Transient resolution request for the current frame.
 * @returns Downsampled raw refraction target and shared full-chain Hi-Z target.
 * @sideEffects None.
 */
export function resolveSSRefractionTransientDescriptors(
	request: PostProcessPassResolveRequest<ResolvedSSRefractionOptions>
): readonly PostProcessTransientDescriptor[] {
	if (request.backend && request.backend !== "webgpu") {
		return [];
	}
	const options = resolveSSRefractionOptions(request.options);
	const scale = 1 / options.downsample;
	return [
		{
			id: WEBGPU_SSREFRACTION_RAW_TRANSIENT_ID,
			widthScale: scale,
			heightScale: scale,
			format: "rgba16float",
		},
		{
			id: WEBGPU_SSREFRACTION_DENOISE_SCRATCH_ID,
			widthScale: scale,
			heightScale: scale,
			format: "rgba16float",
		},
	];
}

/**
 * WebGPU implementation of the cross-backend screen-space refractions pass.
 */
/** @internal WebGPU implementation for the built-in screen-space refraction pass. */
export class WebGPUScreenSpaceRefractionsImplementation
	implements PostProcessPassImplementation<WebGPUSSRefractionContext>
{
	public readonly id = "ssrefraction:webgpu";
	public describeExecution(
		request: PostProcessPassResolveRequest<ResolvedSSRefractionOptions>
	) {
		return {
			...WEBGPU_VERSIONED_EXECUTION,
			gBuffer: (["depth", "motion", "normal", "transmission"] as const).map(
				(semantic) => ({ semantic, ...POST_PROCESS_SAMPLED_READ })
			),
			transients: resolveSSRefractionTransientDescriptors(request).map(
				(descriptor) => ({
					descriptor,
					uses: [
						POST_PROCESS_STORAGE_WRITE,
						POST_PROCESS_SAMPLED_READ,
					],
				})
			),
			shared: [{
				id: POST_PROCESS_SHARED_RESOURCE_IDS.frameHiZ,
				access: "read",
				usage: "sampled",
			}, ...[
				WEBGPU_TRANSMISSION_SCENE_COLOR,
				WEBGPU_TRANSMISSION_LIGHTING,
				WEBGPU_TRANSMISSION_SURFACE_1,
				WEBGPU_TRANSMISSION_SURFACE_2,
			].map((id) => ({ id, access: "read" as const, usage: "sampled" as const }))],
		} satisfies PostProcessExecutionDeclaration;
	}
	private _resources = new Map<
		WebGPUPostProcessServices,
		WebGPUSSRefractionResources
	>();

	public async warmup(
		context: WebGPUSSRefractionContext | undefined
	): Promise<void> {
		if (context) {
			await this._ensureResources(context.shared);
		}
	}

	public async execute(
		request: PostProcessPassRequest,
		context: WebGPUSSRefractionContext | undefined
	): Promise<PostProcessPassResult> {
		if (!context?.encoder || !context.targets || !context.frameBinding) {
			return { ran: false };
		}
		const ran = await this._runKernel(request, context);
		return ran ? { ran: true } : { ran: false };
	}

	public invalidate(): void {
		for (const resources of this._resources.values()) {
			resources.shared.invalidateBindingsByPrefix("ssrefraction-");
		}
	}

	public destroy(): void {
		for (const resources of this._resources.values()) {
			resources.shared.destroyManagedResource(
				resources.tracePipeline,
				"SSRf trace pipeline"
			);
			resources.shared.destroyManagedResource(
				resources.composePipeline,
				"SSRf compose pipeline"
			);
			resources.shared.destroyManagedResource(
				resources.module,
				"SSRf shader module"
			);
			resources.shared.destroyManagedResource(
				resources.traceParams,
				"SSRf trace params buffer"
			);
			resources.shared.destroyManagedResource(
				resources.composeParams,
				"SSRf compose params buffer"
			);
			resources.shared.invalidateBindingsByPrefix("ssrefraction-");
			resources.module = null;
			resources.tracePipeline = null;
			resources.composePipeline = null;
			resources.traceParams = null;
			resources.composeParams = null;
			resources.traceGroupLayout0 = null;
			resources.tracePipelineLayout = null;
		}
		this._resources.clear();
	}

	private async _runKernel(
		request: PostProcessPassRequest,
		context: WebGPUSSRefractionContext
	): Promise<boolean> {
		const targets = context.targets;
		if (targets.sampleCount > 1) {
			return false;
		}
		const resources = await this._ensureResources(context.shared);
		const raw = context.resources.getTransient(WEBGPU_SSREFRACTION_RAW_TRANSIENT_ID);
		const denoiseScratch = context.resources.getTransient(
			WEBGPU_SSREFRACTION_DENOISE_SCRATCH_ID
		);
		const hiZ = context.resources.getShared(
			POST_PROCESS_SHARED_RESOURCE_IDS.frameHiZ,
		);
		const depthTexture = context.resources.getGBuffer("depth");
		const normalTexture = context.resources.getGBuffer("normal");
		const transmissionSurface0 = context.resources.getGBuffer("transmission");
		const transmissionSceneColor = context.resources.getShared(WEBGPU_TRANSMISSION_SCENE_COLOR);
		const transmissionLighting = context.resources.getShared(WEBGPU_TRANSMISSION_LIGHTING);
		const transmissionSurface1 = context.resources.getShared(WEBGPU_TRANSMISSION_SURFACE_1);
		const transmissionSurface2 = context.resources.getShared(WEBGPU_TRANSMISSION_SURFACE_2);
		const input = context.resources.color.input;
		if (
			!context.encoder ||
			!context.frameBinding ||
			!raw ||
			!denoiseScratch ||
			!hiZ ||
			!context.shared.sampler ||
			!resources.tracePipeline ||
			!resources.composePipeline ||
			!resources.traceParams ||
			!resources.composeParams ||
			!targets ||
			!depthTexture ||
			!normalTexture ||
			!transmissionSceneColor ||
			!transmissionLighting ||
			!transmissionSurface0 ||
			!transmissionSurface1 ||
			!transmissionSurface2
			|| !input
		) {
			return false;
		}

		const hiZMips = context.shared.getHiZBuilder().getMipViews(hiZ);
		if (hiZMips.length === 0) {
			return false;
		}

		const options = resolveSSRefractionOptions(
			request.options as SSRefractionOptions
		);
		context.shared.compute.writeBuffer(
			resources.traceParams,
			createSSRefractionTraceParams(
				raw.width,
				raw.height,
				options,
				hiZMips.length - 1
			) as unknown as BufferSource
		);

		let binding = context.shared.getCachedBindGroup(
			"ssrefraction-trace",
			resources.tracePipeline,
			[
				{ binding: 0, resource: transmissionSceneColor },
				{ binding: 1, resource: transmissionSurface0 },
				{ binding: 2, resource: transmissionSurface1 },
				{ binding: 3, resource: transmissionSurface2 },
				{ binding: 4, resource: depthTexture },
				{ binding: 5, resource: hiZ },
				{ binding: 6, resource: context.shared.sampler },
				{ binding: 7, resource: resources.traceParams },
				{ binding: 8, resource: raw },
				{ binding: 9, resource: normalTexture },
			],
			"WebGPUSSRefraction_TraceBinding"
		);
		context.encoder.beginComputePass({ label: "WebGPUSSRefraction_Trace" });
		context.encoder.setComputePipeline(resources.tracePipeline);
		context.encoder.setBindingGroup(0, binding);
		context.encoder.setBindingGroup(1, context.frameBinding);
		context.encoder.dispatchWorkgroups(
			ceilDiv(raw.width, WORKGROUP_SIZE),
			ceilDiv(raw.height, WORKGROUP_SIZE),
			1
		);
		context.encoder.endComputePass();

		await context.shared.getDenoiser(WebGPUDenoiser).encode({
			scope: "ssrefraction",
			encoder: context.encoder,
			source: raw,
			scratch: denoiseScratch,
			output: raw,
			depth: transmissionSurface0,
			normal: transmissionSurface0,
			sampler: context.shared.sampler,
			options: {
				mode: "fast",
				signal: "radiance-confidence",
				radius: 2,
				depthPhi: 48,
				normalPhi: 24,
				valuePhi: 1.5,
				confidenceFloor: 0.05,
			},
		});

		const composeTarget = context.resources.color.output;
		if (!composeTarget) return false;
		context.shared.compute.writeBuffer(
			resources.composeParams,
			new Float32Array([
				1 / Math.max(composeTarget.width, 1),
				1 / Math.max(composeTarget.height, 1),
				options.intensity,
				0,
			]) as unknown as BufferSource
		);
		binding = context.shared.getCachedBindGroup(
			`ssrefraction-compose-${composeTarget === targets.postPing ? "ping" : "pong"}`,
			resources.composePipeline,
			[
				{ binding: 0, resource: input },
				{ binding: 1, resource: raw },
				{ binding: 2, resource: transmissionLighting },
				{ binding: 3, resource: context.shared.sampler },
				{ binding: 4, resource: resources.composeParams },
				{ binding: 5, resource: composeTarget },
			],
			"WebGPUSSRefraction_ComposeBinding"
		);
		context.encoder.beginComputePass({ label: "WebGPUSSRefraction_Compose" });
		context.encoder.setComputePipeline(resources.composePipeline);
		context.encoder.setBindingGroup(0, binding);
		context.encoder.dispatchWorkgroups(
			ceilDiv(composeTarget.width, WORKGROUP_SIZE),
			ceilDiv(composeTarget.height, WORKGROUP_SIZE),
			1
		);
		context.encoder.endComputePass();
		return true;
	}

	private async _ensureResources(
		shared: WebGPUPostProcessServices
	): Promise<WebGPUSSRefractionResources> {
		let resources = this._resources.get(shared);
		if (!resources) {
			resources = {
				shared,
				module: null,
				tracePipeline: null,
				composePipeline: null,
				traceParams: null,
				composeParams: null,
				traceGroupLayout0: null,
				tracePipelineLayout: null,
			};
			this._resources.set(shared, resources);
		}
		await shared.ensureCommonResources();
		await shared.getHiZBuilder().ensureResources();
		await shared.getDenoiser(WebGPUDenoiser).ensureResources();
		if (!resources.module) {
			const shader = await ShaderSource.loadFile(
				() => import("../../shaders/webgpu/postprocess/ssrf.wgsl?raw"),
				"webgpu.postprocess.screenSpaceRefractions",
				"./webgpu/postprocess/ssrf.wgsl",
				"postprocess",
			);
			resources.module = await shared.compute.createShaderModule({
				label: "WebGPUSSRefractionShader",
				code: shader.source.code,
				sourceMap: shader.source.sourceMap,
				language: "wgsl",
				stage: "compute",
				sourceKind: "postprocess",
			});
		}
		if (!resources.tracePipeline) {
			if (shared.frameBindGroupLayout) {
				resources.traceGroupLayout0 = shared.compute.createBindGroupLayout({
					label: "WebGPUSSRefractionTrace_GroupLayout0",
					entries: [
						{ binding: 0, visibility: GPUShaderStage.COMPUTE, texture: {} },
						{ binding: 1, visibility: GPUShaderStage.COMPUTE, texture: {} },
						{ binding: 2, visibility: GPUShaderStage.COMPUTE, texture: {} },
						{ binding: 3, visibility: GPUShaderStage.COMPUTE, texture: {} },
						{ binding: 4, visibility: GPUShaderStage.COMPUTE, texture: {} },
						{ binding: 5, visibility: GPUShaderStage.COMPUTE, texture: {} },
						{ binding: 6, visibility: GPUShaderStage.COMPUTE, sampler: {} },
						{
							binding: 7,
							visibility: GPUShaderStage.COMPUTE,
							buffer: { type: "uniform" },
						},
						{
							binding: 8,
							visibility: GPUShaderStage.COMPUTE,
							storageTexture: { format: "rgba16float", access: "write-only" },
						},
						{ binding: 9, visibility: GPUShaderStage.COMPUTE, texture: {} },
					],
				});
				resources.tracePipelineLayout = shared.compute.createPipelineLayout({
					label: "WebGPUSSRefractionTrace_PipelineLayout",
					bindGroupLayouts: [
						resources.traceGroupLayout0,
						shared.frameBindGroupLayout,
					],
				});
				resources.tracePipeline = await shared.compute.createComputePipeline({
					label: "WebGPUSSRefractionTracePipeline",
					layout: resources.tracePipelineLayout,
					compute: { module: resources.module, entryPoint: "csTrace" },
				});
			} else {
				resources.tracePipeline = await shared.compute.createComputePipeline({
					label: "WebGPUSSRefractionTracePipeline",
					compute: { module: resources.module, entryPoint: "csTrace" },
				});
			}
		}
		if (!resources.composePipeline) {
			resources.composePipeline = await shared.compute.createComputePipeline({
				label: "WebGPUSSRefractionComposePipeline",
				compute: { module: resources.module, entryPoint: "csCompose" },
			});
		}
		if (!resources.traceParams) {
			resources.traceParams = shared.compute.createBuffer({
				label: "WebGPUSSRefractionTraceParams",
				size: 12 * 4,
				usage: BufferUsage.Uniform | BufferUsage.CopyDst,
			});
		}
		if (!resources.composeParams) {
			resources.composeParams = shared.compute.createBuffer({
				label: "WebGPUSSRefractionComposeParams",
				size: 4 * 4,
				usage: BufferUsage.Uniform | BufferUsage.CopyDst,
			});
		}
		return resources;
	}
}

export interface ScreenSpaceRefractionsPassConfig
	extends Omit<
		PostProcessPassConfig<SSRefractionOptions>,
		| "id"
		| "builtIn"
		| "label"
		| "placement"
		| "order"
		| "implementations"
	> {}

/**
 * Stateful logical screen-space refractions pass.
 */
export class ScreenSpaceRefractionsPass extends PostProcessPass<
	SSRefractionOptions,
	ResolvedSSRefractionOptions
> {
	constructor(config: ScreenSpaceRefractionsPassConfig = {}) {
		super({
			...config,
			alphaContract: "premultiplied",
			id: SCREEN_SPACE_REFRACTIONS_PASS_ORDER.id,
			schedule: {
				placement:
					config.schedule?.placement ?? SCREEN_SPACE_REFRACTIONS_PASS_ORDER.placement,
				order: config.schedule?.order ?? SCREEN_SPACE_REFRACTIONS_PASS_ORDER.order,
			},
			label: "screen-space refractions",
			colorContract: config.colorContract ?? {
				input: "scene-linear-hdr",
				output: "scene-linear-hdr",
			},
			implementations: {
				webgpu: () => new WebGPUScreenSpaceRefractionsImplementation(),
			},
		});
	}

	public override normalizeOptions(): ResolvedSSRefractionOptions {
		return resolveSSRefractionOptions(this.getRawOptions());
	}

	public override shouldExecute(
		request: PostProcessPassResolveRequest<ResolvedSSRefractionOptions>,
	): boolean {
		return (
			request.frameContext?.scene.transparentPackets.some((packet) =>
				materialUsesTransmission(packet.submission.material.effective),
			) ?? false
		);
	}
}

function clampDownsample(value: unknown, fallback: number): number {
	if (typeof value !== "number" || !Number.isFinite(value)) {
		return fallback;
	}
	return Math.min(8, Math.max(1, Math.floor(value)));
}

function clampInteger(
	value: unknown,
	fallback: number,
	min: number,
	max: number
): number {
	if (typeof value !== "number" || !Number.isFinite(value)) {
		return fallback;
	}
	return Math.min(max, Math.max(min, Math.floor(value)));
}

function clampNumber(
	value: unknown,
	fallback: number,
	min: number,
	max: number
): number {
	const resolved = finiteOr(value as number | undefined, fallback);
	return Math.min(max, Math.max(min, resolved));
}
