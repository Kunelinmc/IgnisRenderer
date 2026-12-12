import { Logger } from "../../foundation/Logger";
import type { FramePreparationRequirements } from "../../pipeline/FrameRequirements";
import type { ICommandEncoder } from "../../backends/ICommandEncoder";
import {
	BufferUsage,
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
import type {
	WebGLProgramCompiler,
	WebGLFullscreenProgramSlot,
} from "../../backends/webgl/WebGLProgramCompiler";
import { ceilDiv } from "../../maths/Misc";
import { ShaderSource } from "../../shaders/ShaderSource";
import {
	PostProcessPass,
	type PostProcessPassConfig,
	type PostProcessPassResolveRequest,
} from "../PostProcessPass";
import type { PostProcessScheduleEntry } from "../ordering";
import {
	POST_PROCESS_COLOR_ATTACHMENT_WRITE,
	POST_PROCESS_SAMPLED_READ,
	POST_PROCESS_STORAGE_WRITE,
	WEBGL_VERSIONED_EXECUTION,
	WEBGPU_VERSIONED_EXECUTION,
} from "../executionDeclarations";
import type {
	PostProcessExecutionDeclaration,
	PostProcessHistoryDescriptor,
	PostProcessPassImplementation,
	PostProcessPassRequest,
	PostProcessPassResult,
	PostProcessHistorySlots,
	PostProcessResourceAccessor,
} from "../types";
import { webglPostProcessFragment } from "./ScreenPassShared";

const DEFAULT_HISTORY_USAGE = ["sampled", "storage", "render-target"] as const;
const TAA_HISTORY_DESCRIPTORS = [{
	id: "taa",
	usage: DEFAULT_HISTORY_USAGE,
}, {
	id: "motion",
	usage: ["sampled", "copy-dst", "render-target"],
}] as const satisfies readonly PostProcessHistoryDescriptor[];
export const TEMPORAL_ANTI_ALIASING_PASS_ID = "taa";
export const TEMPORAL_ANTI_ALIASING_PASS_ORDER = {
	id: TEMPORAL_ANTI_ALIASING_PASS_ID,
	placement: "temporal",
	order: 200,
} as const satisfies PostProcessScheduleEntry;

export const TAA_HISTORY_WEIGHT_RANGE: [number, number] = [0, 0.99];
export const TAA_DEPTH_THRESHOLD_RANGE: [number, number] = [1e-4, 1];
export const TAA_MOTION_FACTOR_RANGE: [number, number] = [0, 512];
export const TAA_VARIANCE_GAMMA_RANGE: [number, number] = [0, 8];
export const TAA_SHARPEN_RANGE: [number, number] = [0, 2];
export const TAA_JITTER_SCALE_RANGE: [number, number] = [0, 8];

export interface TAAOptions {
	/** Sub-pixel camera jitter amplitude. `0` disables temporal jitter. */
	jitterScale?: number;
	/** Temporal color history blend factor. Higher values stabilize but can ghost. */
	historyWeight?: number;
	/** Depth delta threshold that rejects history after disocclusion. */
	disocclusionDepthThreshold?: number;
	/** Motion-vector sensitivity that lowers history weight on fast movement. */
	motionFactor?: number;
	/** Neighborhood variance clamp width. Higher values preserve detail and noise. */
	varianceClampGamma?: number;
	/** Post-TAA sharpening strength used to restore softened edges. */
	sharpen?: number;
	/** Allows backend-specific experimental TAA options. */
	[key: string]: unknown;
}

export const DEFAULT_TAA_OPTIONS: Required<
	Pick<
		TAAOptions,
		| "jitterScale"
		| "historyWeight"
		| "disocclusionDepthThreshold"
		| "motionFactor"
		| "varianceClampGamma"
		| "sharpen"
	>
> = {
	jitterScale: 1,
	historyWeight: 0.9,
	disocclusionDepthThreshold: 0.02,
	motionFactor: 80,
	varianceClampGamma: 1,
	sharpen: 0.1,
};

export type ResolvedTAAOptions = Required<
	Pick<
		TAAOptions,
		| "jitterScale"
		| "historyWeight"
		| "disocclusionDepthThreshold"
		| "motionFactor"
		| "varianceClampGamma"
		| "sharpen"
	>
>;

/** @internal WebGPU context supplied to the built-in TAA implementation. */
export interface WebGPUTAAContext {
	readonly encoder: ICommandEncoder;
	readonly targets: WebGPUPostProcessFrameTargets;
	readonly shared: WebGPUPostProcessServices;
	readonly resources: PostProcessResourceAccessor<IRenderTexture>;
}

/** @internal WebGL context supplied to the built-in TAA implementation. */
export interface WebGLTAAContext {
	readonly gl: WebGL2RenderingContext;
	readonly programCompiler: WebGLProgramCompiler;
	readonly fullscreenVao: WebGLVertexArrayObject | null;
	readonly postFramebuffer: WebGLFramebuffer | null;
	readonly sceneColorTexture: WebGLTexture | null;
	readonly width: number;
	readonly height: number;
	readonly resources: PostProcessResourceAccessor<WebGLTexture>;
	getSourceTexture(): WebGLTexture | null;
}

interface WebGLTAAProgram {
	readonly program: WebGLProgram;
	readonly uniforms: {
		readonly sceneColor: WebGLUniformLocation | null;
		readonly historyMap: WebGLUniformLocation | null;
		readonly motionMap: WebGLUniformLocation | null;
		readonly motionHistory: WebGLUniformLocation | null;
		readonly texelSize: WebGLUniformLocation | null;
		readonly historyWeight: WebGLUniformLocation | null;
		readonly depthThreshold: WebGLUniformLocation | null;
		readonly motionFactor: WebGLUniformLocation | null;
		readonly varianceClampGamma: WebGLUniformLocation | null;
		readonly sharpen: WebGLUniformLocation | null;
		readonly historyValid: WebGLUniformLocation | null;
	};
}

interface WebGPUTAAResources {
	shared: WebGPUPostProcessServices;
	module: IShaderModule | null;
	pipeline: IComputePipeline | null;
	params: IRenderBuffer | null;
}

function finiteClamped(
	value: unknown,
	fallback: number,
	min: number,
	max: number
): number {
	const resolved =
		typeof value === "number" && Number.isFinite(value) ? value : fallback;
	return Math.min(max, Math.max(min, resolved));
}

/**
 * Resolves TAA options with the same numeric ranges for every backend.
 *
 * @param options User-provided TAA options.
 * @returns Fully resolved option values.
 * @sideEffects None.
 */
export function resolveTAAOptions(options?: TAAOptions | null): ResolvedTAAOptions {
	return {
		jitterScale: finiteClamped(
			options?.jitterScale,
			DEFAULT_TAA_OPTIONS.jitterScale,
			TAA_JITTER_SCALE_RANGE[0],
			TAA_JITTER_SCALE_RANGE[1]
		),
		historyWeight: finiteClamped(
			options?.historyWeight,
			DEFAULT_TAA_OPTIONS.historyWeight,
			TAA_HISTORY_WEIGHT_RANGE[0],
			TAA_HISTORY_WEIGHT_RANGE[1]
		),
		disocclusionDepthThreshold: finiteClamped(
			options?.disocclusionDepthThreshold,
			DEFAULT_TAA_OPTIONS.disocclusionDepthThreshold,
			TAA_DEPTH_THRESHOLD_RANGE[0],
			TAA_DEPTH_THRESHOLD_RANGE[1]
		),
		motionFactor: finiteClamped(
			options?.motionFactor,
			DEFAULT_TAA_OPTIONS.motionFactor,
			TAA_MOTION_FACTOR_RANGE[0],
			TAA_MOTION_FACTOR_RANGE[1]
		),
		varianceClampGamma: finiteClamped(
			options?.varianceClampGamma,
			DEFAULT_TAA_OPTIONS.varianceClampGamma,
			TAA_VARIANCE_GAMMA_RANGE[0],
			TAA_VARIANCE_GAMMA_RANGE[1]
		),
		sharpen: finiteClamped(
			options?.sharpen,
			DEFAULT_TAA_OPTIONS.sharpen,
			TAA_SHARPEN_RANGE[0],
			TAA_SHARPEN_RANGE[1]
		),
	};
}

/**
 * Resolves whether TAA may sample temporal history this frame.
 *
 * @param histories Current frame history slots.
 * @returns `true` when both TAA color and motion histories are valid.
 * @sideEffects None.
 */
export function resolveTAAHistoryValid(
	histories: PostProcessHistorySlots
): boolean {
	return (histories.taa?.valid ?? false) && (histories.motion?.valid ?? false);
}

function createTAAFrameRequirements(
	options: TAAOptions | ResolvedTAAOptions | undefined,
): FramePreparationRequirements {
	return {
		cameraJitter: {
			sequence: "halton-2-3",
			scale: resolveTAAOptions(options).jitterScale,
		},
	};
}

/**
 * Creates the packed GPU parameter buffer shared by WebGPU and WebGL TAA.
 *
 * @param width Target width.
 * @param height Target height.
 * @param options User-provided TAA options.
 * @param historyValid Whether temporal history can be sampled.
 * @returns Eight float parameters expected by the TAA kernels.
 * @sideEffects None.
 */
export function createTAAKernelParams(
	width: number,
	height: number,
	options: TAAOptions | ResolvedTAAOptions | undefined,
	historyValid: boolean
): Float32Array {
	const resolved = resolveTAAOptions(options);
	return new Float32Array([
		1 / Math.max(1, width),
		1 / Math.max(1, height),
		resolved.historyWeight,
		resolved.disocclusionDepthThreshold,
		resolved.motionFactor,
		resolved.varianceClampGamma,
		resolved.sharpen,
		historyValid ? 1 : 0,
	]);
}

/**
 * WebGPU implementation of the cross-backend temporal anti-aliasing pass.
 */
/** @internal WebGPU implementation for the built-in TAA pass. */
export class WebGPUTemporalAntiAliasingImplementation
	implements PostProcessPassImplementation<WebGPUTAAContext>
{
	public readonly id = "taa:webgpu";
	public describeExecution(request: PostProcessPassResolveRequest<ResolvedTAAOptions>) {
		return {
			...WEBGPU_VERSIONED_EXECUTION,
			gBuffer: [{ semantic: "motion", ...POST_PROCESS_SAMPLED_READ }],
			histories: TAA_HISTORY_DESCRIPTORS.map((descriptor) => ({
				descriptor,
				read: [POST_PROCESS_SAMPLED_READ],
				write: [POST_PROCESS_STORAGE_WRITE],
			})),
		} satisfies PostProcessExecutionDeclaration;
	}
	public readonly warmupHints = ["postprocess:taa"] as const;
	private _resources = new Map<WebGPUPostProcessServices, WebGPUTAAResources>();

	public async warmup?(
		context: WebGPUTAAContext | undefined
	): Promise<void> {
		if (context) {
			await this._ensureResources(context.shared);
		}
	}

	public async execute(
		request: PostProcessPassRequest,
		context: WebGPUTAAContext | undefined
	): Promise<PostProcessPassResult> {
		if (!context) {
			return { ran: false };
		}
		const ran = await this._runTAAKernel(request, context);
		if (!ran) {
			return { ran: false };
		}
		await context.resources.copyGBufferToHistory("motion", "motion");
		return { ran: true, updatedHistoryIds: ["taa", "motion"] };
	}

	public invalidate(): void {
		for (const resources of this._resources.values()) {
			resources.shared.invalidateBindingsByPrefix("taa-");
		}
	}

	public destroy(): void {
		for (const resources of this._resources.values()) {
			resources.shared.destroyManagedResource(
				resources.pipeline,
				"TAA pipeline"
			);
			resources.shared.destroyManagedResource(
				resources.module,
				"TAA shader module"
			);
			resources.shared.destroyManagedResource(
				resources.params,
				"TAA params buffer"
			);
			resources.shared.invalidateBindingsByPrefix("taa-");
			resources.module = null;
			resources.pipeline = null;
			resources.params = null;
		}
		this._resources.clear();
	}

	private async _runTAAKernel(
		request: PostProcessPassRequest,
		context: WebGPUTAAContext
	): Promise<boolean> {
		const resources = await this._ensureResources(context.shared);
		const history = context.resources.getHistory("taa");
		const motionHistory = context.resources.getHistory("motion");
		const motionTexture = context.resources.getGBuffer("motion");
		const input = context.resources.color.input;
		if (
			!context.shared.sampler ||
			!resources.pipeline ||
			!resources.params ||
			!history.read ||
			!history.write ||
			!motionHistory.read ||
			!motionHistory.write ||
			!motionTexture ||
			!input
		) {
			return false;
		}

		const targets = context.targets;
		const target = context.resources.color.output;
		if (!target) return false;
		const params = createTAAKernelParams(
			target.width,
			target.height,
			request.options as TAAOptions,
			resolveTAAHistoryValid(request.histories)
		);
		context.shared.compute.writeBuffer(
			resources.params,
			params as unknown as BufferSource
		);

		const binding = context.shared.getCachedBindGroup(
			`taa-${target === targets.postPing ? "ping" : "pong"}`,
			resources.pipeline,
			[
				{ binding: 0, resource: input },
				{ binding: 1, resource: history.read },
				{ binding: 2, resource: motionTexture },
				{ binding: 3, resource: motionHistory.read },
				{ binding: 4, resource: context.shared.sampler },
				{ binding: 5, resource: resources.params },
				{ binding: 6, resource: target },
				{ binding: 7, resource: history.write },
			],
			"WebGPUTAA_Binding"
		);

		context.encoder.beginComputePass({ label: "WebGPUTAA" });
		context.encoder.setComputePipeline(resources.pipeline);
		context.encoder.setBindingGroup(0, binding);
		context.encoder.dispatchWorkgroups(
			ceilDiv(target.width, WORKGROUP_SIZE),
			ceilDiv(target.height, WORKGROUP_SIZE),
			1
		);
		context.encoder.endComputePass();
		return true;
	}

	private async _ensureResources(
		shared: WebGPUPostProcessServices
	): Promise<WebGPUTAAResources> {
		let resources = this._resources.get(shared);
		if (!resources) {
			resources = { shared, module: null, pipeline: null, params: null };
			this._resources.set(shared, resources);
		}
		await shared.ensureCommonResources();
		if (!resources.module) {
			const shader = await ShaderSource.loadFile("./webgpu/postprocess/taa.wgsl");
			resources.module = await shared.compute.createShaderModule({
				label: "WebGPUTAAShader",
				code: shader.source.code,
				sourceMap: shader.source.sourceMap,
				language: "wgsl",
				stage: "compute",
				sourceKind: "postprocess",
			});
		}
		if (!resources.pipeline) {
			resources.pipeline = await shared.compute.createComputePipeline({
				label: "WebGPUTAAPipeline",
				compute: { module: resources.module, entryPoint: "csMain" },
			});
		}
		if (!resources.params) {
			resources.params = shared.compute.createBuffer({
				label: "WebGPUTAAParams",
				size: 8 * 4,
				usage: BufferUsage.Uniform | BufferUsage.CopyDst,
			});
		}
		return resources;
	}
}

/**
 * WebGL implementation of the cross-backend temporal anti-aliasing pass.
 */
/** @internal WebGL implementation for the built-in TAA pass. */
export class WebGLTemporalAntiAliasingImplementation
	implements PostProcessPassImplementation<WebGLTAAContext>
{
	public readonly id = "taa:webgl";
	public describeExecution(request: PostProcessPassResolveRequest<ResolvedTAAOptions>) {
		return {
			...WEBGL_VERSIONED_EXECUTION,
			gBuffer: [{ semantic: "motion", ...POST_PROCESS_SAMPLED_READ }],
			histories: TAA_HISTORY_DESCRIPTORS.map((descriptor) => ({
				descriptor,
				read: [POST_PROCESS_SAMPLED_READ],
				write: [POST_PROCESS_COLOR_ATTACHMENT_WRITE],
			})),
		} satisfies PostProcessExecutionDeclaration;
	}
	private _programCompiler: WebGLProgramCompiler | null = null;
	private _programSlot: WebGLFullscreenProgramSlot<WebGLTAAProgram> | null = null;

	public async warmup(context: WebGLTAAContext | undefined): Promise<void> {
		if (context) {
			await this._getProgramSlot(context.programCompiler).warmupAsync();
		}
	}

	public async execute(
		request: PostProcessPassRequest,
		context: WebGLTAAContext | undefined
	): Promise<PostProcessPassResult> {
		if (!context) {
			return { ran: false };
		}
		return this._runTAAKernel(request, context);
	}

	private async _runTAAKernel(
		request: PostProcessPassRequest,
		context: WebGLTAAContext
	): Promise<PostProcessPassResult> {
		const gl = context.gl;
		const motionTexture = context.resources.getGBuffer("motion");
		const history = context.resources.getHistory("taa");
		const motionHistory = context.resources.getHistory("motion");
		const sourceTexture = context.resources.color.input;
		const targetTexture = context.resources.color.output;
		const maxDrawBuffers = Number(gl.getParameter(gl.MAX_DRAW_BUFFERS) ?? 4);
		if (maxDrawBuffers < 3) {
			Logger.warn(
				"[webgl-taa-mrt-unsupported] WebGL TAA requires at least three draw buffers.",
				{ scope: "WebGLPostProcessServices", onceKey: "webgl-taa-mrt-unsupported" },
			);
			return { ran: false };
		}
		if (
			!motionTexture ||
			!context.postFramebuffer ||
			!context.fullscreenVao ||
			!history.read ||
			!history.write ||
			!motionHistory.read ||
			!motionHistory.write ||
			!sourceTexture ||
			!targetTexture
		) {
			return { ran: false };
		}

		const options = resolveTAAOptions(request.options as TAAOptions);
		const program = await this._getProgramSlot(context.programCompiler).tryGetAsync();
		if (!program) {
			return { ran: false };
		}
		gl.bindFramebuffer(gl.FRAMEBUFFER, context.postFramebuffer);
		gl.framebufferTexture2D(
			gl.FRAMEBUFFER,
			gl.COLOR_ATTACHMENT0,
			gl.TEXTURE_2D,
			targetTexture,
			0
		);
		gl.framebufferTexture2D(
			gl.FRAMEBUFFER,
			gl.COLOR_ATTACHMENT1,
			gl.TEXTURE_2D,
			history.write,
			0
		);
		gl.framebufferTexture2D(
			gl.FRAMEBUFFER,
			gl.COLOR_ATTACHMENT2,
			gl.TEXTURE_2D,
			motionHistory.write,
			0
		);
		gl.drawBuffers([
			gl.COLOR_ATTACHMENT0,
			gl.COLOR_ATTACHMENT1,
			gl.COLOR_ATTACHMENT2,
		]);

		gl.viewport(0, 0, context.width, context.height);
		gl.useProgram(program.program);
		gl.bindVertexArray(context.fullscreenVao);
		gl.disable(gl.CULL_FACE);
		gl.disable(gl.DEPTH_TEST);
		gl.disable(gl.BLEND);

		gl.activeTexture(gl.TEXTURE0);
		gl.bindTexture(gl.TEXTURE_2D, sourceTexture);
		gl.activeTexture(gl.TEXTURE1);
		gl.bindTexture(gl.TEXTURE_2D, history.read);
		gl.activeTexture(gl.TEXTURE2);
		gl.bindTexture(gl.TEXTURE_2D, motionTexture);
		gl.activeTexture(gl.TEXTURE3);
		gl.bindTexture(gl.TEXTURE_2D, motionHistory.read);

		const uniforms = program.uniforms;
		if (uniforms.sceneColor) gl.uniform1i(uniforms.sceneColor, 0);
		if (uniforms.historyMap) gl.uniform1i(uniforms.historyMap, 1);
		if (uniforms.motionMap) gl.uniform1i(uniforms.motionMap, 2);
		if (uniforms.motionHistory) gl.uniform1i(uniforms.motionHistory, 3);
		if (uniforms.texelSize) {
			gl.uniform2f(
				uniforms.texelSize,
				1 / Math.max(1, context.width),
				1 / Math.max(1, context.height)
			);
		}
		if (uniforms.historyWeight) {
			gl.uniform1f(uniforms.historyWeight, options.historyWeight);
		}
		if (uniforms.depthThreshold) {
			gl.uniform1f(
				uniforms.depthThreshold,
				options.disocclusionDepthThreshold
			);
		}
		if (uniforms.motionFactor) {
			gl.uniform1f(uniforms.motionFactor, options.motionFactor);
		}
		if (uniforms.varianceClampGamma) {
			gl.uniform1f(
				uniforms.varianceClampGamma,
				options.varianceClampGamma
			);
		}
		if (uniforms.sharpen) {
			gl.uniform1f(uniforms.sharpen, options.sharpen);
		}
		if (uniforms.historyValid) {
			gl.uniform1f(
				uniforms.historyValid,
				resolveTAAHistoryValid(request.histories) ? 1 : 0
			);
		}

		gl.drawArrays(gl.TRIANGLES, 0, 3);
		gl.framebufferTexture2D(
			gl.FRAMEBUFFER,
			gl.COLOR_ATTACHMENT1,
			gl.TEXTURE_2D,
			null,
			0
		);
		gl.framebufferTexture2D(
			gl.FRAMEBUFFER,
			gl.COLOR_ATTACHMENT2,
			gl.TEXTURE_2D,
			null,
			0
		);
		gl.drawBuffers([gl.COLOR_ATTACHMENT0]);
		gl.bindVertexArray(null);
		return { ran: true, updatedHistoryIds: ["taa", "motion"] };
	}

	public destroy(): void {
		this._programSlot?.destroy();
		this._programSlot = null;
		this._programCompiler = null;
	}

	private _getProgramSlot(
		compiler: WebGLProgramCompiler
	): WebGLFullscreenProgramSlot<WebGLTAAProgram> {
		if (this._programCompiler !== compiler) {
			this._programSlot?.destroy();
			this._programCompiler = compiler;
			this._programSlot = compiler.createFullscreenSlot({
				label: "WebGLTAAProgram",
				fragment: webglPostProcessFragment(
					"taaFragment", () => import("../../shaders/webgl/postprocess/taaFragment.glsl?raw"),
				),
				reflect: (gl, program) => ({
					program,
					uniforms: {
						sceneColor: gl.getUniformLocation(program, "uSceneColor"),
						historyMap: gl.getUniformLocation(program, "uHistoryMap"),
						motionMap: gl.getUniformLocation(program, "uMotionMap"),
						motionHistory: gl.getUniformLocation(program, "uMotionHistory"),
						texelSize: gl.getUniformLocation(program, "uTexelSize"),
						historyWeight: gl.getUniformLocation(program, "uHistoryWeight"),
						depthThreshold: gl.getUniformLocation(program, "uDepthThreshold"),
						motionFactor: gl.getUniformLocation(program, "uMotionFactor"),
						varianceClampGamma: gl.getUniformLocation(
							program,
							"uVarianceClampGamma"
						),
						sharpen: gl.getUniformLocation(program, "uSharpen"),
						historyValid: gl.getUniformLocation(program, "uHistoryValid"),
					},
				}),
			});
		}
		return this._programSlot!;
	}
}

export interface TemporalAntiAliasingPassConfig
	extends Omit<
		PostProcessPassConfig<TAAOptions>,
		| "id"
		| "builtIn"
		| "label"
		| "placement"
		| "order"
		| "implementations"
	> {}

/**
 * Stateful logical temporal anti-aliasing pass shared by all rendering backends.
 */
export class TemporalAntiAliasingPass extends PostProcessPass<
	TAAOptions,
	ResolvedTAAOptions
> {
	public constructor(config: TemporalAntiAliasingPassConfig = {}) {
		super({
			...config,
			alphaContract: "premultiplied",
			id: TEMPORAL_ANTI_ALIASING_PASS_ORDER.id,
			schedule: {
				placement: config.schedule?.placement ?? TEMPORAL_ANTI_ALIASING_PASS_ORDER.placement,
				order: config.schedule?.order ?? TEMPORAL_ANTI_ALIASING_PASS_ORDER.order,
			},
			label: "TAA",
			colorContract: config.colorContract ?? {
				input: "scene-linear-hdr",
				output: "scene-linear-hdr",
			},
			implementations: {
				webgpu: () => new WebGPUTemporalAntiAliasingImplementation(),
				webgl: () => new WebGLTemporalAntiAliasingImplementation(),
			},
		});
	}

	public override normalizeOptions(): ResolvedTAAOptions {
		return resolveTAAOptions(this.getRawOptions());
	}

	public override resolveFrameRequirements(
		request: PostProcessPassResolveRequest<ResolvedTAAOptions>
	): FramePreparationRequirements {
		return createTAAFrameRequirements(request.options);
	}
}
