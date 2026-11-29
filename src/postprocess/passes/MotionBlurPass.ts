import { clamp } from "../../maths/Common";
import {
	ceilDiv,
	finiteOr,
	sanitizeFiniteClamped,
} from "../../maths/Misc";
import {
	BufferUsage,
	type IComputePipeline,
	type IRenderBuffer,
	type IShaderModule,
} from "../../backends/types";
import {
	WEBGPU_2D_COMPUTE_WORKGROUP_SIZE as WEBGPU_WORKGROUP_SIZE,
} from "../../backends/webgpu/constants";
import type { WebGPUPostProcessServices } from "../../backends/webgpu/WebGPUPostProcessContracts";
import {
	MOTION_BLUR_CENTER_WEIGHT_RANGE,
	MOTION_BLUR_DEPTH_REJECT_RANGE,
	MOTION_BLUR_MAX_SAMPLES_RANGE,
	MOTION_BLUR_SHUTTER_SCALE_RANGE,
	MOTION_BLUR_VELOCITY_CLAMP_RANGE,
} from "../../backends/webgl/constants";
import type {
	WebGLProgramCompiler,
	WebGLFullscreenProgramSlot,
} from "../../backends/webgl/WebGLProgramCompiler";
import { ShaderSource } from "../../shaders/ShaderSource";
import { PostProcessPass, type PostProcessPassConfig } from "../PostProcessPass";
import type { PostProcessScheduleEntry } from "../ordering";
import {
	POST_PROCESS_SAMPLED_READ,
	WEBGL_VERSIONED_EXECUTION,
	WEBGPU_VERSIONED_EXECUTION,
} from "../executionDeclarations";
import type {
	PostProcessExecutionDeclaration,
	PostProcessPassImplementation,
	PostProcessPassRequest,
	PostProcessPassResult,
} from "../types";
import {
	bindWebGLPostTarget,
	webglPostProcessFragment,
	resolveWebGLTarget,
	resolveWebGPUTarget,
	type WebGLScreenPostProcessContext,
	type WebGPURuntimePostProcessContext,
} from "./ScreenPassShared";

export const MOTION_BLUR_PASS_ID = "motion-blur";

interface WebGLMotionBlurProgram {
	readonly program: WebGLProgram;
	readonly uniforms: {
		readonly sourceMap: WebGLUniformLocation | null;
		readonly motionDepthMap: WebGLUniformLocation | null;
		readonly texelSize: WebGLUniformLocation | null;
		readonly motionParams: WebGLUniformLocation | null;
		readonly centerWeight: WebGLUniformLocation | null;
	};
}
export const MOTION_BLUR_PASS_ORDER = {
	id: MOTION_BLUR_PASS_ID,
	placement: "camera",
	order: 400,
} as const satisfies PostProcessScheduleEntry;
export interface MotionBlurOptions {
	/** Virtual shutter duration multiplier. Higher values lengthen blur trails. */
	shutterScale?: number;
	/** Maximum samples per pixel along the motion vector. */
	maxSamples?: number;
	/** Maximum normalized screen velocity used for blur length. */
	velocityClamp?: number;
	/** Depth-difference threshold for rejecting samples across silhouettes. */
	depthReject?: number;
	/** Weight of the current pixel in the blur accumulation. */
	centerWeight?: number;
	/** Allows backend-specific experimental motion blur options. */
	[key: string]: unknown;
}
export const DEFAULT_MOTION_BLUR_OPTIONS: Required<
	Pick<
		MotionBlurOptions,
		| "shutterScale"
		| "maxSamples"
		| "velocityClamp"
		| "depthReject"
		| "centerWeight"
	>
> = {
	shutterScale: 1,
	maxSamples: 16,
	velocityClamp: 0.06,
	depthReject: 0.025,
	centerWeight: 1,
};
export type WebGPUMotionBlurContext = WebGPURuntimePostProcessContext;
export type WebGLMotionBlurContext = WebGLScreenPostProcessContext;

interface WebGPUMotionBlurResources {
	shared: WebGPUPostProcessServices;
	module: IShaderModule | null;
	pipeline: IComputePipeline | null;
	params: IRenderBuffer | null;
	paramData: Float32Array<ArrayBuffer>;
	paramUploaded: boolean;
}
/** @internal WebGPU implementation for the built-in motion blur pass. */
export class WebGPUMotionBlurImplementation
	implements PostProcessPassImplementation<WebGPUMotionBlurContext, MotionBlurOptions>
{
	public readonly id = "motion-blur:webgpu";
	public describeExecution() {
		return {
			...WEBGPU_VERSIONED_EXECUTION,
			gBuffer: (["depth", "motion"] as const).map((semantic) => ({
				semantic,
				...POST_PROCESS_SAMPLED_READ,
			})),
		} satisfies PostProcessExecutionDeclaration;
	}
	private _resources =
		new Map<WebGPUPostProcessServices, WebGPUMotionBlurResources>();

	public async warmup(
		context: WebGPUMotionBlurContext | undefined
	): Promise<void> {
		if (context) {
			await this._ensureResources(context.shared);
		}
	}

	public async execute(
		request: PostProcessPassRequest<MotionBlurOptions>,
		context: WebGPUMotionBlurContext | undefined
	): Promise<PostProcessPassResult> {
		if (!context?.encoder || !context.targets) {
			return { ran: false };
		}
		const ran = await this._runMotionBlurKernel(request, context);
		return ran ? { ran: true } : { ran: false };
	}

	public invalidate(): void {
		for (const resources of this._resources.values()) {
			resources.shared.invalidateBindingsByPrefix("motion-blur-");
		}
	}

	public destroy(): void {
		for (const resources of this._resources.values()) {
			resources.shared.destroyManagedResource(
				resources.pipeline,
				"motion blur pipeline"
			);
			resources.shared.destroyManagedResource(
				resources.module,
				"motion blur shader module"
			);
			resources.shared.destroyManagedResource(
				resources.params,
				"motion blur params buffer"
			);
			resources.shared.invalidateBindingsByPrefix("motion-blur-");
			resources.module = null;
			resources.pipeline = null;
			resources.params = null;
			resources.paramUploaded = false;
		}
		this._resources.clear();
	}

	private async _runMotionBlurKernel(
		request: PostProcessPassRequest<MotionBlurOptions>,
		context: WebGPUMotionBlurContext
	): Promise<boolean> {
		const resources = await this._ensureResources(context.shared);
		if (
			!context.encoder ||
			!context.targets ||
			!context.shared.sampler ||
			!resources.pipeline ||
			!resources.params
		) {
			return false;
		}
		const targets = context.targets;
		const target = resolveWebGPUTarget(context);
		const input = context.resources.color.input;
		const motionTexture = context.resources.getGBuffer("motion");
		if (!input || !motionTexture) return false;
		const options = request.options ?? DEFAULT_MOTION_BLUR_OPTIONS;
		const shutterScale = clamp(
			finiteOr(options.shutterScale, DEFAULT_MOTION_BLUR_OPTIONS.shutterScale),
			0,
			2
		);
		const maxSamples = clamp(
			Math.round(
				finiteOr(options.maxSamples, DEFAULT_MOTION_BLUR_OPTIONS.maxSamples)
			),
			4,
			64
		);
		const velocityClamp = clamp(
			finiteOr(
				options.velocityClamp,
				DEFAULT_MOTION_BLUR_OPTIONS.velocityClamp
			),
			0.005,
			0.25
		);
		const depthReject = clamp(
			finiteOr(options.depthReject, DEFAULT_MOTION_BLUR_OPTIONS.depthReject),
			0.0001,
			0.25
		);
		const centerWeight = clamp(
			finiteOr(options.centerWeight, DEFAULT_MOTION_BLUR_OPTIONS.centerWeight),
			0,
			4
		);
		uploadWebGPUMotionBlurParams(
			context.shared,
			resources,
			target.width,
			target.height,
			shutterScale,
			maxSamples,
			velocityClamp,
			depthReject,
			centerWeight
		);
		const binding = context.shared.getCachedBindGroup(
			`motion-blur-${target === targets.postPing ? "ping" : "pong"}`,
			resources.pipeline,
			[
				{ binding: 0, resource: input },
				{ binding: 1, resource: motionTexture },
				{ binding: 2, resource: context.shared.sampler },
				{ binding: 3, resource: resources.params },
				{ binding: 4, resource: target },
			],
			"WebGPUMotionBlur_Binding"
		);
		context.encoder.beginComputePass({ label: "WebGPUMotionBlur" });
		context.encoder.setComputePipeline(resources.pipeline);
		context.encoder.setBindingGroup(0, binding);
		context.encoder.dispatchWorkgroups(
			ceilDiv(target.width, WEBGPU_WORKGROUP_SIZE),
			ceilDiv(target.height, WEBGPU_WORKGROUP_SIZE),
			1
		);
		context.encoder.endComputePass();
		return true;
	}

	private async _ensureResources(
		shared: WebGPUPostProcessServices
	): Promise<WebGPUMotionBlurResources> {
		let resources = this._resources.get(shared);
		if (!resources) {
			resources = {
				shared,
				module: null,
				pipeline: null,
				params: null,
				paramData: new Float32Array(8),
				paramUploaded: false,
			};
			this._resources.set(shared, resources);
		}
		await shared.ensureCommonResources();
		if (!resources.module) {
			const shader = await ShaderSource.loadFile(
				() => import("../../shaders/webgpu/postprocess/motionBlur.wgsl?raw"),
				"webgpu.postprocess.motionBlur",
				"./webgpu/postprocess/motionBlur.wgsl",
				"postprocess",
			);
			resources.module = await shared.compute.createShaderModule({
				label: "WebGPUMotionBlurShader",
				code: shader.source.code,
				sourceMap: shader.source.sourceMap,
				language: "wgsl",
				stage: "compute",
				sourceKind: "postprocess",
			});
		}
		if (!resources.pipeline) {
			resources.pipeline = await shared.compute.createComputePipeline({
				label: "WebGPUMotionBlurPipeline",
				compute: { module: resources.module, entryPoint: "csMain" },
			});
		}
		if (!resources.params) {
			resources.params = shared.compute.createBuffer({
				label: "WebGPUMotionBlurParams",
				size: 8 * 4,
				usage: BufferUsage.Uniform | BufferUsage.CopyDst,
			});
		}
		return resources;
	}
}
/** @internal WebGL implementation for the built-in motion blur pass. */
export class WebGLMotionBlurImplementation
	implements PostProcessPassImplementation<WebGLMotionBlurContext, MotionBlurOptions>
{
	public readonly id = "motion-blur:webgl";
	public describeExecution() {
		return {
			...WEBGL_VERSIONED_EXECUTION,
			gBuffer: (["depth", "motion"] as const).map(
				(semantic) => ({ semantic, ...POST_PROCESS_SAMPLED_READ })
			),
		} satisfies PostProcessExecutionDeclaration;
	}
	private _programCompiler: WebGLProgramCompiler | null = null;
	private _programSlot: WebGLFullscreenProgramSlot<WebGLMotionBlurProgram> | null = null;

	public async warmup(context: WebGLMotionBlurContext | undefined): Promise<void> {
		if (context) {
			await this._getProgramSlot(context.programCompiler).warmupAsync();
		}
	}

	public async execute(
		request: PostProcessPassRequest<MotionBlurOptions>,
		context: WebGLMotionBlurContext | undefined
	): Promise<PostProcessPassResult> {
		const motionTexture = context?.resources.getGBuffer("motion");
		if (!context || !motionTexture) {
			return { ran: false };
		}
		const target = resolveWebGLTarget(context);
		if (!target) {
			return { ran: false };
		}
		const options = request.options;
		const shutterScale = sanitizeFiniteClamped(
			options?.shutterScale,
			DEFAULT_MOTION_BLUR_OPTIONS.shutterScale,
			MOTION_BLUR_SHUTTER_SCALE_RANGE[0],
			MOTION_BLUR_SHUTTER_SCALE_RANGE[1]
		);
		const maxSamples = clamp(
			Math.round(
				finiteOr(options?.maxSamples, DEFAULT_MOTION_BLUR_OPTIONS.maxSamples)
			),
			MOTION_BLUR_MAX_SAMPLES_RANGE[0],
			MOTION_BLUR_MAX_SAMPLES_RANGE[1]
		);
		const velocityClamp = sanitizeFiniteClamped(
			options?.velocityClamp,
			DEFAULT_MOTION_BLUR_OPTIONS.velocityClamp,
			MOTION_BLUR_VELOCITY_CLAMP_RANGE[0],
			MOTION_BLUR_VELOCITY_CLAMP_RANGE[1]
		);
		const depthReject = sanitizeFiniteClamped(
			options?.depthReject,
			DEFAULT_MOTION_BLUR_OPTIONS.depthReject,
			MOTION_BLUR_DEPTH_REJECT_RANGE[0],
			MOTION_BLUR_DEPTH_REJECT_RANGE[1]
		);
		const centerWeight = sanitizeFiniteClamped(
			options?.centerWeight,
			DEFAULT_MOTION_BLUR_OPTIONS.centerWeight,
			MOTION_BLUR_CENTER_WEIGHT_RANGE[0],
			MOTION_BLUR_CENTER_WEIGHT_RANGE[1]
		);

		const gl = context.gl;
		const program = await this._getProgramSlot(context.programCompiler).tryGetAsync();
		if (!program) {
			return { ran: false };
		}
		bindWebGLPostTarget(context, program.program, target.texture);
		gl.activeTexture(gl.TEXTURE0);
		gl.bindTexture(gl.TEXTURE_2D, target.source);
		gl.activeTexture(gl.TEXTURE1);
		gl.bindTexture(gl.TEXTURE_2D, motionTexture);
		const uniforms = program.uniforms;
		if (uniforms.sourceMap) gl.uniform1i(uniforms.sourceMap, 0);
		if (uniforms.motionDepthMap) gl.uniform1i(uniforms.motionDepthMap, 1);
		if (uniforms.texelSize) {
			gl.uniform2f(
				uniforms.texelSize,
				1 / Math.max(1, context.width),
				1 / Math.max(1, context.height)
			);
		}
		if (uniforms.motionParams) {
			gl.uniform4f(
				uniforms.motionParams,
				shutterScale,
				maxSamples,
				velocityClamp,
				depthReject
			);
		}
		if (uniforms.centerWeight) {
			gl.uniform1f(uniforms.centerWeight, centerWeight);
		}
		context.drawFullscreen();
		gl.bindVertexArray(null);
		return { ran: true };
	}

	public destroy(): void {
		this._programSlot?.destroy();
		this._programSlot = null;
		this._programCompiler = null;
	}

	private _getProgramSlot(
		compiler: WebGLProgramCompiler
	): WebGLFullscreenProgramSlot<WebGLMotionBlurProgram> {
		if (this._programCompiler !== compiler) {
			this._programSlot?.destroy();
			this._programCompiler = compiler;
			this._programSlot = compiler.createFullscreenSlot({
				label: "WebGLMotionBlurProgram",
				fragment: webglPostProcessFragment(
					"motionBlurFragment", () => import("../../shaders/webgl/postprocess/motionBlurFragment.glsl?raw"),
				),
				reflect: (gl, program) => ({
					program,
					uniforms: {
						sourceMap: gl.getUniformLocation(program, "uSourceMap"),
						motionDepthMap: gl.getUniformLocation(
							program,
							"uMotionDepthMap"
						),
						texelSize: gl.getUniformLocation(program, "uTexelSize"),
						motionParams: gl.getUniformLocation(program, "uMotionParams"),
						centerWeight: gl.getUniformLocation(program, "uCenterWeight"),
					},
				}),
			});
		}
		return this._programSlot!;
	}
}
export interface MotionBlurPassConfig
	extends Omit<
		PostProcessPassConfig<MotionBlurOptions>,
		| "id"
		| "builtIn"
		| "label"
		| "placement"
		| "order"
		| "implementations"
	> {}

/**
 * Stateful logical motion blur pass.
 */
export class MotionBlurPass extends PostProcessPass<
	MotionBlurOptions,
	MotionBlurOptions
> {
	public constructor(config: MotionBlurPassConfig = {}) {
		super({
			...config,
			alphaContract: "premultiplied",
			id: MOTION_BLUR_PASS_ORDER.id,
			schedule: {
				placement: config.schedule?.placement ?? MOTION_BLUR_PASS_ORDER.placement,
				order: config.schedule?.order ?? MOTION_BLUR_PASS_ORDER.order,
			},
			label: "motion blur",
			colorContract: config.colorContract ?? {
				input: "scene-linear-hdr",
				output: "scene-linear-hdr",
			},
			implementations: {
				webgpu: () => new WebGPUMotionBlurImplementation(),
				webgl: () => new WebGLMotionBlurImplementation(),
			},
		});
	}

	public override normalizeOptions(): MotionBlurOptions {
		return {
			...DEFAULT_MOTION_BLUR_OPTIONS,
			...this.getRawOptions(),
		};
	}

}
function uploadWebGPUMotionBlurParams(
	shared: WebGPUPostProcessServices,
	resources: WebGPUMotionBlurResources,
	width: number,
	height: number,
	shutterScale: number,
	maxSamples: number,
	velocityClamp: number,
	depthReject: number,
	centerWeight: number
): void {
	if (!resources.params) {
		return;
	}
	const data = resources.paramData;
	let changed = !resources.paramUploaded;
	changed =
		setWebGPUParamIfChanged(data, 0, 1 / Math.max(width, 1)) || changed;
	changed =
		setWebGPUParamIfChanged(data, 1, 1 / Math.max(height, 1)) || changed;
	changed = setWebGPUParamIfChanged(data, 2, shutterScale) || changed;
	changed = setWebGPUParamIfChanged(data, 3, maxSamples) || changed;
	changed = setWebGPUParamIfChanged(data, 4, velocityClamp) || changed;
	changed = setWebGPUParamIfChanged(data, 5, depthReject) || changed;
	changed = setWebGPUParamIfChanged(data, 6, centerWeight) || changed;
	changed = setWebGPUParamIfChanged(data, 7, 0) || changed;
	if (!changed) {
		return;
	}
	shared.compute.writeBuffer(resources.params, data);
	resources.paramUploaded = true;
}

function setWebGPUParamIfChanged(
	data: Float32Array<ArrayBuffer>,
	index: number,
	value: number
): boolean {
	const nextValue = Math.fround(value);
	if (data[index] === nextValue) {
		return false;
	}
	data[index] = nextValue;
	return true;
}
