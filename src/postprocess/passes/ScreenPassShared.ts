import type { ICommandEncoder } from "../../backends/ICommandEncoder";
import type { IRenderTexture } from "../../backends/types";
import type {
	WebGPUPostProcessFrameTargets,
	WebGPUPostProcessServices,
} from "../../backends/webgpu/WebGPUPostProcessContracts";
import type { WebGLProgramCompiler } from "../../backends/webgl/WebGLProgramCompiler";
import type { WebGPUVolumetricLightingData } from "../../backends/webgpu/types";
import type { PostProcessResourceAccessor } from "../types";
import type { DisplayOutputState } from "../../rendering/DisplayOutput";
import { shaderFile, type RawShaderImporter } from "../../shaders/ShaderSource";

export type EmptyOptions = Record<string, never>;

/** @internal Software context supplied to built-in screen post-process implementations. */
export interface SoftwareBuiltinPostProcessContext {
	readonly canvasContext: CanvasRenderingContext2D | null;
	readonly displayOutput?: DisplayOutputState;
	readonly resources: PostProcessResourceAccessor<ArrayBufferView>;
}

/** @internal WebGPU context supplied to built-in screen post-process implementations. */
export interface WebGPUScreenPostProcessContext {
	readonly encoder?: ICommandEncoder;
	readonly targets?: WebGPUPostProcessFrameTargets;
	readonly shared: WebGPUPostProcessServices;
	readonly resources: PostProcessResourceAccessor<IRenderTexture>;
	readonly frameBinding?: unknown;
	readonly lightingState?: unknown;
	readonly volumetricLightingData: WebGPUVolumetricLightingData | null;
}

/** @internal WebGPU runtime context supplied to built-in screen implementations. */
export type WebGPURuntimePostProcessContext = WebGPUScreenPostProcessContext;

/** @internal WebGL context supplied to built-in screen post-process implementations. */
export interface WebGLScreenPostProcessContext {
	readonly gl: WebGL2RenderingContext;
	readonly displayOutput?: DisplayOutputState;
	readonly programCompiler: WebGLProgramCompiler;
	readonly fullscreenVao: WebGLVertexArrayObject | null;
	readonly postFramebuffer: WebGLFramebuffer | null;
	readonly sceneColorTexture: WebGLTexture | null;
	readonly width: number;
	readonly height: number;
	readonly resources: PostProcessResourceAccessor<WebGLTexture>;
	getSourceTexture(): WebGLTexture | null;
	bindColorTarget(texture: WebGLTexture): void;
	drawFullscreen(): void;
}

export interface ResolvedWebGLTarget {
	readonly source: WebGLTexture;
	readonly texture: WebGLTexture;
}

/** @internal Builds a fullscreen slot's file reference using the WebGL effect naming convention. */
export function webglPostProcessFragment(name: string, load: RawShaderImporter) {
	return shaderFile(`webgl.part.${name}`, `./webgl/postprocess/${name}.glsl`, load);
}

export function resolveWebGPUTarget(
	context: WebGPUScreenPostProcessContext
): IRenderTexture {
	const output = context.resources.color.output;
	if (!output) {
		throw new Error("WebGPU post-process pass has no assigned color output.");
	}
	return output;
}

export function resolveWebGLTarget(
	context: WebGLScreenPostProcessContext | undefined
): ResolvedWebGLTarget | null {
	if (
		!context?.postFramebuffer ||
		!context.sceneColorTexture ||
		!context.fullscreenVao
	) {
		return null;
	}
	const source = context.resources.color.input ?? context.getSourceTexture();
	if (!source) {
		return null;
	}
	const texture = context.resources.color.output;
	if (!texture) {
		return null;
	}
	return { source, texture };
}

export function bindWebGLPostTarget(
	context: WebGLScreenPostProcessContext,
	program: WebGLProgram,
	targetTexture: WebGLTexture
): void {
	const gl = context.gl;
	gl.bindFramebuffer(gl.FRAMEBUFFER, context.postFramebuffer);
	context.bindColorTarget(targetTexture);
	gl.viewport(0, 0, context.width, context.height);
	gl.useProgram(program);
	gl.bindVertexArray(context.fullscreenVao);
	gl.disable(gl.CULL_FACE);
	gl.disable(gl.DEPTH_TEST);
	gl.disable(gl.BLEND);
}
