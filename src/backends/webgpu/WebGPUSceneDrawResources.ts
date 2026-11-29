import type { DrawPacket } from "../../pipeline/types";
import type { WarmupPhaseCounters } from "../../pipeline/WarmupPlanner";
import { toShaderCompileError } from "../../pipeline/WarmupPlanner";
import type { WebGPUDrawResourceAssembler } from "./WebGPUDrawResourceAssembler";
import type {
	WebGPUDrawResourceOptions,
	WebGPUDrawResourceResult,
	WebGPUPreparedFrameResources,
} from "./WebGPUResourceContracts";
import type { WebGPUScenePipelineResources } from "./WebGPUScenePipelineResources";
import {
	WEBGPU_TRANSMISSION_CAPTURE_DRAW_OPTIONS,
	type WebGPUSceneTargetMode,
} from "./WebGPUScenePassDescriptors";

export interface WebGPUSceneWarmupRequest {
	readonly phase?: string;
	readonly packets: readonly DrawPacket[];
	readonly frameResources: WebGPUPreparedFrameResources;
	readonly sceneTargetMode: WebGPUSceneTargetMode;
	readonly sampleCount: number;
	readonly enableEarlyZPrepass: boolean;
	readonly transmissionCapturePackets?: readonly DrawPacket[];
	yieldIfNeeded(): Promise<void>;
}

/** @internal Scene draw preparation paired with scene-owned pipelines. */
export class WebGPUSceneDrawResources {
	public constructor(
		private readonly _assembler: WebGPUDrawResourceAssembler,
		private readonly _pipelines: WebGPUScenePipelineResources,
	) {}

	public getDrawResources(
		packet: DrawPacket,
		frameResources: WebGPUPreparedFrameResources,
		options: WebGPUDrawResourceOptions,
	): WebGPUDrawResourceResult {
		return this._assembler.getDrawResources(
			packet,
			frameResources,
			options,
			this._pipelines,
		);
	}

	public async warmup(
		request: WebGPUSceneWarmupRequest,
	): Promise<WarmupPhaseCounters> {
		let total = 0;
		let compiled = 0;
		let skipped = 0;
		let failed = 0;
		const errors = [];
		const compileVariant = async (
			packet: DrawPacket,
			options: WebGPUDrawResourceOptions,
		): Promise<boolean> => {
			total++;
			try {
				const draws = await this.getDrawResources(packet, request.frameResources, options);
				if (draws && draws.length > 0) {
					compiled++;
					return true;
				}
				skipped++;
				return false;
			} catch (error) {
				failed++;
				const mode = options.transparentPipelineMode ?? options.drawMode ?? "default";
				errors.push(toShaderCompileError(
					error, "webgpu", `WebGPUSceneWarmup:${packet.submission.id}:${mode}`,
				));
				return false;
			} finally {
				await request.yieldIfNeeded();
			}
		};
		for (const packet of request.packets) {
			await compileVariant(packet, {
				sceneTargetMode: request.sceneTargetMode,
				sampleCount: request.sampleCount,
			});
			if (request.enableEarlyZPrepass) {
				const earlyZCompiled = await compileVariant(packet, {
					sceneTargetMode: request.sceneTargetMode,
					drawMode: "early-z-prepass",
					sampleCount: request.sampleCount,
				});
				if (earlyZCompiled) await compileVariant(packet, {
					sceneTargetMode: request.sceneTargetMode,
					drawMode: "early-z-color",
					sampleCount: request.sampleCount,
				});
			}
		}
		for (const packet of request.transmissionCapturePackets ?? []) {
			await compileVariant(packet, WEBGPU_TRANSMISSION_CAPTURE_DRAW_OPTIONS);
		}
		return {
			phase: request.phase ?? "webgpu-scene",
			total,
			compiled,
			skipped,
			failed,
			errors,
		};
	}

	public onShaderRuntimeChanged(): void {
		this._pipelines.invalidateShaderRuntimeCaches();
	}

	public destroy(): void {
		this._pipelines.destroy();
	}
}
