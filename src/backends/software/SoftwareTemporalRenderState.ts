import type { Matrix4 } from "../../maths/Matrix4";

/** @internal Software scene state used to generate temporal motion inputs. */
export interface SoftwareTemporalRenderState {
	readonly currentJitter: readonly [number, number];
	readonly previousJitter: readonly [number, number];
	readonly previousViewProjection: Matrix4 | null;
	readonly currentViewProjection: Matrix4;
	readonly previousWorldMatrices: ReadonlyMap<string, Matrix4>;
	readonly currentWorldMatrices: Map<string, Matrix4>;
}
