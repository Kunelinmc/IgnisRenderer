import type { FramePassStage } from "./types";

export const RENDER_DIRTY_REASON_MASK = {
	unknown: 1 << 0,
	resize: 1 << 1,
	camera: 1 << 2,
	transform: 1 << 3,
	material: 1 << 4,
	texture: 1 << 5,
	lighting: 1 << 6,
	shadow: 1 << 7,
	postfx: 1 << 8,
	interaction: 1 << 9,
	physics: 1 << 10,
	particles: 1 << 11,
	decal: 1 << 12,
	"probe-capture": 1 << 13,
	"render-target": 1 << 14,
} as const;

export type BuiltinRenderDirtyReason = keyof typeof RENDER_DIRTY_REASON_MASK;
export type RenderDirtyReason = BuiltinRenderDirtyReason | (string & {});

export const RENDER_DIRTY_GROUP = {
	postfx: RENDER_DIRTY_REASON_MASK.postfx,
	shading:
		RENDER_DIRTY_REASON_MASK.material |
		RENDER_DIRTY_REASON_MASK.texture |
		RENDER_DIRTY_REASON_MASK.lighting |
		RENDER_DIRTY_REASON_MASK.shadow |
		RENDER_DIRTY_REASON_MASK["probe-capture"] |
		RENDER_DIRTY_REASON_MASK.decal,
} as const;

export interface DirtyRect {
	x: number;
	y: number;
	width: number;
	height: number;
}

export interface DirtyTileCoverage {
	tileSize: number;
	tileColumns: number;
	tileRows: number;
	dirtyTiles: number[];
}

export interface IncrementalRenderingOptions {
	enabled: boolean;
	maxDirtyRects: number;
	dirtyTileSize: number;
	fullFrameFallbackAreaRatio: number;
	temporalPolicy: "conservative-reset";
}

export interface IncrementalFrameStats {
	enabled: boolean;
	reasonMask: number;
	forceFullFrame: boolean;
	temporalHistoryReset: boolean;
	firstPass: FramePassStage | null;
	dirtyRectCount: number;
	dirtyTileCount: number;
	dirtyTileSize: number;
	dirtyTileColumns: number;
	dirtyTileRows: number;
	dirtyAreaRatio: number;
	dirtyRects: DirtyRect[];
	dirtyTiles: number[];
}

/**
 * A half-open range of tile indices in row-major tile-grid order.
 */
export interface IncrementalTileRange {
	readonly startTile: number;
	readonly endTileExclusive: number;
}

export type IncrementalTileCoverageMode = "full" | "partial" | "unchanged";

/**
 * A normalized, non-overlapping tile coverage snapshot for one viewport.
 *
 * `updatedTileRanges` and `reusableTileRanges` always partition the tile grid.
 */
export interface IncrementalTileCoverage {
	readonly mode: IncrementalTileCoverageMode;
	readonly tileSize: number;
	readonly tileColumns: number;
	readonly tileRows: number;
	readonly updatedTileRanges: readonly IncrementalTileRange[];
	readonly reusableTileRanges: readonly IncrementalTileRange[];
}

/**
 * Incremental planning and final-output preservation state for one frame.
 */
export interface IncrementalFrameStatus {
	readonly plan: IncrementalFrameStats;
	readonly plannedCoverage: IncrementalTileCoverage;
	readonly finalOutputCoverage: IncrementalTileCoverage;
}

/**
 * Creates a normalized tile coverage snapshot from updated tile indices.
 *
 * @param tileSize Tile edge length in pixels.
 * @param tileColumns Number of viewport tile columns.
 * @param tileRows Number of viewport tile rows.
 * @param updatedTiles Tile indices whose output may change.
 * @param mode Optional conservative override used for full-frame fallbacks.
 * @returns A coverage snapshot whose updated and reusable ranges partition the grid.
 */
export function createIncrementalTileCoverage(
	tileSize: number,
	tileColumns: number,
	tileRows: number,
	updatedTiles: readonly number[],
	mode?: IncrementalTileCoverageMode,
): IncrementalTileCoverage {
	const resolvedTileSize = Math.max(1, Math.floor(tileSize));
	const resolvedColumns = Math.max(1, Math.floor(tileColumns));
	const resolvedRows = Math.max(1, Math.floor(tileRows));
	const tileCount = resolvedColumns * resolvedRows;
	const normalizedTiles = Array.from(
		new Set(
			updatedTiles.filter(
				(tile) => Number.isInteger(tile) && tile >= 0 && tile < tileCount,
			),
		),
	).sort((left, right) => left - right);
	const resolvedMode = mode ??
		(normalizedTiles.length === 0 ?
			"unchanged"
		: normalizedTiles.length >= tileCount ?
			"full"
		: "partial");
	if (resolvedMode === "full") {
		return {
			mode: "full",
			tileSize: resolvedTileSize,
			tileColumns: resolvedColumns,
			tileRows: resolvedRows,
			updatedTileRanges: [{ startTile: 0, endTileExclusive: tileCount }],
			reusableTileRanges: [],
		};
	}
	if (resolvedMode === "unchanged") {
		return {
			mode: "unchanged",
			tileSize: resolvedTileSize,
			tileColumns: resolvedColumns,
			tileRows: resolvedRows,
			updatedTileRanges: [],
			reusableTileRanges: [{ startTile: 0, endTileExclusive: tileCount }],
		};
	}

	const updatedTileRanges = tileIndicesToRanges(normalizedTiles);
	return {
		mode: "partial",
		tileSize: resolvedTileSize,
		tileColumns: resolvedColumns,
		tileRows: resolvedRows,
		updatedTileRanges,
		reusableTileRanges: complementTileRanges(updatedTileRanges, tileCount),
	};
}

function tileIndicesToRanges(
	tiles: readonly number[],
): IncrementalTileRange[] {
	const ranges: IncrementalTileRange[] = [];
	for (const tile of tiles) {
		const previous = ranges[ranges.length - 1];
		if (previous && previous.endTileExclusive === tile) {
			ranges[ranges.length - 1] = {
				startTile: previous.startTile,
				endTileExclusive: tile + 1,
			};
			continue;
		}
		ranges.push({ startTile: tile, endTileExclusive: tile + 1 });
	}
	return ranges;
}

function complementTileRanges(
	ranges: readonly IncrementalTileRange[],
	tileCount: number,
): IncrementalTileRange[] {
	const complement: IncrementalTileRange[] = [];
	let cursor = 0;
	for (const range of ranges) {
		if (cursor < range.startTile) {
			complement.push({
				startTile: cursor,
				endTileExclusive: range.startTile,
			});
		}
		cursor = range.endTileExclusive;
	}
	if (cursor < tileCount) {
		complement.push({ startTile: cursor, endTileExclusive: tileCount });
	}
	return complement;
}

export interface IncrementalFrameContext {
	enabled: boolean;
	forceFullFrame: boolean;
	dirtyRects: DirtyRect[];
	dirtyTileSize: number;
	dirtyTileColumns: number;
	dirtyTileRows: number;
	dirtyTiles: number[];
	dirtyAreaRatio: number;
	firstPass: FramePassStage | null;
	reasonMask: number;
	temporalHistoryReset: boolean;
}

export const DEFAULT_INCREMENTAL_DIRTY_TILE_SIZE = 32;

export const DEFAULT_INCREMENTAL_RENDERING_OPTIONS: IncrementalRenderingOptions =
	{
		enabled: true,
		maxDirtyRects: 16,
		dirtyTileSize: DEFAULT_INCREMENTAL_DIRTY_TILE_SIZE,
		fullFrameFallbackAreaRatio: 0.3,
		temporalPolicy: "conservative-reset",
	};

const DIRTY_REASON_MASK_BY_NAME = new Map<string, number>(Object.entries(RENDER_DIRTY_REASON_MASK));
const SCENE_BOUNDS_DIRTY_REASONS =
	RENDER_DIRTY_REASON_MASK.unknown |
	RENDER_DIRTY_REASON_MASK.transform |
	RENDER_DIRTY_REASON_MASK.physics |
	RENDER_DIRTY_REASON_MASK.particles;

export function doesRenderDirtyReasonInvalidateSceneBounds(
	reason: RenderDirtyReason
): boolean {
	return (renderDirtyReasonToMask(reason) & SCENE_BOUNDS_DIRTY_REASONS) !== 0;
}

export function renderDirtyReasonToMask(
	reason: RenderDirtyReason | undefined
): number {
	return DIRTY_REASON_MASK_BY_NAME.get(reason ?? "unknown") ?? RENDER_DIRTY_REASON_MASK.unknown;
}

export function hasAnyDirtyReason(
	mask: number,
	...reasons: RenderDirtyReason[]
): boolean {
	for (const reason of reasons) {
		if ((mask & renderDirtyReasonToMask(reason)) !== 0) {
			return true;
		}
	}
	return false;
}

function normalizeIncrementalRenderingOptions(
	options?: Partial<IncrementalRenderingOptions> | null
): IncrementalRenderingOptions {
	const source = options ?? {};
	return {
		enabled: source.enabled ?? DEFAULT_INCREMENTAL_RENDERING_OPTIONS.enabled,
		maxDirtyRects: clampInteger(
			source.maxDirtyRects,
			1,
			256,
			DEFAULT_INCREMENTAL_RENDERING_OPTIONS.maxDirtyRects
		),
		dirtyTileSize: clampInteger(
			source.dirtyTileSize,
			4,
			512,
			DEFAULT_INCREMENTAL_RENDERING_OPTIONS.dirtyTileSize
		),
		fullFrameFallbackAreaRatio: clampNumber(
			source.fullFrameFallbackAreaRatio,
			0.01,
			1,
			DEFAULT_INCREMENTAL_RENDERING_OPTIONS.fullFrameFallbackAreaRatio
		),
		temporalPolicy: "conservative-reset",
	};
}

export function mergeIncrementalRenderingOptions(
	current: IncrementalRenderingOptions,
	next?: Partial<IncrementalRenderingOptions> | null
): IncrementalRenderingOptions {
	if (!next) {
		return current;
	}
	return normalizeIncrementalRenderingOptions({
		...current,
		...next,
	});
}

export function makeFullScreenRect(width: number, height: number): DirtyRect {
	return {
		x: 0,
		y: 0,
		width: Math.max(1, Math.floor(width)),
		height: Math.max(1, Math.floor(height)),
	};
}

function clampDirtyRect(
	rect: DirtyRect,
	width: number,
	height: number
): DirtyRect | null {
	const maxWidth = Math.max(1, Math.floor(width));
	const maxHeight = Math.max(1, Math.floor(height));
	const minX = Math.max(0, Math.floor(rect.x));
	const minY = Math.max(0, Math.floor(rect.y));
	const maxX = Math.min(maxWidth, Math.ceil(rect.x + rect.width));
	const maxY = Math.min(maxHeight, Math.ceil(rect.y + rect.height));
	const clampedWidth = maxX - minX;
	const clampedHeight = maxY - minY;
	if (clampedWidth <= 0 || clampedHeight <= 0) {
		return null;
	}
	return {
		x: minX,
		y: minY,
		width: clampedWidth,
		height: clampedHeight,
	};
}

export function buildDirtyTileCoverage(
	rects: DirtyRect[],
	width: number,
	height: number,
	tileSize: number
): DirtyTileCoverage {
	const resolvedWidth = Math.max(1, Math.floor(width));
	const resolvedHeight = Math.max(1, Math.floor(height));
	const resolvedTileSize = clampInteger(
		tileSize,
		4,
		512,
		DEFAULT_INCREMENTAL_DIRTY_TILE_SIZE
	);
	const tileColumns = Math.max(1, Math.ceil(resolvedWidth / resolvedTileSize));
	const tileRows = Math.max(1, Math.ceil(resolvedHeight / resolvedTileSize));
	const tileCount = tileColumns * tileRows;
	const visited = new Uint8Array(tileCount);
	const dirtyTiles: number[] = [];

	for (const rect of rects) {
		const clamped = clampDirtyRect(rect, resolvedWidth, resolvedHeight);
		if (!clamped) {
			continue;
		}
		const minTileX = Math.floor(clamped.x / resolvedTileSize);
		const minTileY = Math.floor(clamped.y / resolvedTileSize);
		const maxTileX = Math.floor(
			(clamped.x + clamped.width - 1) / resolvedTileSize
		);
		const maxTileY = Math.floor(
			(clamped.y + clamped.height - 1) / resolvedTileSize
		);
		for (let tileY = minTileY; tileY <= maxTileY; tileY++) {
			for (let tileX = minTileX; tileX <= maxTileX; tileX++) {
				const tileIndex = tileY * tileColumns + tileX;
				if (tileIndex < 0 || tileIndex >= tileCount || visited[tileIndex] !== 0) {
					continue;
				}
				visited[tileIndex] = 1;
				dirtyTiles.push(tileIndex);
			}
		}
	}

	dirtyTiles.sort((left, right) => left - right);
	return {
		tileSize: resolvedTileSize,
		tileColumns,
		tileRows,
		dirtyTiles,
	};
}

export function tileCoverageToDirtyRects(
	coverage: DirtyTileCoverage,
	maxRects: number,
	width: number,
	height: number
): DirtyRect[] {
	if (coverage.dirtyTiles.length === 0) {
		return [];
	}
	const resolvedWidth = Math.max(1, Math.floor(width));
	const resolvedHeight = Math.max(1, Math.floor(height));
	const tileRects: DirtyRect[] = [];
	for (const tileIndex of coverage.dirtyTiles) {
		const tileX = tileIndex % coverage.tileColumns;
		const tileY = Math.floor(tileIndex / coverage.tileColumns);
		if (
			tileX < 0 ||
			tileY < 0 ||
			tileX >= coverage.tileColumns ||
			tileY >= coverage.tileRows
		) {
			continue;
		}
		const x = tileX * coverage.tileSize;
		const y = tileY * coverage.tileSize;
		tileRects.push({
			x,
			y,
			width: Math.min(coverage.tileSize, resolvedWidth - x),
			height: Math.min(coverage.tileSize, resolvedHeight - y),
		});
	}
	return mergeDirtyRects(tileRects, maxRects, resolvedWidth, resolvedHeight);
}

export function getDirtyTileCoverageAreaRatio(
	coverage: DirtyTileCoverage,
	width: number,
	height: number
): number {
	const resolvedWidth = Math.max(1, Math.floor(width));
	const resolvedHeight = Math.max(1, Math.floor(height));
	const area = resolvedWidth * resolvedHeight;
	let dirtyArea = 0;
	for (const tileIndex of coverage.dirtyTiles) {
		const tileX = tileIndex % coverage.tileColumns;
		const tileY = Math.floor(tileIndex / coverage.tileColumns);
		if (
			tileX < 0 ||
			tileY < 0 ||
			tileX >= coverage.tileColumns ||
			tileY >= coverage.tileRows
		) {
			continue;
		}
		const x = tileX * coverage.tileSize;
		const y = tileY * coverage.tileSize;
		const tileWidth = Math.min(coverage.tileSize, resolvedWidth - x);
		const tileHeight = Math.min(coverage.tileSize, resolvedHeight - y);
		if (tileWidth > 0 && tileHeight > 0) {
			dirtyArea += tileWidth * tileHeight;
		}
	}
	return Math.max(0, Math.min(1, dirtyArea / area));
}

export function inflateDirtyRects(
	rects: DirtyRect[],
	amount: number,
	width: number,
	height: number
): DirtyRect[] {
	const inflateAmount = Math.max(0, Math.floor(amount));
	if (inflateAmount <= 0 || rects.length === 0) {
		return rects.slice();
	}
	const result: DirtyRect[] = [];
	for (const rect of rects) {
		const inflated = clampDirtyRect(
			{
				x: rect.x - inflateAmount,
				y: rect.y - inflateAmount,
				width: rect.width + inflateAmount * 2,
				height: rect.height + inflateAmount * 2,
			},
			width,
			height
		);
		if (inflated) {
			result.push(inflated);
		}
	}
	return result;
}

export function mergeDirtyRects(
	rects: DirtyRect[],
	maxRects: number,
	width: number,
	height: number
): DirtyRect[] {
	const normalized: DirtyRect[] = [];
	for (const rect of rects) {
		const clamped = clampDirtyRect(rect, width, height);
		if (!clamped) continue;
		normalized.push(clamped);
	}
	if (normalized.length <= 1) {
		return normalized;
	}

	normalized.sort((left, right) => {
		if (left.x !== right.x) return left.x - right.x;
		return left.y - right.y;
	});

	const merged: DirtyRect[] = [];
	for (const rect of normalized) {
		let current = rect;
		for (let i = merged.length - 1; i >= 0; i--) {
			const previous = merged[i];
			if (!dirtyRectsIntersectOrTouch(previous, current)) {
				continue;
			}
			current = unionDirtyRect(previous, current);
			merged.splice(i, 1);
		}
		merged.push(current);
	}

	const cappedMaxRects = clampInteger(maxRects, 1, 256, 16);
	while (merged.length > cappedMaxRects) {
		let bestLeft = 0;
		let bestRight = 1;
		let bestGrowth = Number.POSITIVE_INFINITY;
		for (let leftIndex = 0; leftIndex < merged.length; leftIndex++) {
			for (
				let rightIndex = leftIndex + 1;
				rightIndex < merged.length;
				rightIndex++
			) {
				const left = merged[leftIndex];
				const right = merged[rightIndex];
				const union = unionDirtyRect(left, right);
				const growth = getDirtyRectArea(union) -
					(getDirtyRectArea(left) + getDirtyRectArea(right));
				if (growth < bestGrowth) {
					bestGrowth = growth;
					bestLeft = leftIndex;
					bestRight = rightIndex;
				}
			}
		}
		const union = unionDirtyRect(merged[bestLeft], merged[bestRight]);
		merged.splice(bestRight, 1);
		merged.splice(bestLeft, 1, union);
	}

	return merged;
}

function unionDirtyRect(left: DirtyRect, right: DirtyRect): DirtyRect {
	const minX = Math.min(left.x, right.x);
	const minY = Math.min(left.y, right.y);
	const maxX = Math.max(left.x + left.width, right.x + right.width);
	const maxY = Math.max(left.y + left.height, right.y + right.height);
	return {
		x: minX,
		y: minY,
		width: maxX - minX,
		height: maxY - minY,
	};
}

function getDirtyRectArea(rect: DirtyRect): number {
	return Math.max(0, rect.width) * Math.max(0, rect.height);
}

function dirtyRectsIntersectOrTouch(left: DirtyRect, right: DirtyRect): boolean {
	return (
		left.x <= right.x + right.width &&
		left.x + left.width >= right.x &&
		left.y <= right.y + right.height &&
		left.y + left.height >= right.y
	);
}

function clampNumber(
	value: number | undefined,
	min: number,
	max: number,
	fallback: number
): number {
	if (typeof value !== "number" || !Number.isFinite(value)) {
		return fallback;
	}
	return Math.min(max, Math.max(min, value));
}

function clampInteger(
	value: number | undefined,
	min: number,
	max: number,
	fallback: number
): number {
	if (typeof value !== "number" || !Number.isFinite(value)) {
		return fallback;
	}
	return Math.min(max, Math.max(min, Math.floor(value)));
}
