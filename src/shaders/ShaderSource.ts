/// <reference path="./rawShaderModules.d.ts" />

import { Platform } from "../foundation/Platform";
import {
	buildShaderSourceArtifact,
	cloneShaderSourceArtifact,
	resolveShaderSourceRequest,
	validateShaderCompositionManifest,
	type ShaderCompositionManifest,
	type ShaderManifestSource,
	type ShaderManifestSourceParams,
	type ShaderModuleSourceArtifact,
	type ShaderSourceArtifact,
} from "./ShaderManifest";
import { createInlineCompositeShaderSource } from "./runtime";
import type { ShaderSourceSegmentKind } from "./runtime/types";

export type { WebGLDeformationSpecialization } from "./webgl/sources";
export type {
	ShaderModuleSourceArtifact,
	ShaderProgramSourceArtifact,
	ShaderSourceArtifact,
} from "./ShaderManifest";

type NodeFsModule = {
	readFile: (path: string | URL, options?: string | { encoding?: string }) => Promise<string>;
};
export interface WebGLSceneLightLimits {
	maxDirectionalLights: number;
	maxPointLights: number;
	maxSpotLights: number;
}

export type RawShaderImporter = () => Promise<{ readonly default: string }>;
type BackendScope = ShaderSourceFileDescriptor["scope"];
type ShaderKey = `${BackendScope}.${string}`;

/** @internal Original shader file used by backend loaders and program slots. */
export interface ShaderFile<K extends ShaderKey = ShaderKey> {
	readonly key: K;
	readonly path: string;
	readonly sourceKind: ShaderModuleSourceArtifact["sourceKind"];
	readonly load: RawShaderImporter;
	readonly assetId: string;
}

interface SyncShaderFile<K extends ShaderKey = ShaderKey> extends ShaderFile<K> {
	readonly sync: (path: string) => string;
}

type GpuShaderManifest = ShaderCompositionManifest & { readonly backend: BackendScope };

interface ShaderComposition<
	M extends GpuShaderManifest = GpuShaderManifest,
	K extends keyof M["sources"] & ShaderKey = keyof M["sources"] & ShaderKey,
> {
	readonly key: K;
	readonly composition: M;
	readonly assets: Readonly<Record<string, RawShaderImporter>>;
}

export type ShaderDefinition = ShaderFile | ShaderComposition;

/** @internal References an original shader file for loading and prepared access. */
export function shaderFile<const K extends ShaderKey>(
	key: K, path: string, load: RawShaderImporter,
	sourceKind: ShaderFile["sourceKind"] = "unknown", assetId = key.slice(key.indexOf(".") + 1),
): ShaderFile<K> {
	return { key, path, sourceKind, load, assetId };
}

/** @internal References a shader whose runtime reader is available on first use. */
export function syncShaderFile<const K extends ShaderKey>(
	key: K, path: string, sync: SyncShaderFile["sync"],
): SyncShaderFile<K> {
	return { ...shaderFile(key, path, async () => ({ default: sync(path) })), sync };
}

/** @internal Binds an authored composition to the original files it can load. */
export function shaderComposition<
	const M extends GpuShaderManifest, const K extends keyof M["sources"] & ShaderKey,
>(
	composition: M, key: K, assets: Readonly<Partial<Record<keyof M["assets"], RawShaderImporter>>>,
): ShaderComposition<M, K> {
	return { key, composition, assets };
}

type CompositionSource<D> = D extends {
	readonly key: infer Key;
	readonly composition: { readonly sources: infer Sources };
} ? Key extends keyof Sources ? Sources[Key] : never : never;

export type ShaderSourceParams<D extends ShaderDefinition> =
	D extends ShaderComposition ?
		ShaderManifestSourceParams<Extract<CompositionSource<D>, ShaderManifestSource>> : undefined;
export type ShaderSourceResult<D extends ShaderDefinition> =
	D extends ShaderFile ? ShaderModuleSourceArtifact :
		Extract<ShaderSourceArtifact, { kind: CompositionSource<D>["kind"] }>;

export interface ShaderSourceRequest<D extends ShaderDefinition = ShaderDefinition> {
	readonly source: D;
	readonly params?: NoInfer<ShaderSourceParams<D>>;
}

function backendOf(key: ShaderKey): BackendScope {
	return key.startsWith("webgl.") ? "webgl" : "webgpu";
}

function describeFile(source: ShaderFile): ShaderSourceFileDescriptor {
	return { scope: backendOf(source.key), key: source.assetId, path: source.path };
}

function moduleArtifact(
	file: ShaderFile, source: ShaderModuleSourceArtifact["source"],
): ShaderModuleSourceArtifact {
	return {
		kind: "module", key: file.key, identity: file.key,
		language: backendOf(file.key) === "webgl" ? "glsl" : "wgsl",
		sourceKind: file.sourceKind, source,
	};
}

function resolveRequest(source: ShaderDefinition, params: unknown) {
	if ("path" in source) return { identity: source.key, parameters: undefined };
	validateShaderCompositionManifest(source.composition);
	if (!Object.hasOwn(source.composition.sources, source.key)) {
		throw new Error(`Unsupported ShaderSource key "${source.key}".`);
	}
	return resolveShaderSourceRequest(source.key, source.composition.sources[source.key], params);
}

export interface ShaderSourceCacheBucketStats {
	hits: number;
	misses: number;
	size: number;
}
export interface ShaderSourceCacheStats {
	rawFiles: ShaderSourceCacheBucketStats;
	fileComposites: ShaderSourceCacheBucketStats;
	results: ShaderSourceCacheBucketStats;
	prepared: ShaderSourceCacheBucketStats;
	inFlight: number;
}
export interface ShaderSourceFileDescriptor {
	scope: "webgpu" | "webgl";
	key: string;
	path: string;
	segmentKind?: ShaderSourceSegmentKind;
}
export type ShaderSourceLoader = (descriptor: ShaderSourceFileDescriptor) => Promise<string>;
export type ShaderSourceSyncLoader = (descriptor: ShaderSourceFileDescriptor) => string | undefined;
export interface ShaderSourceConfiguration {
	loader?: ShaderSourceLoader;
	syncLoader?: ShaderSourceSyncLoader;
	preferCustomLoader?: boolean;
}
interface MutableCacheBucketStats { hits: number; misses: number }
const emptyCacheStats = (): MutableCacheBucketStats => ({ hits: 0, misses: 0 });

interface CachedShaderResult {
	readonly key: string;
	readonly definition: ShaderDefinition;
	readonly promise: Promise<ShaderSourceArtifact>;
}

function matchesDefinition(cached: CachedShaderResult, definition: ShaderDefinition, key: string) {
	if (cached.key !== key) return false;
	const previous = cached.definition;
	if (previous === definition) return true;
	if ("path" in previous) {
		// loadFile creates a fresh import callback for the same declared file at each call site.
		return "path" in definition && previous.path === definition.path &&
			previous.assetId === definition.assetId && previous.sourceKind === definition.sourceKind;
	}
	// Entries in one manifest bind their own imports for the same declared asset paths.
	return "composition" in definition && previous.composition === definition.composition;
}

class ShaderSourceCache {
	private _rawFileCache = new Map<string, Promise<string>>();
	private _fileCompositeCache = new Map<string, Promise<ReturnType<typeof createInlineCompositeShaderSource>>>();
	private _resultCache = new Map<string, CachedShaderResult>();
	private _preparedCache = new Map<string, ShaderSourceArtifact>();
	private _inFlightResults = new Set<Promise<ShaderSourceArtifact>>();
	private _rawFileStats = emptyCacheStats();
	private _fileCompositeStats = emptyCacheStats();
	private _resultStats = emptyCacheStats();
	private _preparedStats = emptyCacheStats();

	constructor(private readonly _configuration: ShaderSourceConfiguration) {}

	public async load(definition: ShaderDefinition, params: unknown): Promise<ShaderSourceArtifact> {
		const resolved = resolveRequest(definition, params);
		const prepared = this._getPrepared(definition, resolved.identity);
		if (prepared) {
			this._preparedStats.hits++;
			return cloneShaderSourceArtifact(prepared);
		}
		this._preparedStats.misses++;
		const result = this._getArtifactPromise(definition, definition.key, resolved);
		const artifact = await result;
		if (this._resultCache.get(resolved.identity)?.promise === result) {
			this._preparedCache.set(resolved.identity, artifact);
		}
		return cloneShaderSourceArtifact(this._preparedCache.get(resolved.identity) ?? artifact);
	}

	public getSync(definition: SyncShaderFile): ShaderModuleSourceArtifact {
		const resolved = resolveRequest(definition, undefined);
		const prepared = this._getPrepared(definition, resolved.identity);
		if (prepared?.kind === "module") {
			this._preparedStats.hits++;
			return cloneShaderSourceArtifact(prepared);
		}
		this._preparedStats.misses++;
		this._resultStats.misses++;
		const file = describeFile(definition);
		const source = createInlineCompositeShaderSource(
			this._loadFileRawSync(file, definition), file.path, "source",
		);
		const artifact = moduleArtifact(definition, source);
		this._resultCache.set(resolved.identity, {
			key: definition.key, definition, promise: Promise.resolve(artifact),
		});
		this._preparedCache.set(resolved.identity, artifact);
		return cloneShaderSourceArtifact(artifact);
	}

	/** Returns a cloned prepared artifact or throws when it was not prepared. */
	public get(definition: ShaderDefinition, params: unknown): ShaderSourceArtifact {
		const resolved = resolveRequest(definition, params);
		const prepared = this._getPrepared(definition, resolved.identity);
		if (!prepared) {
			this._preparedStats.misses++;
			throw new Error(`Shader source "${resolved.identity}" is not prepared. Call ShaderSource.prepare()/prepareMany() before get().`);
		}
		this._preparedStats.hits++;
		return cloneShaderSourceArtifact(prepared);
	}
	public hasIdentity(definition: ShaderDefinition, identity: string): boolean {
		const cached = this._resultCache.get(identity);
		return Boolean(cached && matchesDefinition(cached, definition, definition.key) &&
			this._preparedCache.has(identity));
	}

	public resetStats(): void {
		this._rawFileStats = emptyCacheStats();
		this._fileCompositeStats = emptyCacheStats();
		this._resultStats = emptyCacheStats();
		this._preparedStats = emptyCacheStats();
	}

	/** Returns source-loader and artifact-cache diagnostics. */
	public getCacheStats(): ShaderSourceCacheStats {
		return {
			rawFiles: { ...this._rawFileStats, size: this._rawFileCache.size },
			fileComposites: { ...this._fileCompositeStats, size: this._fileCompositeCache.size },
			results: { ...this._resultStats, size: this._resultCache.size },
			prepared: { ...this._preparedStats, size: this._preparedCache.size },
			inFlight: this._inFlightResults.size,
		};
	}

	private _getResult(definition: ShaderDefinition, identity: string, key: string = definition.key) {
		const cached = this._resultCache.get(identity);
		if (cached && !matchesDefinition(cached, definition, key)) {
			throw new Error(`Conflicting shader definitions for identity "${identity}".`);
		}
		return cached;
	}

	private _getPrepared(definition: ShaderDefinition, identity: string) {
		this._getResult(definition, identity);
		return this._preparedCache.get(identity);
	}

	private _getArtifactPromise(
		definition: ShaderDefinition,
		key: string,
		resolved: ReturnType<typeof resolveShaderSourceRequest>,
	): Promise<ShaderSourceArtifact> {
		const cached = this._getResult(definition, resolved.identity, key);
		if (cached) { this._resultStats.hits++; return cached.promise; }
		this._resultStats.misses++;
		// Reserve the identity before a custom loader can re-enter the cache.
		const build = Promise.resolve().then(() => "path" in definition ?
			this._loadFileComposite(describeFile(definition), definition.load)
				.then((source) => moduleArtifact(definition, source))
		:	this._buildComposition(definition, key, resolved));
		const result = build.catch((error) => {
			if (this._resultCache.get(resolved.identity)?.promise === result) {
				this._resultCache.delete(resolved.identity);
			}
			throw error;
		}).finally(() => this._inFlightResults.delete(result));
		this._inFlightResults.add(result);
		this._resultCache.set(resolved.identity, { key, definition, promise: result });
		return result;
	}
	private _buildComposition(
		definition: ShaderComposition, key: string,
		resolved: ReturnType<typeof resolveShaderSourceRequest>,
	): Promise<ShaderSourceArtifact> {
		return buildShaderSourceArtifact(definition.composition, key, resolved, {
			loadAsset: (owner, assetId) => {
				const asset = owner.assets[assetId];
				return this._loadFileComposite({
					scope: definition.composition.backend, key: assetId,
					path: asset.path, segmentKind: asset.segmentKind,
				}, definition.assets[assetId]);
			},
			loadSource: (owner, sourceKey) => {
				const nested = resolveShaderSourceRequest(sourceKey, owner.sources[sourceKey], undefined);
				return this._getArtifactPromise(definition, sourceKey, nested);
			},
		});
	}

	private _loadFileRaw(descriptor: ShaderSourceFileDescriptor, browser: RawShaderImporter): Promise<string> {
		const cacheKey = this._buildFileCacheKey(descriptor);
		const cached = this._rawFileCache.get(cacheKey);
		if (cached) { this._rawFileStats.hits++; return cached; }
		this._rawFileStats.misses++;
		const source = this._readShaderSourceFile(descriptor, browser).catch((error) => {
			if (this._rawFileCache.get(cacheKey) === source) this._rawFileCache.delete(cacheKey);
			throw error;
		});
		this._rawFileCache.set(cacheKey, source);
		return source;
	}
	private _loadFileRawSync(
		descriptor: ShaderSourceFileDescriptor, definition: SyncShaderFile,
	): string {
		const cacheKey = this._buildFileCacheKey(descriptor);
		if (this._rawFileCache.has(cacheKey)) this._rawFileStats.hits++; else this._rawFileStats.misses++;
		const source = this._readShaderSourceFileSync(descriptor, definition.sync);
		// A custom sync loader may have claimed the same identity while reading the file.
		this._getResult(definition, definition.key);
		this._rawFileCache.set(cacheKey, Promise.resolve(source));
		return source;
	}
	private _loadFileComposite(descriptor: ShaderSourceFileDescriptor, browser: RawShaderImporter) {
		const cacheKey = this._buildFileCacheKey(descriptor);
		const cached = this._fileCompositeCache.get(cacheKey);
		if (cached) { this._fileCompositeStats.hits++; return cached; }
		this._fileCompositeStats.misses++;
		const composite = this._loadFileRaw(descriptor, browser).then((code) => createInlineCompositeShaderSource(code, descriptor.path, descriptor.segmentKind ?? "source")).catch((error) => {
			if (this._fileCompositeCache.get(cacheKey) === composite) {
				this._fileCompositeCache.delete(cacheKey);
			}
			throw error;
		});
		this._fileCompositeCache.set(cacheKey, composite);
		return composite;
	}
	private async _readShaderSourceFile(descriptor: ShaderSourceFileDescriptor, browser: RawShaderImporter): Promise<string> {
		const custom = this._configuration.loader;
		if (custom) {
			try { return await custom({ ...descriptor }); }
			catch (error) { if (this._configuration.preferCustomLoader) throw error; }
		}
		if (Platform.isNodeRuntime()) return this._readShaderSourceFileFromNode(descriptor);
		if (!browser) throw new Error(`No shader import for "${descriptor.path}".`);
		return (await browser()).default;
	}
	private async _readShaderSourceFileFromNode(descriptor: ShaderSourceFileDescriptor): Promise<string> {
		const importer = new Function("specifier", "return import(specifier);") as (specifier: string) => Promise<NodeFsModule>;
		const fs = await importer("node:fs/promises");
		return fs.readFile(new URL(descriptor.path, import.meta.url), "utf8");
	}
	private _readShaderSourceFileSync(
		descriptor: ShaderSourceFileDescriptor, read: SyncShaderFile["sync"],
	): string {
		const custom = this._configuration.syncLoader;
		if (custom) {
			const result = custom({ ...descriptor });
			if (result !== undefined) return result;
			if (this._configuration.preferCustomLoader) throw new Error(`Custom sync shader loader did not provide "${descriptor.path}".`);
		}
		if (this._configuration.preferCustomLoader && this._configuration.loader) {
			throw new Error(
				`ShaderSource.getSync("${descriptor.key}") requires a syncLoader when preferCustomLoader is true.`,
			);
		}
		return read(descriptor.path);
	}
	private _buildFileCacheKey(descriptor: ShaderSourceFileDescriptor): string {
		return JSON.stringify([descriptor.scope, descriptor.key, descriptor.path, descriptor.segmentKind]);
	}
}

function createCaches(configuration: ShaderSourceConfiguration) {
	return {
		webgl: new ShaderSourceCache(configuration),
		webgpu: new ShaderSourceCache(configuration),
	};
}

/** Loads, composes, and caches the shader definitions supplied by consumers. */
export class ShaderSource {
	private static _configuration: ShaderSourceConfiguration = {};
	private static _caches = /* @__PURE__ */ createCaches({});

	/** Configures source-loader overrides and clears all source caches. */
	public static configure(configuration: ShaderSourceConfiguration): void {
		this._configuration = { ...configuration };
		this.clearCache();
	}

	/** Restores the default file loaders and clears all source caches. */
	public static resetConfiguration(): void {
		this.configure({});
	}

	/** Loads and prepares a cloned artifact for a file or composition. */
	public static async load<D extends ShaderDefinition>(
		definition: D, params?: NoInfer<ShaderSourceParams<D>>,
	): Promise<ShaderSourceResult<D>> {
		return await this._caches[backendOf(definition.key)].load(definition, params) as
			ShaderSourceResult<D>;
	}

	/** Loads a shader directly from its original file import. */
	public static loadFile(
		importer: RawShaderImporter, key: ShaderKey, path: string,
		sourceKind?: ShaderFile["sourceKind"], assetId?: string,
	): Promise<ShaderModuleSourceArtifact> {
		return this.load(shaderFile(key, path, importer, sourceKind, assetId));
	}

	/** Prepares an artifact for subsequent synchronous access with get(). */
	public static async prepare<D extends ShaderDefinition>(
		definition: D, params?: NoInfer<ShaderSourceParams<D>>,
	): Promise<void> {
		await this.load(definition, params);
	}

	/** Prepares a group of sources concurrently. */
	public static async prepareMany<const D extends readonly ShaderDefinition[]>(
		requests: { [K in keyof D]: ShaderSourceRequest<D[K]> },
	): Promise<void> {
		const caches = this._caches;
		await Promise.all(requests.map(({ source, params }) =>
			caches[backendOf(source.key)].load(source, params),
		));
	}

	/** Returns a clone of the prepared artifact and throws if it is unavailable. */
	public static get<D extends ShaderDefinition>(
		definition: D, params?: NoInfer<ShaderSourceParams<D>>,
	): ShaderSourceResult<D> {
		return this._caches[backendOf(definition.key)].get(definition, params) as
			ShaderSourceResult<D>;
	}

	/** Loads an approved synchronous shader and adds it to the prepared cache. */
	public static getSync(definition: SyncShaderFile): ShaderModuleSourceArtifact {
		if (typeof definition.sync !== "function") {
			throw new Error(`Shader source "${definition.key}" is not approved for sync loading.`);
		}
		return this._caches[backendOf(definition.key)].getSync(definition);
	}

	/** Checks whether the exact variant is prepared. */
	public static has<D extends ShaderDefinition>(
		definition: D, params?: NoInfer<ShaderSourceParams<D>>,
	): boolean {
		return this.hasIdentity(definition, this.getIdentity(definition, params));
	}

	/** @internal Backend shader cache lookup for a retained identity. Use has() for variants. */
	public static hasIdentity(definition: ShaderDefinition, identity: string): boolean {
		return this._caches[backendOf(definition.key)].hasIdentity(definition, identity);
	}

	/** Resolves the canonical cache identity for a definition and variant. */
	public static getIdentity<D extends ShaderDefinition>(
		definition: D, params?: NoInfer<ShaderSourceParams<D>>,
	): string {
		return resolveRequest(definition, params).identity;
	}

	/** Clears all caches or the cache for a single backend. */
	public static clearCache(scope: BackendScope | "all" = "all"): void {
		if (scope === "all") {
			this._caches = createCaches(this._configuration);
			return;
		}
		const remainingScope = scope === "webgl" ? "webgpu" : "webgl";
		this._caches[remainingScope].resetStats();
		this._caches = { ...this._caches, [scope]: new ShaderSourceCache(this._configuration) };
	}

	/** Returns aggregate source and artifact cache counters. */
	public static getCacheStats(): ShaderSourceCacheStats {
		const webgl = this._caches.webgl.getCacheStats();
		const webgpu = this._caches.webgpu.getCacheStats();
		const combine = (key: Exclude<keyof ShaderSourceCacheStats, "inFlight">) => ({
			hits: webgl[key].hits + webgpu[key].hits,
			misses: webgl[key].misses + webgpu[key].misses,
			size: webgl[key].size + webgpu[key].size,
		});
		return {
			rawFiles: combine("rawFiles"),
			fileComposites: combine("fileComposites"),
			results: combine("results"),
			prepared: combine("prepared"),
			inFlight: webgl.inFlight + webgpu.inFlight,
		};
	}
}
