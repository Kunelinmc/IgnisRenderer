import type { PBRMaterialEffects } from "../../materials/PBRMaterial";

/**
 * @internal WebGL built-in scene shader output target encoded into source and
 * program cache keys.
 */
export type WebGLSceneOutputMode = "single" | "mrt";

/**
 * @internal WebGL built-in material branch encoded into scene shader variants.
 * `full` preserves the legacy unpruned scene source for compatibility callers.
 */
export type WebGLSceneMaterialModel =
	| "unlit"
	| "flat"
	| "phong"
	| "pbr"
	| "full";
export type WebGLSceneSkinProfile = "static" | "skin4" | "skin8";

/**
 * @internal Scene-wide feature bits that select WebGL built-in GLSL parts.
 */
export interface WebGLSceneFeatureVariant {
	shadows: boolean;
	shadowTransmittance: boolean;
	clusteredLighting: boolean;
	sh: boolean;
	localLightProbes: boolean;
	reflectionProbes: boolean;
	environmentSpecular: boolean;
}

/**
 * @internal Built-in material feature bits that prune WebGL scene shader code.
 */
export interface WebGLSceneMaterialVariant extends PBRMaterialEffects {
	model: WebGLSceneMaterialModel;
	baseMap: boolean;
	metallicRoughnessMap: boolean;
	specularMap: boolean;
	specularColorMap: boolean;
	normalMap: boolean;
	emissiveMap: boolean;
	occlusionMap: boolean;
	clearcoatMap: boolean;
	clearcoatRoughnessMap: boolean;
	clearcoatNormalMap: boolean;
	sheenColorMap: boolean;
	sheenRoughnessMap: boolean;
	iridescenceMap: boolean;
	iridescenceThicknessMap: boolean;
	anisotropyMap: boolean;
	transmissionMap: boolean;
	thicknessMap: boolean;
	alphaMask: boolean;
}

/**
 * @internal Complete WebGL built-in scene shader variant descriptor.
 */
export interface WebGLSceneVariantDescriptor {
	output: WebGLSceneOutputMode;
	materialGBuffer: boolean;
	oit: boolean;
	scene: WebGLSceneFeatureVariant;
	material: WebGLSceneMaterialVariant;
	skinProfile: WebGLSceneSkinProfile;
	morphSemanticMask: number;
}

/**
 * @internal Limited WebGL built-in depth pre-pass variant descriptor.
 */
export interface WebGLSceneDepthVariantDescriptor {
	alphaMask: boolean;
	baseMap: boolean;
	skinProfile: WebGLSceneSkinProfile;
	morphPosition: boolean;
}

export const WEBGL_FULL_SCENE_VARIANT: WebGLSceneVariantDescriptor = {
	output: "mrt",
	materialGBuffer: false,
	oit: true,
	scene: {
		shadows: true,
		shadowTransmittance: true,
		clusteredLighting: true,
		sh: true,
		localLightProbes: true,
		reflectionProbes: true,
		environmentSpecular: true,
	},
	material: {
		model: "full",
		baseMap: true,
		metallicRoughnessMap: true,
		specular: true,
		specularMap: true,
		specularColorMap: true,
		normalMap: true,
		emissiveMap: true,
		occlusionMap: true,
		clearcoat: true,
		clearcoatMap: true,
		clearcoatRoughnessMap: true,
		clearcoatNormalMap: true,
		sheen: true,
		sheenColorMap: true,
		sheenRoughnessMap: true,
		iridescence: true,
		iridescenceMap: true,
		iridescenceThicknessMap: true,
		anisotropy: true,
		anisotropyMap: true,
		transmission: true,
		volume: true,
		transmissionMap: true,
		thicknessMap: true,
		alphaMask: true,
	},
	skinProfile: "skin8",
	morphSemanticMask: 3,
};

export const WEBGL_OPAQUE_DEPTH_VARIANT: WebGLSceneDepthVariantDescriptor = {
	alphaMask: false,
	baseMap: false,
	skinProfile: "static",
	morphPosition: false,
};

export const WEBGL_ALPHA_MAP_DEPTH_VARIANT: WebGLSceneDepthVariantDescriptor = {
	alphaMask: true,
	baseMap: true,
	skinProfile: "static",
	morphPosition: false,
};

// Draw-time variant resolution hands already-normalized descriptors between
// the scene pass and the program repository. Tracking them avoids repeating the
// deep copy (and the key rebuild) for every draw. Only immutable normalized
// snapshots may participate in identity-based reuse.
const normalizedSceneVariants = new WeakSet<object>();
const sceneVariantKeys = new WeakMap<object, string>();
const normalizedDepthVariants = new WeakSet<object>();
const depthVariantKeys = new WeakMap<object, string>();

/**
 * @internal WebGL shader specialization; returns an immutable snapshot,
 * including scene and material flags, without freezing the caller's descriptor.
 */
export function normalizeWebGLSceneVariantDescriptor(
	variant?: WebGLSceneVariantDescriptor
): WebGLSceneVariantDescriptor {
	variant ??= WEBGL_FULL_SCENE_VARIANT;
	if (normalizedSceneVariants.has(variant)) {
		return variant;
	}
	const normalized: WebGLSceneVariantDescriptor = {
		output: variant.output === "single" ? "single" : "mrt",
		materialGBuffer: variant.output !== "single" && variant.materialGBuffer === true,
		oit: variant.oit === true,
		scene: {
			shadows: variant.scene.shadows === true,
			shadowTransmittance: variant.scene.shadowTransmittance === true,
			clusteredLighting: variant.scene.clusteredLighting === true,
			sh: variant.scene.sh === true,
			localLightProbes: variant.scene.localLightProbes === true,
			reflectionProbes: variant.scene.reflectionProbes === true,
			environmentSpecular: variant.scene.environmentSpecular === true,
		},
		material: {
			model: normalizeWebGLSceneMaterialModel(variant.material.model),
			baseMap: variant.material.baseMap === true,
			metallicRoughnessMap:
				variant.material.metallicRoughnessMap === true,
			specular: variant.material.specular !== false,
			specularMap: variant.material.specularMap === true,
			specularColorMap: variant.material.specularColorMap === true,
			normalMap: variant.material.normalMap === true,
			emissiveMap: variant.material.emissiveMap === true,
			occlusionMap: variant.material.occlusionMap === true,
			clearcoat: variant.material.clearcoat === true,
			clearcoatMap: variant.material.clearcoatMap === true,
			clearcoatRoughnessMap:
				variant.material.clearcoatRoughnessMap === true,
			clearcoatNormalMap: variant.material.clearcoatNormalMap === true,
			sheen: variant.material.sheen === true,
			sheenColorMap: variant.material.sheenColorMap === true,
			sheenRoughnessMap: variant.material.sheenRoughnessMap === true,
			iridescence: variant.material.iridescence === true,
			iridescenceMap: variant.material.iridescenceMap === true,
			iridescenceThicknessMap:
				variant.material.iridescenceThicknessMap === true,
			anisotropy: variant.material.anisotropy === true,
			anisotropyMap: variant.material.anisotropyMap === true,
			transmission: variant.material.transmission === true,
			volume: variant.material.volume !== false,
			transmissionMap: variant.material.transmissionMap === true,
			thicknessMap: variant.material.thicknessMap === true,
			alphaMask: variant.material.alphaMask === true,
		},
		skinProfile: normalizeSkinProfile(variant.skinProfile),
		morphSemanticMask: Math.max(0, Math.floor(variant.morphSemanticMask ?? 0)) & 3,
	};
	Object.freeze(normalized.scene);
	Object.freeze(normalized.material);
	Object.freeze(normalized);
	normalizedSceneVariants.add(normalized);
	return normalized;
}

export function getWebGLSceneVariantKey(
	variant?: WebGLSceneVariantDescriptor
): string {
	if (variant) {
		const cached = sceneVariantKeys.get(variant);
		if (cached !== undefined) return cached;
	}
	const normalized = normalizeWebGLSceneVariantDescriptor(variant);
	const scene = normalized.scene;
	const material = normalized.material;
	const key = [
		`out:${normalized.output}`,
		`gbuf:${bit(normalized.materialGBuffer)}`,
		`oit:${bit(normalized.oit)}`,
		`shd:${bit(scene.shadows)}`,
		`shdt:${bit(scene.shadowTransmittance)}`,
		`cl:${bit(scene.clusteredLighting)}`,
		`sh:${bit(scene.sh)}`,
		`lp:${bit(scene.localLightProbes)}`,
		`rp:${bit(scene.reflectionProbes)}`,
		`env:${bit(scene.environmentSpecular)}`,
		`mat:${material.model}`,
		`base:${bit(material.baseMap)}`,
		`mr:${bit(material.metallicRoughnessMap)}`,
		`spec:${bit(material.specular)}`,
		`spm:${bit(material.specularMap)}`,
		`spcm:${bit(material.specularColorMap)}`,
		`norm:${bit(material.normalMap)}`,
		`emis:${bit(material.emissiveMap)}`,
		`occ:${bit(material.occlusionMap)}`,
		`cc:${bit(material.clearcoat)}`,
		`ccm:${bit(material.clearcoatMap)}`,
		`ccrm:${bit(material.clearcoatRoughnessMap)}`,
		`ccnm:${bit(material.clearcoatNormalMap)}`,
		`sheen:${bit(material.sheen)}`,
		`shcm:${bit(material.sheenColorMap)}`,
		`shrm:${bit(material.sheenRoughnessMap)}`,
		`iri:${bit(material.iridescence)}`,
		`irim:${bit(material.iridescenceMap)}`,
		`irit:${bit(material.iridescenceThicknessMap)}`,
		`ani:${bit(material.anisotropy)}`,
		`anim:${bit(material.anisotropyMap)}`,
		`trans:${bit(material.transmission)}`,
		`vol:${bit(material.volume)}`,
		`transm:${bit(material.transmissionMap)}`,
		`thickm:${bit(material.thicknessMap)}`,
		`mask:${bit(material.alphaMask)}`,
		`skin:${normalized.skinProfile}`,
		`morph:${normalized.morphSemanticMask}`,
	].join("|");
	sceneVariantKeys.set(normalized, key);
	return key;
}

export function getWebGLSceneDepthVariantKey(
	variant?: WebGLSceneDepthVariantDescriptor
): string {
	if (variant) {
		const cached = depthVariantKeys.get(variant);
		if (cached !== undefined) return cached;
	}
	const normalized = normalizeWebGLSceneDepthVariantDescriptor(variant);
	const key = [
		`mask:${bit(normalized.alphaMask)}`,
		`base:${bit(normalized.baseMap)}`,
		`skin:${normalized.skinProfile}`,
		`morphp:${bit(normalized.morphPosition)}`,
	].join("|");
	depthVariantKeys.set(normalized, key);
	return key;
}

/**
 * @internal WebGL depth shader specialization; returns an immutable snapshot
 * without freezing the caller's descriptor.
 */
export function normalizeWebGLSceneDepthVariantDescriptor(
	variant?: WebGLSceneDepthVariantDescriptor
): WebGLSceneDepthVariantDescriptor {
	variant ??= WEBGL_ALPHA_MAP_DEPTH_VARIANT;
	if (normalizedDepthVariants.has(variant)) {
		return variant;
	}
	const alphaMask = variant.alphaMask === true;
	const normalized: WebGLSceneDepthVariantDescriptor = {
		alphaMask,
		baseMap: alphaMask && variant.baseMap === true,
		skinProfile: normalizeSkinProfile(variant.skinProfile),
		morphPosition: variant.morphPosition === true,
	};
	Object.freeze(normalized);
	normalizedDepthVariants.add(normalized);
	return normalized;
}

function normalizeSkinProfile(value: WebGLSceneSkinProfile): WebGLSceneSkinProfile {
	return value === "skin4" || value === "skin8" ? value : "static";
}

function normalizeWebGLSceneMaterialModel(
	model: WebGLSceneMaterialModel
): WebGLSceneMaterialModel {
	if (
		model === "unlit" ||
		model === "flat" ||
		model === "phong" ||
		model === "pbr" ||
		model === "full"
	) {
		return model;
	}
	return "pbr";
}

function bit(value: boolean): 0 | 1 {
	return value ? 1 : 0;
}
