import assert from "node:assert/strict";
import { PBREvaluator } from "../../../src/shaders/software/PBREvaluator.ts";
import {
	PBRMaterial,
	resolvePBRMaterialFeatures as resolve,
	UVChannel,
} from "../../../src/materials/PBRMaterial.ts";
import { Material, ShadingModel } from "../../../src/materials/Material.ts";
import { Texture } from "../../../src/core/Texture.ts";
import { Vector3 } from "../../../src/maths/Vector3.ts";

function createMockFace() {
	return {
		vertices: [],
		projected: [],
		center: { x: 0, y: 0, z: 0 },
		depthInfo: { min: 0, max: 0, avg: 0 },
	};
}

function createMockInput() {
	return {
		zCam: 1,
		world: { x: 0, y: 0, z: 0 },
		normal: { x: 0, y: 0, z: 1 },
		tangent: { x: 1, y: 0, z: 0, w: 1 },
		u: 0.5,
		v: 0.5,
		u2: 0.5,
		v2: 0.5,
		u3: 0.5,
		v3: 0.5,
		u4: 0.5,
		v4: 0.5,
	};
}

function create1x1Texture(r, g, b, a = 255, colorSpace = "sRGB") {
	const data = new Uint8ClampedArray([r, g, b, a]);
	return new Texture({ data: data, width: 1, height: 1, colorSpace: colorSpace });
}

function assertColorClose(actual, expected, tolerance = 0.001) {
	const dr = Math.abs(actual.r - expected.r);
	const dg = Math.abs(actual.g - expected.g);
	const db = Math.abs(actual.b - expected.b);
	assert.ok(
		dr <= tolerance && dg <= tolerance && db <= tolerance,
		`Color mismatch: got {${actual.r}, ${actual.g}, ${actual.b}}, expected {${expected.r}, ${expected.g}, ${expected.b}}`
	);
}

function assertVectorClose(actual, expected, tolerance = 0.001) {
	const dx = Math.abs(actual.x - expected.x);
	const dy = Math.abs(actual.y - expected.y);
	const dz = Math.abs(actual.z - expected.z);
	assert.ok(
		dx <= tolerance && dy <= tolerance && dz <= tolerance,
		`Vector mismatch: got {${actual.x}, ${actual.y}, ${actual.z}}, expected {${expected.x}, ${expected.y}, ${expected.z}}`
	);
}

function testResolvedFeatures() {
	const texture = create1x1Texture(255, 255, 255, 255, "Linear");
	const material = new PBRMaterial({
		clearcoatMap: texture, sheenColorMap: texture, iridescenceMap: texture,
		anisotropyMap: texture, transmissionMap: texture, specularMap: texture,
	});
	const inactive = resolve(material);
	assert.equal(inactive.clearcoat, false);
	assert.equal(inactive.textures.clearcoatMap, true);
	assert.equal(inactive.activeTextures.clearcoatMap, false);
	for (const name of ["sheen", "iridescence", "anisotropy", "transmission"]) {
		assert.equal(inactive[name], false);
	}
	material.clearcoat = 1;
	material.sheenColorFactor.r = 255;
	material.iridescenceFactor = 1;
	material.anisotropyStrength = 1;
	material.transmissionFactor = 1;
	material.map = texture;
	const active = resolve(material);
	for (const name of ["clearcoat", "sheen", "iridescence", "anisotropy", "transmission"]) {
		assert.equal(active[name], true);
	}
	assert.equal(active.activeTextures.clearcoatMap, true);
	assert.ok(resolve(material) === active, "unchanged semantics must reuse their snapshot");
	assert.throws(() => { active.textures.clearcoatMap = false; }, TypeError);
	assert.equal(active.textures.baseColorMap, true);
	assert.equal(inactive.clearcoat, false, "published snapshots must not change");
	material.specularColor.r = material.specularColor.g = material.specularColor.b = 0;
	assert.equal(resolve(material).activeTextures.specularMap, false);
	material.specularColor.r = 255;
	assert.equal(resolve(material).activeTextures.specularMap, true);
	material.specularFactor = 0;
	assert.equal(resolve(material).specular, true);
	assert.equal(resolve(material).activeTextures.specularMap, false);
	material.clearcoat = -1;
	material.anisotropyStrength = 0.000001;
	assert.equal(resolve(material).clearcoat, false);
	assert.equal(resolve(material).anisotropy, false);
	material.map = null;
	assert.equal(resolve(material).textures.baseColorMap, false);
	material.transmissionFactor = 1;
	material.thicknessMap = texture;
	const thin = resolve(material);
	assert.equal(thin.volume, false);
	assert.equal(thin.textures.thicknessMap, true);
	assert.equal(thin.activeTextures.thicknessMap, false);
	material.thicknessFactor = 0.2;
	const volume = resolve(material);
	assert.equal(volume.volume, true);
	assert.equal(volume.activeTextures.thicknessMap, true);
	material.thicknessFactor = 0.8;
	assert.strictEqual(resolve(material), volume);
	material.transmissionFactor = 0;
	assert.equal(resolve(material).activeTextures.thicknessMap, false);

	const allMaps = new PBRMaterial();
	const mapProperties = [
		"map", "metallicRoughnessMap", "normalMap", "emissiveMap", "occlusionMap",
		"specularMap", "specularColorMap", "clearcoatMap", "clearcoatRoughnessMap",
		"clearcoatNormalMap", "sheenColorMap", "sheenRoughnessMap", "transmissionMap",
		"thicknessMap", "iridescenceMap", "iridescenceThicknessMap", "anisotropyMap",
	];
	for (const property of mapProperties) allMaps[property] = texture;
	assert.ok(Object.values(resolve(allMaps).textures).every(Boolean));
	Object.assign(allMaps, {
		clearcoat: 1, sheenColorFactor: { r: 255, g: 0, b: 0 },
		transmissionFactor: 1, thicknessFactor: 1, iridescenceFactor: 1, anisotropyStrength: 1,
	});
	assert.ok(Object.values(resolve(allMaps).activeTextures).every(Boolean));
	for (const property of mapProperties) allMaps[property] = null;
	assert.ok(Object.values(resolve(allMaps).textures).every(value => !value));
	for (const property of mapProperties) {
		const key = property === "map" ? "baseColorMap" : property;
		const absent = resolve(allMaps);
		allMaps[property] = texture;
		const present = resolve(allMaps);
		assert.notStrictEqual(present, absent, `${property} must refresh presence`);
		assert.equal(present.textures[key], true);
		assert.equal(present.activeTextures[key], true);
		assert.equal(absent.textures[key], false);
		// Texture identity belongs to backend resources, not boolean semantics.
		allMaps[property] = create1x1Texture(0, 0, 0, 255, "Linear");
		assert.strictEqual(resolve(allMaps), present);
		allMaps[property] = null;
		assert.equal(resolve(allMaps).textures[key], false);
	}

	const generic = new Material({ shading: ShadingModel.PBR });
	generic.clearcoatMap = texture;
	generic.specularColorFactor = { r: 0, g: 0, b: 0 };
	generic.specularMap = texture;
	assert.equal(resolve(generic).clearcoat, false);
	assert.equal(resolve(generic).specular, true);
	assert.equal(resolve(generic).activeTextures.specularMap, false);
}

function testAlbedoMap() {
	console.log("Testing Albedo Map...");
	const material = new PBRMaterial({
		albedo: { r: 255, g: 255, b: 255 },
	});
	// Red texture
	material.map = create1x1Texture(255, 0, 0, 255);

	const evaluator = new PBREvaluator(material);
	const face = createMockFace();
	const input = createMockInput();

	const surface = evaluator.evaluate(input, face);
	assert.ok(surface);
	assertColorClose(surface.albedo, { r: 255, g: 0, b: 0 });
	assert.equal(surface.opacity, 1);
}

function testMetallicRoughnessMap() {
	console.log("Testing Metallic-Roughness Map...");
	const material = new PBRMaterial({
		roughness: 1.0,
		metalness: 1.0,
	});
	// In glTF, B channel is metalness, G channel is roughness
	// Let's set Roughness to 0.5 (127 or 128) and Metallic to 0.25 (64)
	material.metallicRoughnessMap = create1x1Texture(0, 128, 64, 255);

	const evaluator = new PBREvaluator(material);
	const face = createMockFace();
	const input = createMockInput();

	const surface = evaluator.evaluate(input, face);
	assert.ok(surface);
	// Roughness: 1.0 * (128 / 255) = 0.5019...
	assert.ok(Math.abs(surface.roughness - 128 / 255) < 0.001);
	// Metalness: 1.0 * (64 / 255) = 0.2509...
	assert.ok(Math.abs(surface.metalness - 64 / 255) < 0.001);
}

function testEmissiveMap() {
	console.log("Testing Emissive Map...");
	const material = new PBRMaterial({
		emissive: { r: 255, g: 255, b: 255 },
	});
	// Green emissive texture
	material.emissiveMap = create1x1Texture(0, 255, 0, 255);

	const evaluator = new PBREvaluator(material);
	const face = createMockFace();
	const input = createMockInput();

	const surface = evaluator.evaluate(input, face);
	assert.ok(surface);
	assertColorClose(surface.emissive, { r: 0, g: 255, b: 0 });
}

function testEmissiveFactorUsesLinear255Semantics() {
	console.log("Testing Emissive Factor linear 0..255 semantics...");
	const material = new PBRMaterial({
		emissive: { r: 128, g: 64, b: 32 },
	});

	const evaluator = new PBREvaluator(material);
	const face = createMockFace();
	const input = createMockInput();

	const surface = evaluator.evaluate(input, face);
	assert.ok(surface);

	assertColorClose(surface.emissive, { r: 128, g: 64, b: 32 });
}

function testOcclusionMap() {
	console.log("Testing Occlusion Map...");
	const material = new PBRMaterial();
	// R channel is occlusion
	material.occlusionMap = create1x1Texture(128, 0, 0, 255);

	const evaluator = new PBREvaluator(material);
	const face = createMockFace();
	const input = createMockInput();

	const surface = evaluator.evaluate(input, face);
	assert.ok(surface);
	// Occlusion: 128 / 255 = 0.5019...
	assert.ok(Math.abs(surface.occlusion - 128 / 255) < 0.001);
}

function testNormalMap() {
	console.log("Testing Normal Map...");
	const material = new PBRMaterial();
	// Normal vector pointing in +X direction in tangent space:
	// mapped to RGB: (1, 0, 0) -> (255, 128, 128)
	material.normalMap = create1x1Texture(255, 128, 128, 255);

	const evaluator = new PBREvaluator(material);
	const face = createMockFace();
	const input = createMockInput();
	// N is (0, 0, 1), T is (1, 0, 0), B should be (0, 1, 0)
	input.normal = { x: 0, y: 0, z: 1 };
	input.tangent = { x: 1, y: 0, z: 0, w: 1 };

	const surface = evaluator.evaluate(input, face);
	assert.ok(surface);

	// The sampled Normal map is (255, 128, 128)
	// Extracted vector:
	// X: (255/255)*2 - 1 = 1.0
	// Y: (128/255)*2 - 1 = 0.00392 (roughly 0)
	// Z: (128/255)*2 - 1 = 0.00392 (roughly 0)
	// Let's precisely calculate expected Y and Z
	const expectedY = (128 / 255) * 2 - 1;
	const expectedZ = (128 / 255) * 2 - 1;

	// Because N=(0,0,1) and T=(1,0,0) and w=1
	// B = Cross(N, T) * w = (0,1,0)
	// NewNormal = T*x + B*y + N*z = (1*1, 1*expectedY, 1*expectedZ) -> Normalized
	const expectedVec = {
		x: 1,
		y: expectedY,
		z: expectedZ,
	};
	Vector3.normalizeInPlace(expectedVec);

	assertVectorClose(surface.normal, expectedVec);
}

function testNormalMapHandedness() {
	console.log("Testing Normal Map Handedness (w = -1)...");
	const material = new PBRMaterial();
	// Normal vector pointing in +Y direction in tangent space:
	// mapped to RGB: (0, 1, 0) -> (128, 255, 128)
	material.normalMap = create1x1Texture(128, 255, 128, 255);

	const evaluator = new PBREvaluator(material);
	const face = createMockFace();
	const input = createMockInput();

	input.normal = { x: 0, y: 0, z: 1 };
	// Set handedness w = -1
	input.tangent = { x: 1, y: 0, z: 0, w: -1 };

	const surface = evaluator.evaluate(input, face);
	assert.ok(surface);

	const expectedX = (128 / 255) * 2 - 1;
	const expectedY = (255 / 255) * 2 - 1;
	const expectedZ = (128 / 255) * 2 - 1;

	// B = Cross(N, T) * w = Cross((0,0,1), (1,0,0)) * -1 = (0,1,0) * -1 = (0,-1,0)
	// NewNormal = T*expectedX + B*expectedY + N*expectedZ
	// T=(1,0,0), B=(0,-1,0), N=(0,0,1)
	const expectedVec = {
		x: 1 * expectedX,
		y: -1 * expectedY,
		z: 1 * expectedZ,
	};
	Vector3.normalizeInPlace(expectedVec);

	assertVectorClose(surface.normal, expectedVec);
}

function testClearcoatNormalMapMatchesBaseNormalMap() {
	console.log("Testing Clearcoat Normal Map parity with base normal map...");
	const material = new PBRMaterial({
		clearcoat: 1.0,
		normalScale: 0.72,
		clearcoatNormalScale: 0.72,
	});
	const normalMap = create1x1Texture(224, 40, 196, 255, "Linear");
	material.normalMap = normalMap;
	material.clearcoatNormalMap = normalMap;

	const evaluator = new PBREvaluator(material);
	const face = createMockFace();
	const input = createMockInput();
	input.normal = { x: 0.25, y: 0.5, z: 0.83 };
	Vector3.normalizeInPlace(input.normal);
	input.tangent = { x: 0.91, y: 0.34, z: 0.12, w: -1 };

	const surface = evaluator.evaluate(input, face);
	assert.ok(surface);
	assertVectorClose(surface.clearcoatNormal, surface.normal);
}

function testLegacyF0Compatibility() {
	console.log("Testing legacy f0 parameter compatibility...");
	const material = new PBRMaterial({
		f0: { r: 0, g: 0, b: 0 },
	});

	assert.ok(
		Math.abs(material.reflectance - 0.5) < 1e-6,
		"Legacy f0 should map to dielectric baseline reflectance"
	);
}

function testSheenRoughnessMapUsesNormalizedAlpha() {
	console.log("Testing Sheen Roughness map alpha normalization...");
	const material = new PBRMaterial({
		sheenRoughnessFactor: 1.0,
	});
	material.sheenRoughnessMap = create1x1Texture(0, 0, 0, 128, "Linear");

	const evaluator = new PBREvaluator(material);
	const face = createMockFace();
	const input = createMockInput();

	const surface = evaluator.evaluate(input, face);
	assert.ok(surface);
	assert.ok(
		Math.abs(surface.sheenRoughness - 128 / 255) < 0.001,
		`Expected sheen roughness near ${128 / 255}, got ${surface.sheenRoughness}`
	);
}

function testAnisotropyMapUsesBlueStrengthAndRotatesDirection() {
	console.log("Testing Anisotropy map strength and rotation...");
	const material = new PBRMaterial({
		anisotropyStrength: 0.8,
		anisotropyRotation: Math.PI / 2,
	});
	material.anisotropyMap = create1x1Texture(255, 128, 64, 255, "Linear");

	const evaluator = new PBREvaluator(material);
	const face = createMockFace();
	const input = createMockInput();

	const surface = evaluator.evaluate(input, face);
	assert.ok(surface);
	assert.ok(
		Math.abs(surface.anisotropyStrength - 0.8 * (64 / 255)) < 0.001,
		`Expected anisotropy strength near ${0.8 * (64 / 255)}, got ${surface.anisotropyStrength}`
	);
	assert.ok(
		Math.abs(surface.anisotropyTangent.x) < 0.01 &&
			surface.anisotropyTangent.y > 0.99,
		`Expected rotated anisotropy tangent near +Y, got {${surface.anisotropyTangent.x}, ${surface.anisotropyTangent.y}, ${surface.anisotropyTangent.z}}`
	);
}

function testUV2ChannelUsesThirdUVSet() {
	console.log("Testing UVChannel.UV2 uses third UV set...");
	const material = new PBRMaterial({
		albedo: { r: 255, g: 255, b: 255 },
		albedoMapUV: UVChannel.UV2,
	});
	material.map = new Texture({
		data: new Uint8ClampedArray([
			255,
			0,
			0,
			255,
			0,
			255,
			0,
			255,
		]),
		width: 2,
		height: 1,
	});

	const evaluator = new PBREvaluator(material);
	const face = createMockFace();
	const input = createMockInput();
	input.u = 0;
	input.v = 0;
	input.u2 = 0;
	input.v2 = 0;
	input.u3 = 0.75;
	input.v3 = 0;

	const surface = evaluator.evaluate(input, face);
	assert.ok(surface);
	assertColorClose(surface.albedo, { r: 0, g: 255, b: 0 });
}

function testUV3ChannelUsesFourthUVSet() {
	console.log("Testing UVChannel.UV3 uses fourth UV set...");
	const material = new PBRMaterial({
		albedo: { r: 255, g: 255, b: 255 },
		albedoMapUV: UVChannel.UV3,
	});
	material.map = new Texture({
		data: new Uint8ClampedArray([
			255,
			0,
			0,
			255,
			0,
			255,
			0,
			255,
		]),
		width: 2,
		height: 1,
	});

	const evaluator = new PBREvaluator(material);
	const face = createMockFace();
	const input = createMockInput();
	input.u = 0;
	input.v = 0;
	input.u2 = 0;
	input.v2 = 0;
	input.u3 = 0;
	input.v3 = 0;
	input.u4 = 0.75;
	input.v4 = 0;

	const surface = evaluator.evaluate(input, face);
	assert.ok(surface);
	assertColorClose(surface.albedo, { r: 0, g: 255, b: 0 });
}

function run() {
	try {
		console.log("Starting PBR Texture Maps Tests...");
		testResolvedFeatures();
		testAlbedoMap();
		testMetallicRoughnessMap();
		testEmissiveMap();
		testEmissiveFactorUsesLinear255Semantics();
		testOcclusionMap();
		testNormalMap();
		testNormalMapHandedness();
		testClearcoatNormalMapMatchesBaseNormalMap();
		testLegacyF0Compatibility();
		testSheenRoughnessMapUsesNormalizedAlpha();
		testAnisotropyMapUsesBlueStrengthAndRotatesDirection();
		testUV2ChannelUsesThirdUVSet();
		testUV3ChannelUsesFourthUVSet();
		console.log("✅ All PBR texture tests passed!");
	} catch (e) {
		console.error("❌ Test Failed:");
		console.error(e);
		process.exit(1);
	}
}

run();
