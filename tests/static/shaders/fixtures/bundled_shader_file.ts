import { ShaderSource as Files } from "../../../../src/shaders/ShaderSource";

export function loadDenoise() {
	return Files.loadFile(("./webgpu/postprocess/denoise.wgsl" as const));
}

export function callUnrelated(Files: { loadFile(name: string): string }) {
	return Files.loadFile("unrelated.txt");
}
