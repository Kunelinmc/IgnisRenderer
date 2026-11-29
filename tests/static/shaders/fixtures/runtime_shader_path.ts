import { ShaderSource } from "../../../../src/shaders/ShaderSource";

export function loadShader(path: string) {
	return ShaderSource.loadFile(path);
}
