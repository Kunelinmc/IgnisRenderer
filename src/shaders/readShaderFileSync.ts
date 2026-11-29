type NodeShaderFs = {
	readFileSync(path: URL, encoding: "utf8"): string;
};

/** @internal Node reader for synchronous shader definitions owned by ShaderSource. */
export default function readShaderFileSync(path: string): string {
	const { process } = globalThis as typeof globalThis & {
		process?: { getBuiltinModule?: (id: string) => unknown };
	};
	const fs = process?.getBuiltinModule?.("fs") as NodeShaderFs | undefined;
	if (!fs) throw new Error("Node fs module is unavailable for sync shader loading.");
	return fs.readFileSync(new URL(path, import.meta.url), "utf8");
}
