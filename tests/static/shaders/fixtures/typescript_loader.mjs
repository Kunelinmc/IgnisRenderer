import { existsSync, readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { extname } from "node:path";

const require = createRequire(import.meta.url);
const { transformSync } = createRequire(require.resolve("vite/package.json"))("esbuild");

// Resolve the package's extensionless TypeScript imports. All assets use native Node loading.
export function resolve(specifier, context, nextResolve) {
	if (specifier.startsWith(".") && !extname(specifier)) {
		const file = specifier + ".ts";
		specifier = existsSync(new URL(file, context.parentURL)) ? file : specifier + "/index.ts";
	}
	return nextResolve(specifier, context);
}

export function load(url, context, nextLoad) {
	if (!url.endsWith(".ts")) return nextLoad(url, context);
	const { code } = transformSync(readFileSync(new URL(url), "utf8"), {
		loader: "ts", format: "esm", sourcefile: url,
	});
	return { format: "module", source: code, shortCircuit: true };
}
