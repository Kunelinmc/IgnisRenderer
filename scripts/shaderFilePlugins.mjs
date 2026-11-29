import { readFile } from "node:fs/promises";
import { SourceMap } from "node:module";
import { dirname, extname, isAbsolute, relative, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const shaderRoot = fileURLToPath(new URL("../src/shaders/", import.meta.url));
const moduleExtension = /\.[cm]?[jt]sx?$/;

const shaderEntries = new Set([resolve(shaderRoot, "ShaderSource"), resolve(shaderRoot, "index")]);

async function transformCalls(source, id, transpile, parse, resolveImport) {
	// Analyze JS with resolved binding names, then edit the original TS/JS so the
	// bundler's normal JSX, decorator and class-field settings still take effect.
	const loader = extname(id).slice(1).replace(/^[cm]/, "");
	const { code, map } = await transpile(source, {
		loader, format: "esm", target: "esnext", sourcefile: id, sourcemap: "external",
	});
	const ast = parse(code);
	const bindings = new Set();
	for (const item of ast.body) {
		if (item.type !== "ImportDeclaration") continue;
		for (const specifier of item.specifiers) {
			if (specifier.imported?.name !== "ShaderSource") continue;
			const target = await resolveImport(item.source.value);
			if (target && shaderEntries.has(resolve(target.replace(moduleExtension, "")))) {
				bindings.add(specifier.local.name);
			}
		}
	}
	if (!bindings.size) return null;

	const positions = new SourceMap(typeof map === "string" ? JSON.parse(map) : map);
	const lineStarts = [0, ...Array.from(source.matchAll(/\n/g), (m) => m.index + 1)];
	function literalRange(argument) {
		const prefix = code.slice(0, argument.start).split("\n");
		const { originalLine, originalColumn } = positions.findEntry(
			prefix.length - 1, prefix.at(-1).length,
		);
		const start = lineStarts[originalLine] + originalColumn;
		const quote = source[start];
		if (!['"', "'", "`"].includes(quote)) {
			throw new Error(`ShaderSource.loadFile requires a string literal in ${id}.`);
		}
		let end = start + 1;
		while (end < source.length && source[end] !== quote) {
			end += source[end] === "\\" ? 2 : 1;
		}
		return [start, end + 1];
	}

	const edits = [];
	function visit(node) {
		const callee = node.callee;
		if (node.type === "CallExpression" && callee.type === "MemberExpression" &&
			!callee.computed && callee.property.name === "loadFile" &&
			callee.object.type === "Identifier" && bindings.has(callee.object.name)) {
			const [arg] = node.arguments;
			const path = arg?.value;
			if (node.arguments.length !== 1 || typeof path !== "string" ||
				!/^\.\/(?:webgpu\/.+\.wgsl|webgl\/.+\.glsl)$/.test(path) ||
				/[\\%?#:\x00-\x1f]/.test(path) ||
				path.slice(2).split("/").some((part) => !part || /[. ]$/.test(part))) {
				throw new Error(`Expected a literal shader path in ShaderSource.loadFile() in ${id}.`);
			}
			const file = resolve(shaderRoot, path);
			let specifier = relative(dirname(id), file).replaceAll("\\", "/");
			if (!specifier.startsWith(".") && !isAbsolute(specifier)) specifier = "./" + specifier;
			const [start, end] = literalRange(arg);
			const original = source.slice(start, end);
			const expression = parse("(" + original + ")").body[0].expression;
			if (expression.value !== path && expression.quasis?.[0]?.value.cooked !== path) {
				throw new Error(`Expected a single shader path literal in ${id}.`);
			}
			const rawImport = JSON.stringify(specifier + "?raw");
			edits.push({ start, end, text: `{ path: ${original}, load: () => import(${rawImport}) }` });
		}
		for (const child of Object.values(node)) {
			if (Array.isArray(child)) {
				for (const element of child) if (element?.type) visit(element);
			} else if (child?.type) visit(child);
		}
	}
	visit(ast);
	if (!edits.length) return null;
	for (const { start, end, text } of edits.sort((a, b) => b.start - a.start)) {
		source = source.slice(0, start) + text + source.slice(end);
	}
	return source;
}

/** Makes literal shader paths visible to Vite during dev, production and worker builds. */
export function shaderFileVitePlugin() {
	return {
		name: "ignis-shader-files",
		enforce: "pre",
		config: () => ({ optimizeDeps: { exclude: ["ignisrenderer"] } }),
		async transform(code, id) {
			const file = id.split("?")[0];
			if (!moduleExtension.test(file) || !code.includes("loadFile") || !code.includes("ShaderSource")) {
				return null;
			}
			const { transformWithEsbuild } = await import("vite");
			const result = await transformCalls(code, file,
				(input, options) => transformWithEsbuild(input, file, options),
				(js) => this.parse(js), async (source) => (await this.resolve(source, id))?.id,
			);
			return result === null ? null : { code: result, map: null };
		},
	};
}

/** Adds the same lazy imports when esbuild bundles TypeScript source directly. */
export function shaderFileEsbuildPlugin() {
	return {
		name: "ignis-shader-files",
		setup(build) {
			build.onLoad({ filter: /\.[cm]?[jt]sx?$/, namespace: "file" }, async ({ path }) => {
				const source = await readFile(path, "utf8");
				if (!source.includes("loadFile") || !source.includes("ShaderSource")) return;
				const { parseAst } = await import("rollup/parseAst");
				const resolveDir = dirname(path);
				const contents = await transformCalls(source, path, build.esbuild.transform, parseAst,
					async (specifier) => (await build.resolve(specifier, {
						importer: path, resolveDir, kind: "import-statement",
					})).path,
				);
				if (contents !== null) {
					return { contents, loader: extname(path).slice(1).replace(/^[cm]/, ""), resolveDir };
				}
			});
		},
	};
}
