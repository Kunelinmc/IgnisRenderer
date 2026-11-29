import { defineConfig } from "vite";
import { resolve, dirname } from "path";
import { fileURLToPath } from "url";

import { shaderFileVitePlugin } from "./scripts/shaderFilePlugins.mjs";

const _dirname = dirname(fileURLToPath(import.meta.url));
const entryPath = process.env.ENTRY || "demos/clustered-lighting/index.html";

export default defineConfig({
	base: "./",
	plugins: [shaderFileVitePlugin()],
	worker: {
		plugins: () => [shaderFileVitePlugin()],
		format: "es",
		rollupOptions: {
			output: {
				entryFileNames: "assets/[name].js",
				chunkFileNames: "assets/[name].js",
				assetFileNames: "assets/[name].[ext]",
			},
		},
	},
	build: {
		rollupOptions: {
			input: {
				main: resolve(_dirname, entryPath),
			},
			output: {
				entryFileNames: "assets/[name].js",
				chunkFileNames: "assets/[name].js",
				assetFileNames: "assets/[name].[ext]",
			},
		},
	},
});
