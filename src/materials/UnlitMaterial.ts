import type { RGB } from "../foundation/Color";
import { Material, ShadingModel } from "./Material";
import type { FlatMaterialParams } from "./FlatMaterial";

export class UnlitMaterial extends Material {
	public diffuse: RGB;

	constructor(params: FlatMaterialParams = {}) {
		super({ ...params, shading: ShadingModel.Unlit });
		this.type = "Unlit";
		this.diffuse = params.diffuse || { r: 255, g: 255, b: 255 };
	}
}
