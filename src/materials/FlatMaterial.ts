import type { RGB } from "../foundation/Color";
import { Material, type MaterialParams, ShadingModel } from "./Material";

export interface FlatMaterialParams extends MaterialParams {
	diffuse?: RGB;
}

export class FlatMaterial extends Material {
	public diffuse: RGB;

	constructor(params: FlatMaterialParams = {}) {
		super({ ...params, shading: ShadingModel.Flat });
		this.type = "Flat";
		this.diffuse = params.diffuse || { r: 255, g: 255, b: 255 };
	}
}
