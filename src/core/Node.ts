import { Matrix4 } from "../maths/Matrix4";
import { Quaternion } from "../maths/Quaternion";
import type { IVector3 } from "../maths/types";
import { Vector3 } from "../maths/Vector3";
import { IdGenerator } from "../foundation/IdGenerator";
import type { BoundingBox } from "./types";
import type { Scene } from "./Scene";

interface QuaternionLike {
	x: number;
	y: number;
	z: number;
	w: number;
}

// Retained mutable references need continued checks. Parent checks last one graph update.
const CHECK_TRS = 1;
const CHECK_LOCAL_MATRIX = 2;
const CHECK_WORLD_MATRIX = 4;
const CHECK_PARENT = 8;

export interface NodeParams {
	idPrefix?: string;
	name?: string;
	visible?: boolean;
	renderLayers?: number;
	position?: IVector3;
	quaternion?: Quaternion | QuaternionLike;
	scale?: IVector3;
}

export class Node {
	public readonly id: string;
	public parent: Node | null;
	public children: Node[];
	private _position: Vector3;
	private _quaternion: Quaternion;
	private _scale: Vector3;
	private _localMatrix: Matrix4;
	private _worldMatrix: Matrix4;
	private _transformChecks = 0;
	// null means clean, a child selects one path, and this denotes multiple paths.
	private _pendingTransformChild: Node | null = null;
	private _scene: Scene | null;
	private _name: string;
	private _visible: boolean;
	private _renderLayers: number;
	private readonly _transformInputSnapshot = new Float64Array(10);
	private readonly _localTransformSnapshot = new Float64Array(16);
	private _localTransformRevision = 0;
	private _localTransformChangePending = false;
	private _worldTransformUpdatePending = false;
	private readonly _worldTransformSnapshot = new Float64Array(16);
	private _worldTransformRevision = 0;
	private _parentWorldMatrix: Matrix4 | null = null;
	private readonly _parentTransformSnapshot = new Float64Array(16);

	constructor(params: NodeParams = {}) {
		this.id = IdGenerator.nextId(params.idPrefix ?? "node");
		this._name = params.name ?? this.id;
		this._visible = params.visible ?? true;
		this._renderLayers = normalizeRenderLayerMask(params.renderLayers ?? 1);
		this.parent = null;
		this.children = [];
		this._position = new Vector3().copy(params.position ?? { x: 0, y: 0, z: 0 });
		this._quaternion = createQuaternion(params.quaternion);
		this._scale = new Vector3().copy(params.scale ?? { x: 1, y: 1, z: 1 });
		this._localMatrix = Matrix4.identity();
		this._worldMatrix = Matrix4.identity();
		this._scene = null;
		this.updateLocalMatrix();
		this._localMatrix.copyTo(this._worldMatrix);
		this._captureWorldTransform(false);
	}

	public get position(): Vector3 {
		this._watchTransform(CHECK_TRS);
		return this._position;
	}

	public set position(value: Vector3) {
		this._position = value;
		this._watchTransform(CHECK_TRS);
	}

	public get quaternion(): Quaternion {
		this._watchTransform(CHECK_TRS);
		return this._quaternion;
	}

	public set quaternion(value: Quaternion) {
		this._quaternion = value;
		this._watchTransform(CHECK_TRS);
	}

	public get scale(): Vector3 {
		this._watchTransform(CHECK_TRS);
		return this._scale;
	}

	public set scale(value: Vector3) {
		this._scale = value;
		this._watchTransform(CHECK_TRS);
	}

	public get localMatrix(): Matrix4 {
		this._watchTransform(CHECK_LOCAL_MATRIX);
		return this._localMatrix;
	}

	public set localMatrix(value: Matrix4) {
		this._localMatrix = value;
		this._watchTransform(CHECK_LOCAL_MATRIX);
	}

	public get worldMatrix(): Matrix4 {
		this._watchTransform(CHECK_WORLD_MATRIX);
		return this._worldMatrix;
	}

	public set worldMatrix(value: Matrix4) {
		this._worldMatrix = value;
		this._watchTransform(CHECK_WORLD_MATRIX);
	}

	private _watchTransform(mask: number): void {
		if (this._transformChecks & mask) return;
		this._transformChecks |= mask;
		this._scheduleTransform();
	}

	private _scheduleTransform(): void {
		let branch: Node = this;
		while (branch.parent) {
			const parent = branch.parent;
			const pending = parent._pendingTransformChild;
			if (pending === branch || pending === parent) return;
			parent._pendingTransformChild = pending ? parent : branch;
			if (pending) return;
			branch = parent;
		}
	}

	public get name(): string {
		return this._name;
	}

	public set name(value: string) {
		if (this._name === value) return;
		this._name = value;
		this._scene?.notifyNodeStateChanged(this, "name");
	}

	public get visible(): boolean {
		return this._visible;
	}

	public set visible(value: boolean) {
		if (this._visible === value) return;
		this._visible = value;
		this._scene?.notifyNodeStateChanged(this, "visibility");
	}

	public get scene(): Scene | null {
		return this._scene;
	}

	/**
	 * Monotonic revision of the resolved world transform.
	 *
	 * @internal Owned by prepared-scene and backend packet caches. Applications
	 * should mutate `position`, `quaternion`, or `scale` and render normally.
	 */
	public get worldTransformRevision(): number {
		return this._worldTransformRevision;
	}

	/** @internal Scene journals track authored TRS and resolved local matrix changes. */
	public get localTransformRevision(): number {
		return this._localTransformRevision;
	}

	/**
	 * Bitmask selecting which renderer layers this node belongs to.
	 *
	 * @returns A 32-bit unsigned render-layer mask. The default is layer bit 0.
	 * @sideEffects None.
	 */
	public get renderLayers(): number {
		return this._renderLayers;
	}

	/**
	 * Sets the renderer layer bitmask used by features such as decal receivers.
	 *
	 * @param value - Layer mask to store; non-finite values resolve to bit 0.
	 * @sideEffects Marks the owning scene dirty so prepared render lists rebuild.
	 */
	public set renderLayers(value: number) {
		const next = normalizeRenderLayerMask(value);
		if (this._renderLayers === next) {
			return;
		}
		this._renderLayers = next;
		this._scene?.invalidate("unknown");
	}

	/**
	 * @internal Owned by scene graph attachment. Applications should use
	 * `Scene.add()` and `Scene.remove()` to change node ownership.
	 */
	public _setSceneInternal(scene: Scene | null): void {
		this._scene = scene;
	}

	public addChild(child: Node): Node {
		if (child === this) {
			throw new Error("Node cannot be parent of itself");
		}

		if (this._isAncestorOf(child)) {
			throw new Error(`Cannot create cycle while adding child "${child.id}"`);
		}

		if (child.parent) {
			if (
				this._scene &&
				child._scene === this._scene &&
				child.parent._scene === this._scene
			) {
				this._scene.markNodeReparenting(child, true);
			}
			child.parent.removeChild(child);
			if (this._scene && child._scene === this._scene && this._scene) {
				this._scene.markNodeReparenting(child, false);
			}
		}
		child.parent = this;
		this.children.push(child);
		// The same parent matrix may have changed while this subtree was detached.
		child._transformChecks |= CHECK_PARENT;
		child._scheduleTransform();
		if (this._scene) {
			this._scene.onNodeAttachedFromAPI(this, child);
		}
		return child;
	}

	public removeChild(child: Node): boolean {
		const index = this.children.indexOf(child);
		if (index === -1) return false;
		this.children.splice(index, 1);
		if (this._pendingTransformChild === child) this._pendingTransformChild = null;
		child.parent = null;
		if (this._scene) {
			this._scene.onNodeDetachedFromAPI(this, child);
		}
		return true;
	}

	public traverse(visitor: (node: Node) => void): void {
		visitor(this);
		for (const child of this.children) {
			child.traverse(visitor);
		}
	}

	/**
	 * Sets the position of the node.
	 *
	 * @param x - The x-coordinate, or an object containing x, y, and z coordinates.
	 * @param y - The y-coordinate (optional if an object is passed).
	 * @param z - The z-coordinate (optional if an object is passed).
	 * @returns This node instance for method chaining.
	 * @sideEffects Updates the local matrix.
	 */
	public setPosition(x: number, y: number, z: number): this;
	public setPosition(position: IVector3): this;
	public setPosition(xOrVector: number | IVector3, y?: number, z?: number): this {
		if (typeof xOrVector === "number") {
			this._position.set(xOrVector, y ?? 0, z ?? 0);
		} else {
			this._position.copy(xOrVector);
		}
		this.updateLocalMatrix();
		return this;
	}

	/**
	 * Sets the rotation of the node using a quaternion or its components.
	 *
	 * @param x - The x component of the quaternion, or a Quaternion instance.
	 * @param y - The y component of the quaternion (optional if a Quaternion is passed).
	 * @param z - The z component of the quaternion (optional if a Quaternion is passed).
	 * @param w - The w component of the quaternion (optional if a Quaternion is passed).
	 * @returns This node instance for method chaining.
	 * @sideEffects Updates the local matrix.
	 */
	public setRotation(x: number, y: number, z: number, w: number): this;
	public setRotation(quaternion: Quaternion): this;
	public setRotation(xOrQuat: number | Quaternion, y?: number, z?: number, w?: number): this {
		if (xOrQuat instanceof Quaternion) {
			this._quaternion.copy(xOrQuat).normalize();
		} else if (typeof xOrQuat === "number") {
			this._quaternion.set(xOrQuat, y ?? 0, z ?? 0, w ?? 1).normalize();
		}
		this.updateLocalMatrix();
		return this;
	}

	/**
	 * Sets the scale of the node.
	 *
	 * @param x - The x-scale, or an object containing x, y, and z scale components.
	 * @param y - The y-scale (optional if an object is passed).
	 * @param z - The z-scale (optional if an object is passed).
	 * @returns This node instance for method chaining.
	 * @sideEffects Updates the local matrix.
	 */
	public setScale(x: number, y: number, z: number): this;
	public setScale(scale: IVector3): this;
	public setScale(xOrVector: number | IVector3, y?: number, z?: number): this {
		if (typeof xOrVector === "number") {
			this._scale.set(xOrVector, y ?? 0, z ?? 0);
		} else {
			this._scale.copy(xOrVector);
		}
		this.updateLocalMatrix();
		return this;
	}

	public setRotationFromEuler(x: number, y: number, z: number): this {
		this._quaternion = Quaternion.fromEuler(x, y, z).normalize();
		this.updateLocalMatrix();
		return this;
	}

	public rotateByQuaternion(q: Quaternion): this {
		this._quaternion = Quaternion.multiply(q, this._quaternion).normalize();
		this.updateLocalMatrix();
		return this;
	}

	private _inputsMatch(): boolean {
		const position = this._position;
		const quaternion = this._quaternion;
		const scale = this._scale;
		const input = this._transformInputSnapshot;
		return (
			Object.is(input[0], position.x) &&
			Object.is(input[1], position.y) &&
			Object.is(input[2], position.z) &&
			Object.is(input[3], quaternion.x) &&
			Object.is(input[4], quaternion.y) &&
			Object.is(input[5], quaternion.z) &&
			Object.is(input[6], quaternion.w) &&
			Object.is(input[7], scale.x) &&
			Object.is(input[8], scale.y) &&
			Object.is(input[9], scale.z)
		);
	}

	/** Resolves direct transform edits, reusing an unchanged derived local matrix. */
	public updateLocalMatrix(): void {
		const inputsMatch = this._inputsMatch();
		if (inputsMatch && matrixMatchesSnapshot(this._localMatrix, this._localTransformSnapshot)) {
			return;
		}

		const position = this._position;
		const quaternion = this._quaternion;
		const scale = this._scale;
		const input = this._transformInputSnapshot;
		Matrix4.compose(position, quaternion, scale, this._localMatrix);
		this._worldTransformUpdatePending = true;
		this._scheduleTransform();
		input[0] = position.x;
		input[1] = position.y;
		input[2] = position.z;
		input[3] = quaternion.x;
		input[4] = quaternion.y;
		input[5] = quaternion.z;
		input[6] = quaternion.w;
		input[7] = scale.x;
		input[8] = scale.y;
		input[9] = scale.z;
		const matrixChanged = this._captureTransform(this._localMatrix, this._localTransformSnapshot);
		// Different TRS inputs can resolve to the same matrix, especially at zero scale.
		if (!inputsMatch || matrixChanged) {
			this._localTransformRevision++;
			this._localTransformChangePending = true;
			this._scene?.notifyNodeTransformChanged(this);
		}
	}

	/**
	 * Synchronizes this subtree, including direct edits below unchanged ancestors.
	 * @param parentWorldMatrix Parent transform; omission resolves this node as a root.
	 * @param changedNodes Optional accumulator for resolved local or world changes.
	 */
	public updateWorldMatrix(parentWorldMatrix?: Matrix4, changedNodes?: Node[]): void {
		// Direct calls can temporarily use a different parent or change its mutable input.
		if (this.parent) this._watchTransform(CHECK_PARENT);
		this._syncWorldMatrix(parentWorldMatrix ?? null, changedNodes);
	}

	private _syncWorldMatrix(parent: Matrix4 | null, changedNodes?: Node[]): void {
		const customLocal = this.updateLocalMatrix !== Node.prototype.updateLocalMatrix;
		if (
			customLocal || this._worldTransformUpdatePending ||
			(this._transformChecks & CHECK_LOCAL_MATRIX) ||
			((this._transformChecks & CHECK_TRS) && !this._inputsMatch())
		) {
			this.updateLocalMatrix();
		}
		const localChanged = this._localTransformChangePending;
		this._localTransformChangePending = false;
		// Overrides can derive matrices from inputs that the base snapshots do not track.
		const needsWorldUpdate = this._worldTransformUpdatePending || customLocal;
		this._worldTransformUpdatePending = false;

		let worldChanged = false;
		// Matrices are mutable, so identity alone cannot validate either input or output.
		const writeWorld =
			needsWorldUpdate ||
			parent !== this._parentWorldMatrix ||
			parent?.elements === this._worldMatrix.elements ||
			(parent && !matrixMatchesSnapshot(parent, this._parentTransformSnapshot)) ||
			(!!(this._transformChecks & CHECK_WORLD_MATRIX) &&
				!matrixMatchesSnapshot(this._worldMatrix, this._worldTransformSnapshot));
		if (writeWorld) {
			if (parent) {
				// Preserve the input before output writes can mutate shared parent rows.
				this._captureTransform(parent, this._parentTransformSnapshot);
				Matrix4.multiply(parent, this._localMatrix, this._worldMatrix);
			} else {
				this._localMatrix.copyTo(this._worldMatrix);
			}
			this._parentWorldMatrix = parent;
			worldChanged = this._captureWorldTransform(true);
		}
		if (localChanged || worldChanged) changedNodes?.push(this);

		const pending = this._pendingTransformChild;
		if (!pending && (!writeWorld || this.children.length === 0)) return;
		this._pendingTransformChild = null;
		try {
			if (!writeWorld && pending && pending !== this) {
				this._syncChild(pending, false, changedNodes);
			} else {
				for (const child of this.children) {
					this._syncChild(child, writeWorld, changedNodes);
				}
			}
		} catch (error) {
			// A failed child may have left later siblings on the previous parent transform.
			this._worldTransformUpdatePending = true;
			this._scheduleTransform();
			throw error;
		}
	}

	private _syncChild(child: Node, parentWritten: boolean, changedNodes?: Node[]): void {
		const customWorld = child.updateWorldMatrix !== Node.prototype.updateWorldMatrix;
		const customLocal = child.updateLocalMatrix !== Node.prototype.updateLocalMatrix;
		if (customWorld) {
			child.updateWorldMatrix(this.worldMatrix, changedNodes);
		} else if (
			parentWritten || customLocal || child._pendingTransformChild ||
			child._worldTransformUpdatePending || child._parentWorldMatrix !== this._worldMatrix ||
			(child._transformChecks && child._requiresTransformCheck())
		) {
			child._transformChecks &= ~CHECK_PARENT;
			child._syncWorldMatrix(this._worldMatrix, changedNodes);
		}
		// Retain only paths that may change without a setter or hierarchy notification.
		if ((customWorld || customLocal || child._transformChecks || child._pendingTransformChild) &&
			child.parent === this) {
			const pending = this._pendingTransformChild;
			this._pendingTransformChild = pending && pending !== child ? this : child;
		}
	}

	private _requiresTransformCheck(): boolean {
		const mask = this._transformChecks;
		if (mask & CHECK_PARENT) return true;
		if ((mask & CHECK_TRS) && !this._inputsMatch()) return true;
		if ((mask & CHECK_LOCAL_MATRIX) &&
			!matrixMatchesSnapshot(this._localMatrix, this._localTransformSnapshot)) return true;
		return !!(mask & CHECK_WORLD_MATRIX) &&
			!matrixMatchesSnapshot(this._worldMatrix, this._worldTransformSnapshot);
	}

	private _captureWorldTransform(increment: boolean): boolean {
		const changed = this._captureTransform(
			this._worldMatrix,
			this._worldTransformSnapshot,
		);
		if (changed && increment) {
			this._worldTransformRevision++;
			this._scene?.notifyNodeTransformChanged(this);
		}
		return changed;
	}

	private _captureTransform(matrix: Matrix4, snapshot: Float64Array): boolean {
		const elements = matrix.elements;
		let changed = false;
		let cursor = 0;
		for (let row = 0; row < 4; row++) {
			for (let column = 0; column < 4; column++) {
				const value = elements[row][column];
				if (snapshot[cursor] !== value) changed = true;
				snapshot[cursor++] = value;
			}
		}
		return changed;
	}

	public getWorldPosition(out?: IVector3): IVector3 {
		const transformed = Matrix4.transformPoint(this._worldMatrix, {
			x: 0,
			y: 0,
			z: 0,
		});
		const target = out ?? { x: 0, y: 0, z: 0 };
		target.x = transformed.x;
		target.y = transformed.y;
		target.z = transformed.z;
		return target;
	}

	public getWorldBoundingBox(out?: BoundingBox): BoundingBox {
		let minX = Infinity;
		let minY = Infinity;
		let minZ = Infinity;
		let maxX = -Infinity;
		let maxY = -Infinity;
		let maxZ = -Infinity;
		const ownBounds = createBoundingBox();

		this.traverse((node) => {
			const box = node.getOwnWorldBoundingBox(ownBounds);
			if (box) {
				if (box.min.x < minX) minX = box.min.x;
				if (box.min.y < minY) minY = box.min.y;
				if (box.min.z < minZ) minZ = box.min.z;
				if (box.max.x > maxX) maxX = box.max.x;
				if (box.max.y > maxY) maxY = box.max.y;
				if (box.max.z > maxZ) maxZ = box.max.z;
			}
		});

		const target = out ?? createBoundingBox();
		if (minX === Infinity) {
			const elements = this._worldMatrix.elements;
			const x = elements[0][3];
			const y = elements[1][3];
			const z = elements[2][3];
			target.min.x = x;
			target.min.y = y;
			target.min.z = z;
			target.max.x = x;
			target.max.y = y;
			target.max.z = z;
			return target;
		}

		target.min.x = minX;
		target.min.y = minY;
		target.min.z = minZ;
		target.max.x = maxX;
		target.max.y = maxY;
		target.max.z = maxZ;
		return target;
	}

	public getWorldDirection(localDirection: IVector3, out?: IVector3): IVector3 {
		const transformed = Matrix4.transformDirection(this._worldMatrix, localDirection);
		const length = Math.hypot(transformed.x, transformed.y, transformed.z) || 1;
		const target = out ?? { x: 0, y: 0, z: 0 };
		target.x = transformed.x / length;
		target.y = transformed.y / length;
		target.z = transformed.z / length;
		return target;
	}

	public clone(recursive: boolean = true): this {
		const cloned = this._createCloneInstance();
		this._copyClonePropertiesTo(cloned);

		if (recursive) {
			for (const child of this.children) {
				cloned.addChild(child.clone(true));
			}
		}

		return cloned;
	}

	protected _createCloneInstance(): this {
		const Constructor = this.constructor as unknown as { new (): Node };
		try {
			return new Constructor() as this;
		} catch (error) {
			const message = error instanceof Error ? error.message : String(error);
			throw new Error(
				`Node.clone failed for "${this.constructor.name}". ` +
					`Override _createCloneInstance in this class. Cause: ${message}`,
			);
		}
	}

	protected _copyClonePropertiesTo(target: this): void {
		target.name = this.name;
		target.visible = this.visible;
		target.renderLayers = this.renderLayers;
		target._position.copy(this._position);
		target._quaternion = createQuaternion(this._quaternion);
		target._scale.copy(this._scale);
		this._localMatrix.copyTo(target._localMatrix);
		this._worldMatrix.copyTo(target._worldMatrix);
		target._worldTransformUpdatePending = true;
	}

	protected getOwnWorldBoundingBox(_out?: BoundingBox): BoundingBox | null {
		return null;
	}

	private _isAncestorOf(candidate: Node): boolean {
		let current = this.parent;
		while (current) {
			if (current === candidate) return true;
			current = current.parent;
		}
		return false;
	}
}

/**
 * Normalizes a renderer layer mask into an unsigned 32-bit value.
 *
 * @param value - Candidate mask value.
 * @param fallback - Mask used when `value` is not finite.
 * @returns A non-zero unsigned mask; zero is preserved to allow opt-out nodes.
 * @sideEffects None.
 */
export function normalizeRenderLayerMask(value: number, fallback = 1): number {
	if (!Number.isFinite(value)) {
		return fallback >>> 0;
	}
	return Math.max(0, Math.floor(value)) >>> 0;
}

function matrixMatchesSnapshot(matrix: Matrix4, snapshot: Float64Array): boolean {
	const elements = matrix.elements;
	let cursor = 0;
	for (let row = 0; row < 4; row++) {
		for (let column = 0; column < 4; column++) {
			const value = elements[row][column];
			const previous = snapshot[cursor++];
			// Preserve signed-zero outputs and conservatively reevaluate NaN values.
			if (value !== previous || !Object.is(value, previous)) return false;
		}
	}
	return true;
}

function createQuaternion(
	value: Quaternion | QuaternionLike | undefined
): Quaternion {
	if (!value) {
		return new Quaternion();
	}
	return new Quaternion(value.x, value.y, value.z, value.w).normalize();
}

function createBoundingBox(): BoundingBox {
	return {
		min: { x: 0, y: 0, z: 0 },
		max: { x: 0, y: 0, z: 0 },
	};
}
