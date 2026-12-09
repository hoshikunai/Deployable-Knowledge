import { createHash } from 'node:crypto';
import { existsSync } from 'node:fs';
import { readFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import type { FileProgressHandler } from '#lib/server/utils/download-progress';
import { downloadVerifiedFile } from '#lib/server/utils/verified-download';

const LAYER_NORM_EPSILON = 1e-5;

type HeadPart = 'dense' | 'layerNorm' | 'output';

/** One Ettin reranker size: its pinned Hub revision and the head files' checksums. */
export type EttinVariant = {
	id: string;
	name: string;
	modelId: string;
	revision: string;
	hiddenSize: number;
	headSha256: Record<HeadPart, string>;
};

type HeadAsset = {
	cacheName: string;
	remotePath: string;
};

const HEAD_ASSETS = {
	dense: { cacheName: 'dense.safetensors', remotePath: '2_Dense/model.safetensors' },
	layerNorm: { cacheName: 'layer-norm.safetensors', remotePath: '3_LayerNorm/model.safetensors' },
	output: { cacheName: 'output.safetensors', remotePath: '4_Dense/model.safetensors' }
} satisfies Record<HeadPart, HeadAsset>;

type SafeTensorDescriptor = {
	dtype: string;
	shape: number[];
	data_offsets: [number, number];
};

export type EttinHeadWeights = {
	hiddenSize: number;
	denseWeight: Float32Array;
	layerNormWeight: Float32Array;
	layerNormBias: Float32Array;
	outputWeight: Float32Array;
	outputBias: number;
};

const headWeightsPromises = new Map<string, Promise<EttinHeadWeights>>();

function verifyChecksum(bytes: Uint8Array, expected: string, name: string): void {
	const actual = createHash('sha256').update(bytes).digest('hex');

	if (actual !== expected) {
		throw new Error(`Checksum mismatch for Ettin asset ${name}`);
	}
}

function assetCachePath(variant: EttinVariant, asset: HeadAsset): string {
	const repositoryName = variant.modelId.split('/').at(-1) ?? variant.modelId;
	return resolve(
		process.cwd(),
		'.cache',
		'transformersjs',
		repositoryName,
		'head',
		asset.cacheName
	);
}

export function isEttinHeadInstalled(variant: EttinVariant): boolean {
	return Object.values(HEAD_ASSETS).every((asset) => existsSync(assetCachePath(variant, asset)));
}

async function loadAsset(
	variant: EttinVariant,
	part: HeadPart,
	onFileProgress: FileProgressHandler
): Promise<Uint8Array> {
	const asset = HEAD_ASSETS[part];
	const sha256 = variant.headSha256[part];
	const cachePath = assetCachePath(variant, asset);

	if (!existsSync(cachePath)) {
		await downloadVerifiedFile({
			url: `https://huggingface.co/${variant.modelId}/resolve/${variant.revision}/${asset.remotePath}`,
			destination: cachePath,
			sha256,
			onProgress: (loaded, total) => onFileProgress(asset.cacheName, loaded, total)
		});
	}

	const bytes = await readFile(cachePath);
	verifyChecksum(bytes, sha256, asset.cacheName);
	return bytes;
}

function readFloatTensor(bytes: Uint8Array, name: string, expectedShape: number[]): Float32Array {
	if (bytes.byteLength < 8) {
		throw new Error('Invalid SafeTensors file');
	}

	const fileView = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
	const headerLength = Number(fileView.getBigUint64(0, true));
	const dataStart = 8 + headerLength;

	if (!Number.isSafeInteger(headerLength) || dataStart > bytes.byteLength) {
		throw new Error('Invalid SafeTensors header');
	}

	const headerText = new TextDecoder().decode(bytes.subarray(8, dataStart));
	const header = JSON.parse(headerText) as Record<string, SafeTensorDescriptor>;
	const descriptor = header[name];

	if (!descriptor || descriptor.dtype !== 'F32') {
		throw new Error(`Missing F32 tensor ${name}`);
	}

	if (
		descriptor.shape.length !== expectedShape.length ||
		descriptor.shape.some((dimension, index) => dimension !== expectedShape[index])
	) {
		throw new Error(`Unexpected shape for tensor ${name}`);
	}

	const [start, end] = descriptor.data_offsets;
	const elementCount = expectedShape.reduce((total, dimension) => total * dimension, 1);

	if (end - start !== elementCount * Float32Array.BYTES_PER_ELEMENT) {
		throw new Error(`Unexpected byte length for tensor ${name}`);
	}

	const tensorStart = dataStart + start;

	if (tensorStart < dataStart || dataStart + end > bytes.byteLength) {
		throw new Error(`Invalid offsets for tensor ${name}`);
	}

	const tensorView = new DataView(bytes.buffer, bytes.byteOffset + tensorStart, end - start);
	const values = new Float32Array(elementCount);

	for (let index = 0; index < elementCount; index += 1) {
		values[index] = tensorView.getFloat32(index * Float32Array.BYTES_PER_ELEMENT, true);
	}

	return values;
}

export function loadEttinHeadWeights(
	variant: EttinVariant,
	onFileProgress: FileProgressHandler
): Promise<EttinHeadWeights> {
	const cached = headWeightsPromises.get(variant.id);
	if (cached) return cached;

	const size = variant.hiddenSize;
	const promise = Promise.all([
		loadAsset(variant, 'dense', onFileProgress),
		loadAsset(variant, 'layerNorm', onFileProgress),
		loadAsset(variant, 'output', onFileProgress)
	])
		.then(([dense, layerNorm, output]) => ({
			hiddenSize: size,
			denseWeight: readFloatTensor(dense, 'linear.weight', [size, size]),
			layerNormWeight: readFloatTensor(layerNorm, 'norm.weight', [size]),
			layerNormBias: readFloatTensor(layerNorm, 'norm.bias', [size]),
			outputWeight: readFloatTensor(output, 'linear.weight', [1, size]),
			outputBias: readFloatTensor(output, 'linear.bias', [1])[0]
		}))
		.catch((error) => {
			headWeightsPromises.delete(variant.id);
			throw error;
		});

	headWeightsPromises.set(variant.id, promise);
	return promise;
}

function erf(value: number): number {
	const sign = value < 0 ? -1 : 1;
	const absolute = Math.abs(value);
	const scale = 1 / (1 + 0.3275911 * absolute);
	const polynomial =
		((((1.061405429 * scale - 1.453152027) * scale + 1.421413741) * scale - 0.284496736) * scale +
			0.254829592) *
		scale;

	return sign * (1 - polynomial * Math.exp(-absolute * absolute));
}

function gelu(value: number): number {
	return 0.5 * value * (1 + erf(value / Math.SQRT2));
}

export function scoreEttinHiddenStates(
	hiddenStates: Float32Array,
	dimensions: number[],
	weights: EttinHeadWeights
): number[] {
	const hiddenSize = weights.hiddenSize;

	if (dimensions.length !== 3 || dimensions[2] !== hiddenSize) {
		throw new Error(`Unexpected Ettin output dimensions: ${dimensions.join('x')}`);
	}

	const [batchSize, sequenceLength] = dimensions;
	const expectedLength = batchSize * sequenceLength * hiddenSize;

	if (hiddenStates.length !== expectedLength) {
		throw new Error('Ettin output length does not match its dimensions');
	}

	const scores: number[] = [];

	for (let batch = 0; batch < batchSize; batch += 1) {
		const clsOffset = batch * sequenceLength * hiddenSize;
		const dense = new Float32Array(hiddenSize);

		for (let output = 0; output < hiddenSize; output += 1) {
			const weightOffset = output * hiddenSize;
			let value = 0;

			for (let input = 0; input < hiddenSize; input += 1) {
				value += hiddenStates[clsOffset + input] * weights.denseWeight[weightOffset + input];
			}

			dense[output] = gelu(value);
		}

		let mean = 0;

		for (const value of dense) {
			mean += value;
		}

		mean /= hiddenSize;

		let variance = 0;

		for (const value of dense) {
			const difference = value - mean;
			variance += difference * difference;
		}

		variance /= hiddenSize;
		const denominator = Math.sqrt(variance + LAYER_NORM_EPSILON);
		let score = weights.outputBias;

		for (let index = 0; index < hiddenSize; index += 1) {
			const normalized =
				((dense[index] - mean) / denominator) * weights.layerNormWeight[index] +
				weights.layerNormBias[index];

			score += normalized * weights.outputWeight[index];
		}

		scores.push(score);
	}

	return scores;
}
