import {
	AutoConfig,
	AutoModel,
	AutoTokenizer,
	ModelRegistry,
	type Tensor
} from '@huggingface/transformers';
import { createLogger } from '#lib/server/logging';
import {
	combineFileProgress,
	transformersProgress,
	type DownloadProgressHandler
} from '#lib/server/utils/download-progress';
import { INFERENCE_THREADS } from '#lib/server/utils/inference-threads';
import { TRANSFORMERS_CACHE_DIR } from '#lib/server/utils/transformers-env';
import {
	isEttinHeadInstalled,
	loadEttinHeadWeights,
	scoreEttinHiddenStates,
	type EttinHeadWeights,
	type EttinVariant
} from './ettin-head';
import { sigmoidScore, type CrossEncoder } from './cross-encoder';

const MODEL_FILE_NAME = 'model_quint8_avx2';
const DEFAULT_MAX_TOKENS = 512;
const MAX_SUPPORTED_TOKENS = 7999;
const BATCH_SIZE = 8;

export const ETTIN_32M: EttinVariant = {
	id: 'ettin-32m',
	name: 'Ettin 32M',
	modelId: 'cross-encoder/ettin-reranker-32m-v1',
	revision: 'b33e5ceb5110773ea9cf5e00c9bedc83a8c2afdd',
	hiddenSize: 384,
	headSha256: {
		dense: 'ae4d8431b8ed8afeda16dd51608c4cb7e0f810724a91423dbbb867c047285000',
		layerNorm: '3e8b5ae0d2716b538d0cdd8664bef438f20a09a1b79654fc09f19560197d3274',
		output: '03aa39279659756a52fb02cd569b97f2d1fb0d8036ab74d45c4736f358389e01'
	}
};

export const ETTIN_68M: EttinVariant = {
	id: 'ettin-68m',
	name: 'Ettin 68M',
	modelId: 'cross-encoder/ettin-reranker-68m-v1',
	revision: 'd166fa88ddde3c42bc3ee92f7df476d941c8204a',
	hiddenSize: 512,
	headSha256: {
		dense: 'ee9b8a9186fffb05cea0cd73e2ccfc8a4bf641c075d8f304e5c4e4f5fe0716d0',
		layerNorm: '3906f4be69408f4f370c7bfdc2de6ef825d4d1f4da4f01221d831336c0e3a91a',
		output: '1a391820f020c8fc3efb1da894e1719cfdfb8a6c73d214f34f5b1802bac8b9dd'
	}
};

export const ETTIN_150M: EttinVariant = {
	id: 'ettin-150m',
	name: 'Ettin 150M',
	modelId: 'cross-encoder/ettin-reranker-150m-v1',
	revision: '025501c4e0f9bbeb4c5b198318e0089ff061cc14',
	hiddenSize: 768,
	headSha256: {
		dense: 'bc39a6bdfd371a47a08fbf84781bc7224b846ec0e15213b560d2abbbfb323b75',
		layerNorm: 'a119c63bd3b89934c89f2394e2278014e663e01625dc322c603ddbf24b10325c',
		output: 'cececab2925f12c9c7541d5d438202a6eec4b503658e0e64790f2d0414ede6a8'
	}
};

type CacheCheckOptions = NonNullable<Parameters<typeof ModelRegistry.is_cached>[1]> & {
	model_file_name: string;
};

const log = createLogger('search');

type Tokenizer = Awaited<ReturnType<typeof AutoTokenizer.from_pretrained>>;

type Encoder = Awaited<ReturnType<typeof AutoModel.from_pretrained>>;

type EttinRuntime = {
	tokenizer: Tokenizer;
	encoder: Encoder;
	head: EttinHeadWeights;
};

type EncoderOutput = {
	last_hidden_state?: Tensor;
};

export class Ettin implements CrossEncoder {
	readonly id: string;
	readonly name: string;
	readonly maxSupportedTokens = MAX_SUPPORTED_TOKENS;

	private readonly hubOptions: { revision: string; cache_dir: string };
	private runtimePromise: Promise<EttinRuntime> | undefined;

	constructor(private readonly variant: EttinVariant) {
		this.id = variant.id;
		this.name = variant.name;
		this.hubOptions = { revision: variant.revision, cache_dir: TRANSFORMERS_CACHE_DIR };
	}

	private get modelOptions() {
		return {
			...this.hubOptions,
			model_file_name: MODEL_FILE_NAME,
			dtype: 'fp32',
			device: 'cpu'
		} as const;
	}

	async isInstalled(): Promise<boolean> {
		if (!isEttinHeadInstalled(this.variant)) return false;

		const config = await AutoConfig.from_pretrained(this.variant.modelId, this.hubOptions);
		const options: CacheCheckOptions = { ...this.modelOptions, config };
		return ModelRegistry.is_cached(this.variant.modelId, options);
	}

	async prepare(onProgress: DownloadProgressHandler): Promise<void> {
		await this.getRuntime(onProgress);
	}

	async predict(
		query: string,
		passages: readonly string[],
		maxTokens = DEFAULT_MAX_TOKENS
	): Promise<readonly number[]> {
		if (passages.length === 0) {
			return [];
		}

		const runtime = await this.getRuntime();
		const rawScores: number[] = [];

		for (let offset = 0; offset < passages.length; offset += BATCH_SIZE) {
			const batch = passages.slice(offset, offset + BATCH_SIZE);

			rawScores.push(...(await this.scoreBatch(query, batch, runtime, maxTokens)));
		}

		return rawScores.map((score, index) => {
			if (!Number.isFinite(score)) {
				throw new Error(`Ettin returned a non-finite score at index ${index}`);
			}

			return sigmoidScore(score);
		});
	}

	private getRuntime(onProgress: DownloadProgressHandler = () => {}): Promise<EttinRuntime> {
		if (!this.runtimePromise) {
			const started = Date.now();
			const onFileProgress = combineFileProgress(onProgress);
			const progress_callback = transformersProgress(onFileProgress);

			log.info('Loading reranker', { model: this.name });

			this.runtimePromise = Promise.all([
				AutoTokenizer.from_pretrained(this.variant.modelId, {
					...this.hubOptions,
					progress_callback
				}),
				AutoModel.from_pretrained(this.variant.modelId, {
					...this.modelOptions,
					progress_callback,
					session_options: {
						intraOpNumThreads: INFERENCE_THREADS,
						interOpNumThreads: 1
					}
				}),
				loadEttinHeadWeights(this.variant, onFileProgress)
			])
				.then(([tokenizer, encoder, head]) => {
					log.info('Reranker ready', { durationMs: Date.now() - started, model: this.name });

					return {
						tokenizer,
						encoder,
						head
					};
				})
				.catch((error) => {
					this.runtimePromise = undefined;
					throw error;
				});
		}

		return this.runtimePromise;
	}

	private async scoreBatch(
		query: string,
		passages: readonly string[],
		runtime: EttinRuntime,
		maxTokens: number
	): Promise<number[]> {
		const queries = new Array(passages.length).fill(query);
		const inputs = await runtime.tokenizer(queries, {
			text_pair: [...passages],
			padding: true,
			truncation: true,
			max_length: maxTokens
		});
		let hiddenStates: Tensor | undefined;

		try {
			const output = (await runtime.encoder(inputs)) as EncoderOutput;

			hiddenStates = output.last_hidden_state;

			if (!hiddenStates) {
				throw new Error('Ettin ONNX encoder did not return last_hidden_state');
			}

			if (!(hiddenStates.data instanceof Float32Array)) {
				throw new Error('Ettin ONNX encoder returned a non-float32 tensor');
			}

			return scoreEttinHiddenStates(hiddenStates.data, Array.from(hiddenStates.dims), runtime.head);
		} finally {
			hiddenStates?.dispose();

			for (const tensor of Object.values(inputs)) {
				tensor.dispose();
			}
		}
	}
}
