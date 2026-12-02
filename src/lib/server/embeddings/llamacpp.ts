import { existsSync } from 'node:fs';
import { unlink } from 'node:fs/promises';
import { join, resolve } from 'node:path';
import type { Llama, LlamaEmbeddingContext, LlamaModel } from 'node-llama-cpp';
import {
	findLocalEmbeddingModel,
	LOCAL_MODEL_PROVIDER_ID,
	type EmbeddingDevice,
	type EmbeddingTask,
	type LocalEmbeddingModel
} from '#lib/constants';
import type { EmbeddingBackend } from '#lib/types';
import { createLogger } from '#lib/server/logging';
import { AUTO_GPU, createGgufDownloader } from '#lib/server/providers/llamacpp-runtime';
import { INFERENCE_THREADS } from '#lib/server/utils/inference-threads';
import { EmbeddingProvider, normalizeVector, type TokenCounter } from './provider';

// Kept apart from `models/`, which the chat provider lists as chat models.
const MODELS_DIR = resolve(process.cwd(), '.cache', 'embeddings');
const log = createLogger('embedding');

type Runtime = {
	fileName: string;
	device: EmbeddingDevice;
	llama: Llama;
	model: LlamaModel;
	context: LlamaEmbeddingContext;
	maxTokens: number;
};

type LlamaCppEmbeddingModel = Pick<LocalEmbeddingModel, 'repo' | 'fileName' | 'prefixes'> & {
	contextSize?: number;
};

export interface BenchmarkLlamaCppEmbeddingModel extends LlamaCppEmbeddingModel {
	id: string;
}

// GGUF models the BEIR harness selects with RAG_EMBEDDING_MODEL; the app never offers them.
export const BENCHMARK_LLAMACPP_EMBEDDING_MODELS: readonly BenchmarkLlamaCppEmbeddingModel[] = [
	{
		id: 'embeddinggemma-2',
		repo: 'ggml-org/embeddinggemma-2-GGUF',
		fileName: 'embeddinggemma-2-Q8_0.gguf',
		// The GGUF declares the base model's 262,144-token window, which no machine can allocate.
		contextSize: 2048,
		prefixes: {
			search_document: 'title: none | text: ',
			search_query: 'task: search result | query: '
		}
	}
];

function catalogModel(fileName: string): LlamaCppEmbeddingModel {
	const model =
		findLocalEmbeddingModel(fileName) ??
		BENCHMARK_LLAMACPP_EMBEDDING_MODELS.find((candidate) => candidate.fileName === fileName);
	if (!model) throw new Error(`Unknown local embedding model: ${fileName}`);
	return model;
}

export class LlamaCppEmbeddingProvider extends EmbeddingProvider {
	override id = LOCAL_MODEL_PROVIDER_ID;
	override name = 'Local (llama.cpp)';

	downloadingFile: string | null = null;
	private runtime: Runtime | null = null;
	private queue: Promise<unknown> = Promise.resolve();

	override async isInstalled(fileName: string): Promise<boolean> {
		return existsSync(join(MODELS_DIR, catalogModel(fileName).fileName));
	}

	override backend(): EmbeddingBackend | null {
		if (!this.runtime) return null;
		return this.runtime.llama.gpu || 'cpu';
	}

	override embed(
		texts: string[],
		task: EmbeddingTask,
		fileName: string,
		device: EmbeddingDevice
	): Promise<Float32Array[]> {
		return this.serialize(async () => {
			const { model, context, maxTokens } = await this.load(fileName, device);
			const prefix = catalogModel(fileName).prefixes[task];
			const vectors: Float32Array[] = [];
			try {
				for (const text of texts) {
					const tokens = model.tokenize(prefix + text).slice(0, maxTokens);
					const { vector } = await context.getEmbeddingFor(tokens);
					vectors.push(normalizeVector(vector));
				}
			} catch (error) {
				await this.release().catch((releaseError: unknown) => {
					log.warn('Embedding model failed to unload', { model: fileName }, releaseError);
				});
				throw error;
			}
			return vectors;
		});
	}

	override async createTokenCounter(
		fileName: string,
		device: EmbeddingDevice
	): Promise<TokenCounter> {
		const { model, maxTokens } = await this.serialize(() => this.load(fileName, device));
		return {
			maxTokens,
			count: (text) => model.tokenize(text).length
		};
	}

	override unload(): Promise<void> {
		return this.serialize(() => this.release());
	}

	async download(fileName: string, onProgress: (loaded: number, total: number) => void) {
		const model = catalogModel(fileName);
		if (this.downloadingFile) throw new Error('An embedding model download is already running.');

		this.downloadingFile = fileName;
		try {
			const downloader = await createGgufDownloader(model, MODELS_DIR, onProgress);
			await downloader.download();
		} finally {
			this.downloadingFile = null;
		}
	}

	remove(fileName: string): Promise<void> {
		const path = join(MODELS_DIR, catalogModel(fileName).fileName);
		return this.serialize(async () => {
			if (this.runtime?.fileName === fileName) await this.release();
			if (existsSync(path)) await unlink(path);
		});
	}

	// Loading, embedding, and unloading share native memory, so they run one at a time.
	private serialize<T>(run: () => Promise<T>): Promise<T> {
		const next = this.queue.then(run, run);
		this.queue = next.catch(() => undefined);
		return next;
	}

	private async load(fileName: string, device: EmbeddingDevice): Promise<Runtime> {
		if (this.runtime?.fileName === fileName && this.runtime.device === device) return this.runtime;
		await this.release();

		const started = Date.now();
		let runtime: Runtime;
		try {
			runtime = await this.createRuntime(fileName, device);
		} catch (error) {
			log.error('Embedding model failed to load', { device, model: fileName }, error);
			throw error;
		}

		this.runtime = runtime;
		const backend = runtime.llama.gpu || 'cpu';
		const durationMs = Date.now() - started;
		log.info('Embedding model ready', { backend, durationMs, model: fileName });
		return runtime;
	}

	private async createRuntime(fileName: string, device: EmbeddingDevice): Promise<Runtime> {
		const { getLlama, LlamaLogLevel } = await import('node-llama-cpp');
		// Error level only: llama.cpp logs a warning for every embedding otherwise.
		const llama = await getLlama({
			gpu: device === 'cpu' ? false : AUTO_GPU,
			logLevel: LlamaLogLevel.error
		});

		try {
			if (device === 'gpu' && !llama.gpu) {
				throw new Error('No GPU (Vulkan or Metal) is available for embeddings.');
			}
			const model = await llama.loadModel({
				modelPath: join(MODELS_DIR, fileName),
				gpuLayers: device === 'gpu' ? 'max' : 'auto'
			});
			const contextSize = catalogModel(fileName).contextSize ?? model.trainContextSize;
			const context = await model.createEmbeddingContext({
				contextSize,
				batchSize: contextSize,
				threads: INFERENCE_THREADS
			});
			// The context adds a start and end token and rejects input that fills it.
			return { fileName, device, llama, model, context, maxTokens: contextSize - 3 };
		} catch (error) {
			await llama.dispose();
			throw error;
		}
	}

	private async release(): Promise<void> {
		const runtime = this.runtime;
		this.runtime = null;
		if (!runtime) return;

		await runtime.context.dispose();
		await runtime.model.dispose();
		await runtime.llama.dispose();
	}
}
