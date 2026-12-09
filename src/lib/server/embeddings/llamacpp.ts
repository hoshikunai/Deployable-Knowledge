import { existsSync } from 'node:fs';
import { unlink } from 'node:fs/promises';
import { join, resolve } from 'node:path';
import type { Llama, LlamaModel, Token } from 'node-llama-cpp';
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
import { EmbeddingWorkerPool, parseEmbeddingWorkers } from './llamacpp-workers';
import { EmbeddingProvider, normalizeVector, type TokenCounter } from './provider';

// Kept apart from `models/`, which the chat provider lists as chat models.
const MODELS_DIR = resolve(process.cwd(), '.cache', 'embeddings');
const log = createLogger('embedding');
// Harness only, e.g. "cuda:0,cuda:1": GPU embeddings run in one worker process per listed GPU.
const EMBEDDING_WORKERS = parseEmbeddingWorkers(process.env.RAG_EMBEDDING_WORKERS);

type Runtime = {
	fileName: string;
	device: EmbeddingDevice;
	backend: EmbeddingBackend;
	llama: Llama;
	model: LlamaModel;
	maxTokens: number;
	embed: (tokens: Token[]) => Promise<readonly number[]>;
	dispose: () => Promise<void>;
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

function usesWorkers(device: EmbeddingDevice): boolean {
	return device !== 'cpu' && EMBEDDING_WORKERS.length > 0;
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
		return this.runtime?.backend ?? null;
	}

	override embed(
		texts: string[],
		task: EmbeddingTask,
		fileName: string,
		device: EmbeddingDevice
	): Promise<Float32Array[]> {
		const prefix = catalogModel(fileName).prefixes[task];
		if (usesWorkers(device)) return this.embedOnWorkers(texts, prefix, fileName, device);

		return this.serialize(async () => {
			const runtime = await this.load(fileName, device);
			const vectors: Float32Array[] = [];
			try {
				for (const text of texts) {
					const tokens = runtime.model.tokenize(prefix + text).slice(0, runtime.maxTokens);
					vectors.push(normalizeVector(await runtime.embed(tokens)));
				}
			} catch (error) {
				await this.releaseAfterFailure(fileName);
				throw error;
			}
			return vectors;
		});
	}

	// The workers own their models, so requests from concurrent ingestions run side by side.
	private async embedOnWorkers(
		texts: string[],
		prefix: string,
		fileName: string,
		device: EmbeddingDevice
	): Promise<Float32Array[]> {
		const runtime = await this.serialize(() => this.load(fileName, device));
		try {
			return await Promise.all(
				texts.map(async (text) => {
					const tokens = runtime.model.tokenize(prefix + text).slice(0, runtime.maxTokens);
					return normalizeVector(await runtime.embed(tokens));
				})
			);
		} catch (error) {
			await this.serialize(async () => {
				if (this.runtime === runtime) await this.releaseAfterFailure(fileName);
			});
			throw error;
		}
	}

	private async releaseAfterFailure(fileName: string): Promise<void> {
		await this.release().catch((releaseError: unknown) => {
			log.warn('Embedding model failed to unload', { model: fileName }, releaseError);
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
		const durationMs = Date.now() - started;
		log.info('Embedding model ready', { backend: runtime.backend, durationMs, model: fileName });
		return runtime;
	}

	private async createRuntime(fileName: string, device: EmbeddingDevice): Promise<Runtime> {
		const { getLlama, LlamaLogLevel } = await import('node-llama-cpp');
		const workers = usesWorkers(device);
		// Error level only: llama.cpp logs a warning for every embedding otherwise.
		const llama = await getLlama({
			gpu: device === 'cpu' || workers ? false : AUTO_GPU,
			logLevel: LlamaLogLevel.error
		});

		try {
			if (device === 'gpu' && !workers && !llama.gpu) {
				throw new Error('No GPU (Vulkan or Metal) is available for embeddings.');
			}
			const modelPath = join(MODELS_DIR, fileName);
			const catalogContextSize = catalogModel(fileName).contextSize;

			if (workers) {
				// This process only tokenizes; a vocabulary-only model reports no training context.
				const model = await llama.loadModel({ modelPath, vocabOnly: true });
				const pool = await EmbeddingWorkerPool.start(EMBEDDING_WORKERS, {
					modelPath,
					contextSize: catalogContextSize,
					threads: INFERENCE_THREADS
				});
				return {
					fileName,
					device,
					llama,
					model,
					backend: EMBEDDING_WORKERS[0].gpu,
					maxTokens: pool.contextSize - 3,
					embed: (tokens) => pool.embed(tokens),
					dispose: () => pool.dispose()
				};
			}

			const model = await llama.loadModel({
				modelPath,
				gpuLayers: device === 'gpu' ? 'max' : 'auto'
			});
			const contextSize = catalogContextSize ?? model.trainContextSize;
			const context = await model.createEmbeddingContext({
				contextSize,
				batchSize: contextSize,
				threads: INFERENCE_THREADS
			});
			return {
				fileName,
				device,
				llama,
				model,
				backend: llama.gpu || 'cpu',
				// The context adds a start and end token and rejects input that fills it.
				maxTokens: contextSize - 3,
				embed: async (tokens) => (await context.getEmbeddingFor(tokens)).vector,
				dispose: () => context.dispose()
			};
		} catch (error) {
			await llama.dispose();
			throw error;
		}
	}

	private async release(): Promise<void> {
		const runtime = this.runtime;
		this.runtime = null;
		if (!runtime) return;

		await runtime.dispose();
		await runtime.model.dispose();
		await runtime.llama.dispose();
	}
}
