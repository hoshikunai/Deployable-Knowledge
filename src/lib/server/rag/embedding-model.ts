import { setImmediate as yieldEventLoop } from 'node:timers/promises';
import {
	DEFAULT_EMBEDDING_SETTINGS,
	LOCAL_MODEL_PROVIDER_ID,
	type EmbeddingTask
} from '#lib/constants';
import type { EmbeddingSettings } from '#lib/types';
import { getEmbeddingSettings, setEmbeddingSettings } from '#lib/server/database/app-state';
import type { EmbeddingProvider } from '#lib/server/embeddings/provider';
import { BENCHMARK_LLAMACPP_EMBEDDING_MODELS } from '#lib/server/embeddings/llamacpp';
import {
	benchmarkEmbeddingProvider,
	findEmbeddingProvider,
	localEmbeddingProvider
} from '#lib/server/embeddings/registry';
import { BENCHMARK_EMBEDDING_MODELS } from '#lib/server/embeddings/transformers';

const EMBEDDING_BATCH_SIZE = 16;
const BENCHMARK_EMBEDDING_MODEL = process.env.RAG_EMBEDDING_MODEL?.trim() || null;

type ActiveEmbedding = {
	provider: EmbeddingProvider;
	settings: EmbeddingSettings;
	key: string;
};

export type EmbeddingBatch = {
	key: string;
	vectors: Float32Array[];
};

let cachedSettings: Promise<EmbeddingSettings> | undefined;

export function getCurrentEmbeddingSettings(): Promise<EmbeddingSettings> {
	cachedSettings ??= getEmbeddingSettings().catch((error) => {
		cachedSettings = undefined;
		throw error;
	});
	return cachedSettings;
}

async function benchmarkEmbedding(model: string): Promise<ActiveEmbedding> {
	const gguf = BENCHMARK_LLAMACPP_EMBEDDING_MODELS.find((candidate) => candidate.id === model);
	if (gguf) {
		// The copy's app_state keeps the app's model and supplies only the device.
		const { device } = await getCurrentEmbeddingSettings();
		return {
			provider: localEmbeddingProvider,
			settings: { provider: LOCAL_MODEL_PROVIDER_ID, model: gguf.fileName, device },
			key: `${LOCAL_MODEL_PROVIDER_ID}/${gguf.fileName}`
		};
	}

	if (!BENCHMARK_EMBEDDING_MODELS.some((candidate) => candidate.id === model)) {
		const known = [...BENCHMARK_LLAMACPP_EMBEDDING_MODELS, ...BENCHMARK_EMBEDDING_MODELS]
			.map((candidate) => candidate.id)
			.join(', ');
		throw new Error(`RAG_EMBEDDING_MODEL "${model}" is not registered (known: ${known}).`);
	}

	const provider = benchmarkEmbeddingProvider;
	return {
		provider,
		settings: { provider: provider.id, model, device: 'cpu' },
		key: `${provider.id}/${model}`
	};
}

export async function getActiveEmbedding(): Promise<ActiveEmbedding> {
	if (BENCHMARK_EMBEDDING_MODEL) return benchmarkEmbedding(BENCHMARK_EMBEDDING_MODEL);

	const current = await getCurrentEmbeddingSettings();
	const provider = await findEmbeddingProvider(current.provider);
	if (!provider) throw new Error('The embedding provider no longer exists.');

	return { provider, settings: current, key: `${provider.id}/${current.model}` };
}

export async function updateEmbeddingSettings(next: EmbeddingSettings): Promise<void> {
	const previous = await getCurrentEmbeddingSettings();
	await setEmbeddingSettings(next);
	cachedSettings = Promise.resolve(next);
	await (await findEmbeddingProvider(previous.provider))?.unload();
}

export async function resetEmbeddingProvider(providerId: string): Promise<void> {
	const current = await getCurrentEmbeddingSettings();
	if (current.provider === providerId) await updateEmbeddingSettings(DEFAULT_EMBEDDING_SETTINGS);
}

export async function isEmbeddingModelInstalled(): Promise<boolean> {
	const { provider, settings } = await getActiveEmbedding();
	return provider.isInstalled(settings.model);
}

export async function embedTexts(
	texts: string[],
	task: EmbeddingTask,
	options: {
		onProgress?: (current: number, total: number) => void;
		localOnly?: boolean;
	} = {}
): Promise<EmbeddingBatch> {
	const { provider, settings, key } = await getActiveEmbedding();
	if (options.localOnly && provider.id !== LOCAL_MODEL_PROVIDER_ID) {
		throw new Error('Local-only documents can only be embedded with llama.cpp.');
	}
	const { onProgress } = options;
	const vectors: Float32Array[] = [];

	for (let index = 0; index < texts.length; index += EMBEDDING_BATCH_SIZE) {
		const batch = texts.slice(index, index + EMBEDDING_BATCH_SIZE);
		vectors.push(...(await provider.embed(batch, task, settings.model, settings.device)));
		onProgress?.(Math.min(index + EMBEDDING_BATCH_SIZE, texts.length), texts.length);
		await yieldEventLoop();
	}

	return { key, vectors };
}
