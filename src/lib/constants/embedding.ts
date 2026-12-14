import { LOCAL_MODEL_PROVIDER_ID, type DownloadableModel } from './local-models';

export const EMBEDDING_DEVICES = ['auto', 'cpu', 'gpu'] as const;

export type EmbeddingDevice = (typeof EMBEDDING_DEVICES)[number];
export type EmbeddingTask = 'search_document' | 'search_query';

export interface LocalEmbeddingModel extends DownloadableModel {
	prefixes: Record<EmbeddingTask, string>;
	// Overrides the window the GGUF declares when that is larger than any machine can allocate.
	contextSize?: number;
}

const NOMIC_EMBED_TEXT_FILE_NAME = 'nomic-embed-text-v1.5.Q8_0.gguf';

export const LOCAL_EMBEDDING_MODELS: readonly LocalEmbeddingModel[] = [
	{
		name: 'EmbeddingGemma 2',
		vendor: 'Google',
		description:
			'Multilingual text embeddings with stronger retrieval quality. Runs on the GPU when one is available.',
		icon: 'gemma',
		repo: 'ggml-org/embeddinggemma-2-GGUF',
		fileName: 'embeddinggemma-2-Q8_0.gguf',
		license: 'Apache 2.0',
		licenseUrl: 'https://huggingface.co/google/embeddinggemma-2',
		// The GGUF declares the base model's 262,144-token window.
		contextSize: 2048,
		prefixes: {
			search_document: 'title: none | text: ',
			search_query: 'task: search result | query: '
		}
	},
	{
		name: 'Nomic Embed Text v1.5',
		vendor: 'Nomic AI',
		description: 'Fast general-purpose English embeddings. Runs on the GPU when one is available.',
		icon: 'nomic',
		repo: 'nomic-ai/nomic-embed-text-v1.5-GGUF',
		fileName: NOMIC_EMBED_TEXT_FILE_NAME,
		license: 'Apache 2.0',
		licenseUrl: 'https://huggingface.co/nomic-ai/nomic-embed-text-v1.5',
		prefixes: { search_document: 'search_document: ', search_query: 'search_query: ' }
	}
];

export const DEFAULT_EMBEDDING_SETTINGS = {
	provider: LOCAL_MODEL_PROVIDER_ID,
	model: LOCAL_EMBEDDING_MODELS[0].fileName,
	device: 'auto'
} as const satisfies { provider: string; model: string; device: EmbeddingDevice };

// The `app_state.embedding_model` column default predates EmbeddingGemma 2 and stays Nomic so the
// schema does not change. The app never relies on it: new `app_state` rows are written with
// `DEFAULT_EMBEDDING_SETTINGS`.
export const APP_STATE_EMBEDDING_MODEL_COLUMN_DEFAULT = NOMIC_EMBED_TEXT_FILE_NAME;

export function findLocalEmbeddingModel(fileName: string): LocalEmbeddingModel | undefined {
	return LOCAL_EMBEDDING_MODELS.find((model) => model.fileName === fileName);
}
