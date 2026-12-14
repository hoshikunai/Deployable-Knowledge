/*
 * HTTP access to the cross-encoders that can replace reciprocal rank fusion for Hybrid search:
 * their installed status, and a streamed download that reports progress until the model is loaded.
 */
import { API_RERANKERS, type CrossEncoderId } from '#lib/constants';
import type { ApiDocumentIngestProgress, ApiRerankerStatus } from '#lib/types';
import { apiFetch } from '#lib/utils';
import { streamModelDownload } from './model-download';

export class RerankersService {
	static list() {
		return apiFetch<ApiRerankerStatus[]>(API_RERANKERS);
	}

	static download(
		id: CrossEncoderId,
		onProgress: (progress: ApiDocumentIngestProgress) => void
	): Promise<void> {
		return streamModelDownload(API_RERANKERS, { id }, 'Downloading reranker', onProgress);
	}
}
