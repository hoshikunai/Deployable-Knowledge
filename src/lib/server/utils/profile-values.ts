import { error } from '@sveltejs/kit';
import { HYBRID_RANKING_RRF, isHybridRanking, type RetrievalSettings } from '#lib/constants';
import { RetrievalMode } from '#lib/enums';
import type { LlamaGpuMode } from '#lib/types';

const GPU_MODES: readonly LlamaGpuMode[] = ['auto', 'cpu', 'vulkan'];

export function sanitizeGpuMode(value: unknown): LlamaGpuMode {
	return GPU_MODES.includes(value as LlamaGpuMode) ? (value as LlamaGpuMode) : 'auto';
}

// A request may leave out the Hybrid ranking, which then stays RRF; any value it sends must be known.
export function readRetrievalSettings(body: {
	retrievalMode?: unknown;
	hybridRanking?: unknown;
}): RetrievalSettings {
	const retrievalMode = Object.values(RetrievalMode).find((mode) => mode === body.retrievalMode);
	if (!retrievalMode) throw error(400, 'Unknown retrieval mode');

	const hybridRanking = body.hybridRanking ?? HYBRID_RANKING_RRF;
	if (!isHybridRanking(hybridRanking)) throw error(400, 'Unknown Hybrid ranking');

	return { retrievalMode, hybridRanking };
}
