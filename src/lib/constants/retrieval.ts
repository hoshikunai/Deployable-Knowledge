/*
 * Each CROSS_ENCODER_MODELS entry needs a matching `CrossEncoder` registered in the server
 * cross-encoder registry.
 * Hybrid results are ordered by reciprocal rank fusion unless a cross-encoder is chosen.
 * `profiles.retrieval_mode` stores the Hybrid ranking alongside the mode, e.g. `hybrid:ettin-32m`.
 * When decoding, a cross-encoder that is no longer offered falls back to RRF; any other unknown
 * value is an error.
 */
import { RetrievalMode } from '#lib/enums';

export interface CrossEncoderModel {
	id: string;
	name: string;
	shortName: string;
	sizeBytes: number;
}

export const CROSS_ENCODER_MODELS = [
	{ id: 'ettin-32m', name: 'Ettin 32M', shortName: 'Ettin 32M', sizeBytes: 36_596_448 },
	{
		id: 'ms-marco-minilm-l6-v2',
		name: 'MS Marco MiniLM L6',
		shortName: 'MS Marco L6',
		sizeBytes: 91_705_577
	}
] as const satisfies readonly CrossEncoderModel[];

export type CrossEncoderId = (typeof CROSS_ENCODER_MODELS)[number]['id'];

export const HYBRID_RANKING_RRF = 'rrf';

export type HybridRanking = typeof HYBRID_RANKING_RRF | CrossEncoderId;

export type StoredRetrievalMode = `${RetrievalMode}` | `${RetrievalMode.HYBRID}:${CrossEncoderId}`;

export interface RetrievalSettings {
	retrievalMode: RetrievalMode;
	hybridRanking: HybridRanking;
}

const HYBRID_RANKING_SEPARATOR = ':';

export const HYBRID_RANKING_LABELS: Record<HybridRanking, { name: string; shortName: string }> = {
	[HYBRID_RANKING_RRF]: { name: 'Reciprocal rank fusion', shortName: 'RRF' },
	...(Object.fromEntries(
		CROSS_ENCODER_MODELS.map(({ id, name, shortName }) => [id, { name, shortName }])
	) as Record<CrossEncoderId, { name: string; shortName: string }>)
};

export function isHybridRanking(value: unknown): value is HybridRanking {
	if (value === HYBRID_RANKING_RRF) return true;
	return CROSS_ENCODER_MODELS.some((model) => model.id === value);
}

export function encodeRetrievalMode({
	retrievalMode,
	hybridRanking
}: RetrievalSettings): StoredRetrievalMode {
	if (retrievalMode !== RetrievalMode.HYBRID || hybridRanking === HYBRID_RANKING_RRF) {
		return retrievalMode;
	}
	return `${RetrievalMode.HYBRID}${HYBRID_RANKING_SEPARATOR}${hybridRanking}`;
}

export function decodeRetrievalMode(stored: string): RetrievalSettings {
	const [mode, ranking, ...rest] = stored.split(HYBRID_RANKING_SEPARATOR);
	const retrievalMode = Object.values(RetrievalMode).find((value) => value === mode);
	if (!retrievalMode || rest.length > 0) {
		throw new Error(`Unknown retrieval mode "${stored}".`);
	}
	if (ranking === undefined) return { retrievalMode, hybridRanking: HYBRID_RANKING_RRF };
	if (retrievalMode !== RetrievalMode.HYBRID) {
		throw new Error(`Only Hybrid retrieval takes a ranking: "${stored}".`);
	}
	return {
		retrievalMode,
		hybridRanking: isHybridRanking(ranking) ? ranking : HYBRID_RANKING_RRF
	};
}
