import { HYBRID_RANKING_RRF, type HybridRanking } from '#lib/constants';
import { searchSemantic } from './semantic-search';
import { searchBm25 } from './bm25-search';
import { findCrossEncoder } from './cross-encoders/registry';
import { rerankCandidates } from './cross-rerank';
import { fuseRankings } from './rrf-fusion';
import {
	type ScoredSearchMatch,
	type SearchMatchBase,
	type SearchOptionsBase,
	type SearchResult
} from './search-shared';

type HybridSearchOptions = SearchOptionsBase & {
	hybridRanking: HybridRanking;
};

type SearchMethodResults = {
	query: string;
	semantic: SearchMatchBase[];
	bm25: SearchMatchBase[];
	hybrid: SearchMatchBase[];
};

function withoutScore(match: ScoredSearchMatch): SearchMatchBase {
	const { score: _score, ...chunk } = match;
	return chunk;
}

async function rerankWithCrossEncoder(
	query: string,
	candidates: SearchMatchBase[],
	hybridRanking: Exclude<HybridRanking, typeof HYBRID_RANKING_RRF>
): Promise<ScoredSearchMatch[]> {
	const byChunkId = new Map<string, SearchMatchBase>();
	for (const match of candidates) {
		if (!byChunkId.has(match.chunkId)) byChunkId.set(match.chunkId, match);
	}

	const ranked = await rerankCandidates(
		query,
		[...byChunkId.values()].map(({ chunkId, content }) => ({ chunkId, content })),
		findCrossEncoder(hybridRanking)
	);
	return ranked.flatMap(({ chunkId, relevance }) => {
		const match = byChunkId.get(chunkId);
		return match ? [{ ...match, score: relevance }] : [];
	});
}

async function collectMethodResults({ hybridRanking, ...options }: HybridSearchOptions): Promise<{
	query: string;
	semantic: SearchMatchBase[];
	bm25: SearchMatchBase[];
	hybridScored: ScoredSearchMatch[];
}> {
	const query = options.query.trim();
	const topK = Math.max(0, Math.floor(options.topK ?? 10));

	if (!query || topK === 0) {
		return { query, semantic: [], bm25: [], hybridScored: [] };
	}

	const sharedOptions = {
		...options,
		query,
		topK: topK * 2
	};
	const [semanticSearch, bm25Search] = await Promise.all([
		searchSemantic(sharedOptions),
		searchBm25(sharedOptions)
	]);
	const semantic = semanticSearch.results.map(withoutScore);
	const bm25 = bm25Search.results.map(withoutScore);

	const hybridScored =
		hybridRanking === HYBRID_RANKING_RRF
			? fuseRankings(semantic, bm25)
			: await rerankWithCrossEncoder(query, [...semantic, ...bm25], hybridRanking);

	return {
		query,
		semantic: semantic.slice(0, topK),
		bm25: bm25.slice(0, topK),
		hybridScored: hybridScored.slice(0, topK)
	};
}

export async function searchAllMethods(options: HybridSearchOptions): Promise<SearchMethodResults> {
	const search = await collectMethodResults(options);
	return {
		query: search.query,
		semantic: search.semantic,
		bm25: search.bm25,
		hybrid: search.hybridScored.map(withoutScore)
	};
}

export async function searchHybrid(
	options: HybridSearchOptions
): Promise<SearchResult<ScoredSearchMatch>> {
	const search = await collectMethodResults(options);
	return {
		query: search.query,
		results: search.hybridScored
	};
}
