/*
 * Reciprocal rank fusion merges the semantic and BM25 rankings without a model: each list adds
 * 1 / (RRF_RANK_CONSTANT + rank) for every chunk it returns, with ranks counted from 1 and a
 * repeated chunk counted once per list. Both lists weigh the same.
 * The score is divided by the best possible score (rank 1 in both lists), so it falls in [0, 1]:
 * 1 is first in both lists, 0.5 is first in only one, and about 0.75 or more means both lists
 * returned the chunk.
 * Ties keep a fixed order: the higher fused score, then the better single rank, then the lower rank
 * sum, then the chunk id.
 */
import type { ScoredSearchMatch, SearchMatchBase } from './search-shared';

const RRF_RANK_CONSTANT = 60;
const RANKING_COUNT = 2;
const MAX_RRF_SCORE = RANKING_COUNT / (RRF_RANK_CONSTANT + 1);

type FusionCandidate = {
	match: SearchMatchBase;
	ranks: number[];
	score: number;
};

function addRanking(
	candidates: Map<string, FusionCandidate>,
	ranking: readonly SearchMatchBase[]
): void {
	const seen = new Set<string>();
	for (const match of ranking) {
		if (seen.has(match.chunkId)) continue;
		seen.add(match.chunkId);

		const rank = seen.size;
		const candidate = candidates.get(match.chunkId) ?? { match, ranks: [], score: 0 };
		candidate.ranks.push(rank);
		candidate.score += 1 / (RRF_RANK_CONSTANT + rank);
		candidates.set(match.chunkId, candidate);
	}
}

function compareCandidates(left: FusionCandidate, right: FusionCandidate): number {
	const byScore = right.score - left.score;
	if (byScore !== 0) return byScore;

	const byBestRank = Math.min(...left.ranks) - Math.min(...right.ranks);
	if (byBestRank !== 0) return byBestRank;

	const sum = (ranks: number[]) => ranks.reduce((total, rank) => total + rank, 0);
	const byRankSum = sum(left.ranks) - sum(right.ranks);
	if (byRankSum !== 0) return byRankSum;

	if (left.match.chunkId < right.match.chunkId) return -1;
	return left.match.chunkId > right.match.chunkId ? 1 : 0;
}

export function fuseRankings(
	semantic: readonly SearchMatchBase[],
	bm25: readonly SearchMatchBase[]
): ScoredSearchMatch[] {
	const candidates = new Map<string, FusionCandidate>();
	addRanking(candidates, semantic);
	addRanking(candidates, bm25);

	return [...candidates.values()]
		.sort(compareCandidates)
		.map(({ match, score }) => ({ ...match, score: score / MAX_RRF_SCORE }));
}
