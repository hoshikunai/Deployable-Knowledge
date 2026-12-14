/*
 * Cross-encoders that can replace reciprocal rank fusion for Hybrid search.
 * GET lists each catalog entry with whether its files are on disk; POST { id } downloads and loads
 * one, streaming progress as NDJSON. Only one reranker download runs at a time.
 */
import { error } from '@sveltejs/kit';
import { CROSS_ENCODER_MODELS } from '#lib/constants';
import {
	getPreparingCrossEncoder,
	listCrossEncoderStatus,
	prepareCrossEncoder
} from '#lib/server/rag/search/cross-encoders/registry';
import { modelDownloadResponse } from '#lib/server/utils/model-download-response';
import type { RequestHandler } from './$types';

export const GET: RequestHandler = () => Response.json(listCrossEncoderStatus());

export const POST: RequestHandler = async ({ request }) => {
	const body = (await request.json().catch(() => null)) as { id?: unknown } | null;
	const model = CROSS_ENCODER_MODELS.find(({ id }) => id === body?.id);
	if (!model) throw error(400, 'Unknown reranker.');
	if (getPreparingCrossEncoder()) throw error(409, 'A reranker download is already running.');

	return modelDownloadResponse('Reranker download', (onProgress) =>
		prepareCrossEncoder(model.id, onProgress)
	);
};
