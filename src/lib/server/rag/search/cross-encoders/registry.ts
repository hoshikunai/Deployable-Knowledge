import { CROSS_ENCODER_MODELS, type CrossEncoderId } from '#lib/constants';
import type { ApiRerankerStatus } from '#lib/types';
import type { DownloadProgressHandler } from '#lib/server/utils/download-progress';
import { Ettin } from './ettin';
import { MsMarco } from './ms-marco';
import type { CrossEncoder } from './cross-encoder';

// One implementation per catalog entry, so adding a cross-encoder fails type checking until both exist.
const crossEncoders: Record<CrossEncoderId, CrossEncoder> = {
	'ettin-32m': new Ettin(),
	'ms-marco-minilm-l6-v2': new MsMarco()
};

export function findCrossEncoder(id: CrossEncoderId): CrossEncoder {
	return crossEncoders[id];
}

let preparingId: CrossEncoderId | null = null;

export function getPreparingCrossEncoder(): CrossEncoderId | null {
	return preparingId;
}

export function listCrossEncoderStatus(): ApiRerankerStatus[] {
	return CROSS_ENCODER_MODELS.map(({ id }) => ({ id, installed: crossEncoders[id].isInstalled() }));
}

export async function prepareCrossEncoder(
	id: CrossEncoderId,
	onProgress: DownloadProgressHandler
): Promise<void> {
	if (preparingId) throw new Error('A reranker download is already running.');

	preparingId = id;
	try {
		await crossEncoders[id].prepare(onProgress);
	} finally {
		preparingId = null;
	}
}
