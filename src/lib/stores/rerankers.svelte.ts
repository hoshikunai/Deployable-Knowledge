/*
 * Client state for choosing the Hybrid ranking. Reciprocal rank fusion needs no model, so it is
 * applied at once; a cross-encoder is downloaded first and only becomes the profile's ranking once
 * the download succeeds, so search never points at a model that is not on disk. If the user switches
 * profile during the download, the model stays installed but no profile's ranking changes.
 * `select` is idempotent: choosing the current ranking, or choosing while a download runs, does
 * nothing.
 */
import {
	HYBRID_RANKING_LABELS,
	HYBRID_RANKING_RRF,
	type CrossEncoderId,
	type HybridRanking
} from '#lib/constants';
import { RerankersService } from '#lib/services';
import type { ApiDocumentIngestProgress, ApiRerankerStatus } from '#lib/types';
import { settingsStore } from './settings.svelte';

function errorMessage(error: unknown, fallback: string): string {
	return error instanceof Error ? error.message : fallback;
}

class RerankersStore {
	status = $state<ApiRerankerStatus[]>([]);
	downloadingId = $state<CrossEncoderId | null>(null);
	progress = $state<ApiDocumentIngestProgress | null>(null);
	error = $state<string | null>(null);

	isInstalled(id: CrossEncoderId): boolean {
		return this.status.some((entry) => entry.id === id && entry.installed);
	}

	async refresh(): Promise<void> {
		try {
			this.status = await RerankersService.list();
		} catch (error) {
			this.error = errorMessage(error, 'Could not load the rerankers.');
		}
	}

	async select(ranking: HybridRanking): Promise<void> {
		if (this.downloadingId || settingsStore.config.hybridRanking === ranking) return;

		this.error = null;
		const profileId = settingsStore.activeProfileId;
		if (ranking !== HYBRID_RANKING_RRF && !this.isInstalled(ranking)) {
			const downloaded = await this.download(ranking);
			if (!downloaded || settingsStore.activeProfileId !== profileId) return;
		}
		settingsStore.updateConfig({ hybridRanking: ranking });
	}

	private async download(id: CrossEncoderId): Promise<boolean> {
		this.downloadingId = id;
		this.progress = {
			percent: 0,
			label: `Downloading ${HYBRID_RANKING_LABELS[id].name}`,
			message: 'Starting.'
		};
		try {
			await RerankersService.download(id, (progress) => (this.progress = progress));
			await this.refresh();
			return true;
		} catch (error) {
			this.error = errorMessage(error, 'Reranker download failed.');
			return false;
		} finally {
			this.downloadingId = null;
			this.progress = null;
		}
	}
}

export const rerankersStore = new RerankersStore();
