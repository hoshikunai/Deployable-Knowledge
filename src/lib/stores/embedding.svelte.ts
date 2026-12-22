import { EmbeddingService, ProvidersService } from '#lib/services';
import type {
	ApiDocumentIngestProgress,
	ApiEmbeddingStatus,
	ApiReembedStatus,
	EmbeddingSettings
} from '#lib/types';

const REEMBED_POLL_INTERVAL_MS = 1_000;

function errorMessage(error: unknown, fallback: string): string {
	return error instanceof Error ? error.message : fallback;
}

class EmbeddingStore {
	private tracking = false;
	private trackRequested = false;

	status = $state<ApiEmbeddingStatus | null>(null);
	remoteModels = $state<string[]>([]);
	saving = $state(false);
	downloadingFile = $state<string | null>(null);
	progress = $state<ApiDocumentIngestProgress | null>(null);
	error = $state<string | null>(null);
	reembed = $state<ApiReembedStatus | null>(null);
	/** False during a pass that has nothing to re-embed. */
	readonly reembedding = $derived(
		this.reembed !== null && this.reembed.running && this.reembed.total > 0
	);
	readonly semanticIncomplete = $derived(this.reembedding || Boolean(this.reembed?.error));

	async refresh(): Promise<void> {
		try {
			this.status = await EmbeddingService.getStatus();
		} catch (error) {
			this.error = errorMessage(error, 'Could not load the embedding settings.');
		}
	}

	/** Follows a re-embed until it ends. A call while already following makes it check once more. */
	async trackReembed(): Promise<void> {
		this.trackRequested = true;
		if (this.tracking) return;

		this.tracking = true;
		let followed = false;
		try {
			while (this.trackRequested) {
				this.trackRequested = false;
				this.reembed = await EmbeddingService.getReembedStatus();
				if (!this.reembed.running) continue;

				followed = true;
				this.trackRequested = true;
				await new Promise((resolve) => setTimeout(resolve, REEMBED_POLL_INTERVAL_MS));
			}
		} catch (error) {
			this.reembed = null;
			this.error = errorMessage(error, 'Could not follow the re-embedding progress.');
		} finally {
			this.tracking = false;
		}
		if (followed && this.status) await this.refresh();
	}

	async retryReembed(): Promise<void> {
		try {
			this.reembed = await EmbeddingService.retryReembed();
			await this.trackReembed();
		} catch (error) {
			this.error = errorMessage(error, 'Could not restart re-embedding.');
		}
	}

	async download(fileName: string): Promise<void> {
		if (this.downloadingFile) return;

		this.downloadingFile = fileName;
		this.error = null;
		this.progress = { percent: 0, label: 'Downloading embedding model', message: 'Starting.' };
		try {
			await EmbeddingService.download(fileName, (progress) => (this.progress = progress));
			void this.trackReembed();
			await this.refresh();
		} catch (error) {
			this.error = errorMessage(error, 'Embedding model download failed.');
		} finally {
			this.downloadingFile = null;
			this.progress = null;
		}
	}

	async remove(fileName: string): Promise<void> {
		this.error = null;
		try {
			await EmbeddingService.remove(fileName);
			await this.refresh();
		} catch (error) {
			this.error = errorMessage(error, 'Could not delete the embedding model.');
		}
	}

	async update(changes: Partial<EmbeddingSettings>): Promise<void> {
		if (!this.status || this.saving) return;

		const current = this.status.settings;
		const next = { ...current, ...changes };
		if (
			next.provider === current.provider &&
			next.model === current.model &&
			next.device === current.device
		) {
			return;
		}

		this.saving = true;
		this.error = null;
		try {
			this.status = await EmbeddingService.update(next);
			void this.trackReembed();
		} catch (error) {
			this.error = errorMessage(error, 'Could not change the embedding model.');
			return;
		} finally {
			this.saving = false;
		}
		if (!this.status.ready) await this.download(next.model);
	}

	async loadRemoteModels(providerId: string): Promise<void> {
		this.remoteModels = [];
		try {
			this.remoteModels = await ProvidersService.listModels(providerId);
		} catch (error) {
			this.error = errorMessage(error, 'Could not list the provider models.');
		}
	}
}

export const embeddingStore = new EmbeddingStore();
