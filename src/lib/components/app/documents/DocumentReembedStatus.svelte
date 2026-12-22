<script lang="ts">
	import CircleAlert from '@lucide/svelte/icons/circle-alert';
	import { Button } from '#lib/components/ui/button';
	import { embeddingStore } from '#lib/stores';
	import type { ApiDocumentIngestProgress, ApiReembedStatus } from '#lib/types';
	import DocumentPendingItem from './DocumentPendingItem.svelte';

	const TITLE = 'Re-embedding documents';

	function progressOf({ completed, total }: ApiReembedStatus): ApiDocumentIngestProgress {
		return {
			percent: (completed / total) * 100,
			label: TITLE,
			message: `Embedding ${completed.toLocaleString()} of ${total.toLocaleString()} chunks`
		};
	}
</script>

{#if embeddingStore.reembed && embeddingStore.reembedding}
	<div class="dk-panel overflow-hidden rounded-lg border shadow-sm">
		<DocumentPendingItem progress={progressOf(embeddingStore.reembed)} title={TITLE} />
	</div>
{:else if embeddingStore.reembed?.error}
	<div
		class="flex items-center gap-2.5 rounded-lg border border-destructive/40 bg-destructive/10 px-3 py-2"
		role="alert"
	>
		<CircleAlert class="size-[18px] shrink-0 text-destructive" />
		<div class="grid min-w-0 flex-1 gap-0.5 text-destructive">
			<span class="text-sm font-bold">Re-embedding stopped</span>
			<span class="text-xs break-words">{embeddingStore.reembed.error}</span>
		</div>
		<Button onclick={() => void embeddingStore.retryReembed()} size="sm" variant="outline">
			Retry
		</Button>
	</div>
{/if}
