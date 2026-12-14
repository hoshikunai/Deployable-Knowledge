<script lang="ts">
	import { onMount } from 'svelte';
	import { RetrievalMode } from '#lib/enums';
	import { Button } from '#lib/components/ui/button';
	import * as ButtonGroup from '#lib/components/ui/button-group';
	import { Input } from '#lib/components/ui/input';
	import { Label } from '#lib/components/ui/label';
	import { Progress } from '#lib/components/ui/progress';
	import * as Select from '#lib/components/ui/select';
	import {
		CROSS_ENCODER_MODELS,
		HYBRID_RANKING_LABELS,
		HYBRID_RANKING_RRF,
		isHybridRanking
	} from '#lib/constants';
	import { rerankersStore, settingsStore } from '#lib/stores';
	import { formatBytes } from '#lib/utils';

	const modes = [
		{ value: RetrievalMode.SEMANTIC, label: 'Semantic' },
		{ value: RetrievalMode.BM25, label: 'Lexical' },
		{ value: RetrievalMode.HYBRID, label: 'Hybrid' }
	];

	const rankingOptions = $derived([
		{
			value: HYBRID_RANKING_RRF,
			label: `${HYBRID_RANKING_LABELS[HYBRID_RANKING_RRF].name} (default)`
		},
		...CROSS_ENCODER_MODELS.map(({ id, name, sizeBytes }) => ({
			value: id,
			label: rerankersStore.isInstalled(id) ? name : `${name} (download ${formatBytes(sizeBytes)})`
		}))
	]);
	const selectedRanking = $derived(settingsStore.config.hybridRanking);
	const isHybrid = $derived(settingsStore.config.retrievalMode === RetrievalMode.HYBRID);

	function updateRagTopK(event: Event): void {
		if (!(event.currentTarget instanceof HTMLInputElement)) return;
		const value = event.currentTarget.valueAsNumber;
		if (Number.isFinite(value)) {
			settingsStore.updateConfig({ ragTopK: Math.max(1, Math.floor(value)) });
		}
	}

	// The saved ranking stays the Select's value until a chosen cross-encoder has downloaded.
	function selectRanking(value: string): void {
		if (isHybridRanking(value)) void rerankersStore.select(value);
	}

	onMount(() => void rerankersStore.refresh());
</script>

<section class="grid gap-3">
	<ButtonGroup.Root class="w-fit" aria-label="Retrieval mode">
		{#each modes as mode (mode.value)}
			<Button
				variant={settingsStore.config.retrievalMode === mode.value ? 'default' : 'outline'}
				size="sm"
				aria-pressed={settingsStore.config.retrievalMode === mode.value}
				onclick={() => settingsStore.updateConfig({ retrievalMode: mode.value })}
			>
				{mode.label}
			</Button>
		{/each}
	</ButtonGroup.Root>
	{#if isHybrid}
		<div class="grid max-w-sm gap-2">
			<Label for="settings-hybrid-ranking">Hybrid ranking</Label>
			<Select.Root
				bind:value={() => selectedRanking, selectRanking}
				disabled={rerankersStore.downloadingId !== null}
				type="single"
			>
				<Select.Trigger class="w-full" id="settings-hybrid-ranking">
					<span class="truncate">
						{rankingOptions.find(({ value }) => value === selectedRanking)?.label}
					</span>
				</Select.Trigger>
				<Select.Content>
					{#each rankingOptions as option (option.value)}
						<Select.Item label={option.label} value={option.value} />
					{/each}
				</Select.Content>
			</Select.Root>
			{#if rerankersStore.progress}
				<div class="grid grid-cols-[minmax(0,1fr)_3rem] items-center gap-3">
					<Progress label={rerankersStore.progress.label} value={rerankersStore.progress.percent} />
					<span class="text-right text-xs tabular-nums">
						{Math.round(rerankersStore.progress.percent)}%
					</span>
				</div>
			{:else}
				<p class="m-0 text-xs text-muted-foreground">
					RRF merges the Lexical and Semantic rankings without a model. A cross-encoder replaces it.
				</p>
			{/if}
			{#if rerankersStore.error}
				<p aria-live="polite" class="m-0 text-sm text-destructive">{rerankersStore.error}</p>
			{/if}
		</div>
	{/if}
	<div class="grid max-w-52 gap-2">
		<Label for="settings-rag-top-k">Retrieved chunks</Label>
		<Input
			id="settings-rag-top-k"
			type="number"
			min="1"
			value={settingsStore.config.ragTopK}
			oninput={updateRagTopK}
		/>
	</div>
</section>
