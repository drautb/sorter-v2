<!--
	What the colour strip made of one piece, beside its other predictions: the
	colour it guesses over all the photos against the piece's colour (a
	person's correction, else the machine's), and per photo the piece as the
	camera saw it, as the strip's tiles in that frame correct it, the nearest
	colours, and why a photo has no guess. Recorded in shadow: it never sets
	a piece's colour. Backend: colour_strip.readings.forPiece.
-->
<script lang="ts">
	import Badge from '$lib/components/ui/Badge.svelte';
	import ColorChip from '$lib/components/ui/ColorChip.svelte';
	import ImageZoom from '$lib/components/ui/ImageZoom.svelte';
	import Panel from '$lib/components/ui/Panel.svelte';
	import { findLegoColor, type PieceColourStrip, type PieceSummary } from '$lib/pieces';

	let {
		strip,
		summary,
		photoSrc,
		onZoom
	}: {
		strip: PieceColourStrip;
		summary: PieceSummary | null;
		photoSrc: (seq: number) => string | null;
		onZoom: (src: string, label: string) => void;
	} = $props();

	const pieceColour = $derived(summary?.color_corrected_id ?? summary?.color_id ?? null);
	const corrected = $derived(summary?.color_corrected_id != null);
	const best = $derived(strip.guess?.top[0] ?? null);
	const agrees = $derived(best != null && pieceColour != null && String(best.id) === pieceColour);
	const known = $derived(pieceColour != null && /^[1-9]\d*$/.test(pieceColour));
	const pieceLego = $derived(findLegoColor(pieceColour, corrected ? null : (summary?.color_name ?? null)));
	const guessed = $derived(strip.photos.filter((p) => p.top.length > 0).length);

	function hex(rgb: [number, number, number] | null): string | null {
		if (!rgb) return null;
		return rgb.map((v) => Math.max(0, Math.min(255, Math.round(v))).toString(16).padStart(2, '0')).join('');
	}

	function photoLabel(seq: number): string {
		return `Burst ${seq + 1}`;
	}
</script>

<Panel
	title="Colour strip"
	description="The piece's colour, corrected by the strip's tiles in the same frame. Recorded in shadow: it never sets the colour."
	flush
>
	<div class="flex flex-col gap-3 px-(--pad-panel) pb-3">
		{#if strip.guess && best}
			<div class="flex flex-wrap items-center gap-x-6 gap-y-2 text-sm">
				<span class="flex items-center gap-2">
					<span class="label">Guess</span>
					<ColorChip name={best.name} rgb={best.rgb} class="text-ink" />
					{#if known}
						{#if agrees}<Badge tone="success">Agrees</Badge>{:else}<Badge tone="warning">Disagrees</Badge>{/if}
					{/if}
				</span>
				{#if pieceColour}
					<span class="flex items-center gap-2">
						<span class="label">{corrected ? 'Corrected to' : 'Machine chose'}</span>
						{#if pieceLego}
							<ColorChip name={pieceLego.name} rgb={pieceLego.hex} class="text-ink" />
						{:else}
							<span class="text-ink">{summary?.color_name ?? pieceColour}</span>
						{/if}
					</span>
				{/if}
				{#if strip.guess.top.length > 1}
					<span class="flex items-center gap-2">
						<span class="label">Then</span>
						{#each strip.guess.top.slice(1) as c (c.id)}
							<ColorChip name={c.name} rgb={c.rgb} class="text-ink-muted" />
						{/each}
					</span>
				{/if}
			</div>
			<p class="text-sm text-ink-muted">
				From <span class="num">{strip.guess.photos}</span> of
				<span class="num">{strip.photos.length}</span> photos: the median of their corrected colours,
				<span class="num">{best.distance.toFixed(1)}</span> from {best.name}.
			</p>
		{:else}
			<p class="text-sm text-ink-muted">
				No guess: none of the <span class="num">{strip.photos.length}</span> photos gave one. Each photo
				below says why.
			</p>
		{/if}
	</div>

	<div class="overflow-x-auto border-t border-line">
		<table class="w-full text-sm">
			<thead class="text-left text-ink-muted">
				<tr>
					<th class="px-(--pad-panel) py-2 font-medium">Photo</th>
					<th class="px-2 py-2 font-medium">Seen</th>
					<th class="px-2 py-2 font-medium">Corrected</th>
					<th class="px-2 py-2 font-medium">Nearest</th>
					<th class="px-2 py-2 text-right font-medium">Distance</th>
					<th class="px-(--pad-panel) py-2 font-medium">Correction</th>
				</tr>
			</thead>
			<tbody class="divide-y divide-line">
				{#each strip.photos as photo (photo.seq)}
					{@const src = photoSrc(photo.seq)}
					{@const near = photo.top[0] ?? null}
					<tr class="align-top">
						<td class="px-(--pad-panel) py-2">
							<span class="flex items-center gap-2">
								{#if src}
									<ImageZoom {src} label={photoLabel(photo.seq)}>
										<button
											type="button"
											class="rounded-item p-0.5 transition-colors hover:bg-hover"
											aria-label={photoLabel(photo.seq)}
											onclick={() => onZoom(src, photoLabel(photo.seq))}
										>
											<img {src} alt="" class="size-8 rounded-item object-contain" loading="lazy" />
										</button>
									</ImageZoom>
								{/if}
								<span class="text-ink">{photoLabel(photo.seq)}</span>
							</span>
						</td>
						<td class="px-2 py-2">
							{#if photo.seen}<ColorChip name={hex(photo.seen)} rgb={hex(photo.seen)} class="num" />{:else}<span
									class="text-ink-muted">–</span
								>{/if}
						</td>
						<td class="px-2 py-2">
							{#if photo.corrected}<ColorChip name={hex(photo.corrected)} rgb={hex(photo.corrected)} class="num" />{:else}<span
									class="text-ink-muted">–</span
								>{/if}
						</td>
						<td class="px-2 py-2">
							{#if near}
								<ColorChip name={near.name} rgb={near.rgb} class="text-ink" />
							{:else}
								<span class="text-ink-muted">{photo.note ?? 'No guess'}</span>
							{/if}
						</td>
						<td class="num px-2 py-2 text-right">{near ? near.distance.toFixed(1) : ''}</td>
						<td class="px-(--pad-panel) py-2 text-ink-muted">
							{#if photo.fit}
								{#if photo.fit.kind === 'curve'}
									<span class="num">{photo.fit.tiles}</span> greys{#if photo.fit.error != null}, colours
										<span class="num">{photo.fit.error.toFixed(1)}</span> off{/if}
								{:else}
									<span class="num">{photo.fit.tiles}</span> tiles{photo.fit.kind === 'gain' ? ', per channel' : ''}{#if photo.fit.error != null},
										<span class="num">{photo.fit.error.toFixed(1)}</span> off{/if}
								{/if}
							{:else}
								None
							{/if}
							{#if photo.bad_tiles > 0}
								<span class="num">· {photo.bad_tiles}</span> blocked or missing
							{/if}
						</td>
					</tr>
				{/each}
			</tbody>
		</table>
	</div>
</Panel>
