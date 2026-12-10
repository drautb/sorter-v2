<!--
	The colour strip on the classification channel: the eight tiles the machine
	found on C4's wall, drawn over the live picture, how each one reads now
	against the reading taken when it was found, and the checks that say whether
	the strip can be trusted. The tiles are found by the machine, not placed:
	what a person can change is the search's settings, and then search again.
	Below, the shadow recording: the strip and the piece read beside every C4
	photo, the piece's colour as the strip corrects it against the colour the
	machine chose, its switch, its exports, and the machine's own searches.
	Backend: server/routers/colour_strip.py.
-->
<script lang="ts">
	import AlertTriangle from '@lucide/svelte/icons/triangle-alert';
	import CheckCircle2 from '@lucide/svelte/icons/circle-check';
	import Download from '@lucide/svelte/icons/download';
	import XCircle from '@lucide/svelte/icons/circle-x';
	import ScanSearch from '@lucide/svelte/icons/scan-search';
	import { onMount } from 'svelte';
	import { getBackendHttpBase } from '$lib/backend';
	import CameraPicture from '$lib/components/CameraPicture.svelte';
	import Alert from '$lib/components/ui/Alert.svelte';
	import Badge from '$lib/components/ui/Badge.svelte';
	import Button from '$lib/components/ui/Button.svelte';
	import ColorChip from '$lib/components/ui/ColorChip.svelte';
	import Disclosure from '$lib/components/ui/Disclosure.svelte';
	import Input from '$lib/components/ui/Input.svelte';
	import Panel from '$lib/components/ui/Panel.svelte';
	import SettingRow from '$lib/components/ui/SettingRow.svelte';
	import Spinner from '$lib/components/ui/Spinner.svelte';
	import Switch from '$lib/components/ui/Switch.svelte';
	import {
		detectStrip,
		exportUrl,
		loadLive,
		loadRecording,
		loadStrip,
		pointsAttr,
		readingHex,
		saveStripSettings,
		setRecording,
		stripLabels,
		type StripCheck,
		type StripLive,
		type StripRecording,
		type StripSettings,
		type StripState
	} from '$lib/colour-strip/api';
	import { roleView } from '$lib/video';

	const LIVE_MS = 2000;
	const RECORDING_MS = 10000;

	const SETTINGS: { key: keyof StripSettings; label: string; unit?: string; info: string }[] = [
		{
			key: 'min_chroma',
			label: 'Colour threshold',
			info: 'How colourful a patch must be to count as the Red, Yellow, Green or Blue tile. Lower it if a coloured tile is not found.'
		},
		{
			key: 'tile_min_pct',
			label: 'Smallest tile',
			unit: '% of width',
			info: "A tile's size is the square root of its area, as a share of the picture's width."
		},
		{ key: 'tile_max_pct', label: 'Largest tile', unit: '% of width', info: 'The other end of the tile size range.' },
		{
			key: 'read_pct',
			label: 'Area read',
			unit: '%',
			info: "How much of each tile's face is read, from its middle, so no edge or gap gets in."
		},
		{
			key: 'max_unevenness',
			label: 'Most unevenness',
			info: 'The spread of brightness (0 to 255) inside a tile past which it is called uneven: glare, a shadow or an edge.'
		},
		{
			key: 'blocked_delta_e',
			label: 'Blocked at',
			unit: 'ΔE',
			info: "How far a tile's colour may move from the reading taken when the strip was found before it is called blocked."
		},
		{ key: 'frames', label: 'Frames combined', info: 'How many recent frames a search combines, so a moving piece averages out.' }
	];

	const FLAG_TEXT: Record<string, string> = {
		missing: 'No pixels',
		saturated: 'Saturated',
		uneven: 'Uneven',
		blocked: 'Blocked'
	};

	let strip = $state<StripState | null>(null);
	let live = $state<StripLive | null>(null);
	let draft = $state<StripSettings | null>(null);
	let detecting = $state(false);
	let saving = $state(false);
	let error = $state('');
	let problems = $state<string[]>([]);
	let lastSearch = $state<{ ok: boolean; seconds: number } | null>(null);
	let recording = $state<StripRecording | null>(null);
	let switching = $state(false);

	const detection = $derived(strip?.detection ?? null);
	const liveTiles = $derived(live && live.detection && !live.frame_mismatch ? live.tiles : null);
	const liveChecks = $derived<StripCheck[]>(
		live && live.detection && !live.frame_mismatch ? live.checks : (detection?.checks ?? [])
	);
	const mismatch = $derived(live && live.detection && live.frame_mismatch ? live.message : '');
	const settingsChanged = $derived(
		!!draft && !!strip && SETTINGS.some(({ key }) => Number(draft![key]) !== strip!.settings[key])
	);
	const labelPx = $derived(detection ? Math.max(12, detection.frame[0] / 110) : 12);
	const labels = $derived(detection ? stripLabels(detection, labelPx) : []);
	const labelPad = $derived(labelPx * 0.3);
	// Each name's drawn size, measured once it is on the page, for the box
	// behind it.
	const labelTexts: Record<string, SVGTextElement | undefined> = {};
	let labelBoxes = $state<Record<string, { x: number; y: number; width: number; height: number }>>({});

	$effect(() => {
		void labels;
		const frame = requestAnimationFrame(() => {
			const measured: typeof labelBoxes = {};
			for (const [name, el] of Object.entries(labelTexts)) {
				if (!el) continue;
				const b = el.getBBox();
				measured[name] = { x: b.x, y: b.y, width: b.width, height: b.height };
			}
			labelBoxes = measured;
		});
		return () => cancelAnimationFrame(frame);
	});

	function flagsOf(name: string): string[] {
		return liveTiles?.find((t) => t.name === name)?.flags ?? detection?.tile_flags[name] ?? [];
	}

	function share(n: number, of: number): string {
		return of > 0 ? `${Math.round((100 * n) / of)}%` : '–';
	}

	function foundAt(ts: number): string {
		return new Date(ts * 1000).toLocaleString();
	}

	async function refreshRecording(): Promise<void> {
		try {
			recording = await loadRecording();
		} catch {
			// Shown again on the next poll.
		}
	}

	async function switchRecording(on: boolean): Promise<void> {
		switching = true;
		error = '';
		try {
			recording = await setRecording(on);
		} catch (err) {
			error = err instanceof Error ? err.message : String(err);
		} finally {
			switching = false;
		}
	}

	async function refresh(): Promise<void> {
		try {
			strip = await loadStrip();
			draft = { ...strip.settings };
			recording = strip.recording;
		} catch (err) {
			error = err instanceof Error ? err.message : String(err);
		}
	}

	async function refreshLive(): Promise<void> {
		if (!strip?.detection) return;
		try {
			live = await loadLive();
		} catch {
			// The camera may be away for a moment; the next poll tries again.
		}
	}

	async function detect(): Promise<void> {
		detecting = true;
		error = '';
		try {
			const result = await detectStrip();
			problems = result.problems;
			lastSearch = { ok: result.ok, seconds: result.seconds };
			if (strip) strip = { ...strip, detection: result.detection };
			recording = result.recording;
			await refreshLive();
		} catch (err) {
			error = err instanceof Error ? err.message : String(err);
		} finally {
			detecting = false;
		}
	}

	async function saveAndDetect(): Promise<void> {
		if (!draft) return;
		saving = true;
		error = '';
		try {
			const values = Object.fromEntries(SETTINGS.map(({ key }) => [key, Number(draft![key])]));
			const saved = await saveStripSettings(values);
			if (strip) strip = { ...strip, settings: saved.settings };
			draft = { ...saved.settings };
		} catch (err) {
			error = err instanceof Error ? err.message : String(err);
			return;
		} finally {
			saving = false;
		}
		await detect();
	}

	onMount(() => {
		void refresh().then(refreshLive);
		const timer = setInterval(() => void refreshLive(), LIVE_MS);
		const slow = setInterval(() => void refreshRecording(), RECORDING_MS);
		return () => {
			clearInterval(timer);
			clearInterval(slow);
		};
	});
</script>

<Panel
	title="Colour strip"
	description="The eight reference tiles on the wall, found by the machine, and how they read now."
	flush
>
	{#snippet actions()}
		<Button size="sm" icon={ScanSearch} loading={detecting} onclick={() => detect()}>
			{detection ? 'Detect again' : 'Detect'}
		</Button>
	{/snippet}

	<div class="flex flex-col gap-4 px-(--pad-panel) pb-(--pad-panel)">
		{#if error}<Alert tone="danger">{error}</Alert>{/if}
		{#if problems.length > 0}
			<Alert tone="warning">
				{problems.join(' ')}
				{#if detection}The strip found before is kept.{/if}
			</Alert>
		{/if}
		{#if mismatch}<Alert tone="warning">{mismatch}</Alert>{/if}
		{#if recording?.warning}
			<Alert tone="warning">
				The machine has looked for the strip {recording.warning.failures} times in a row without finding it.
				{recording.warning.problem ?? ''}
				It tries again after {new Date(recording.warning.next_try_at * 1000).toLocaleTimeString()}.
			</Alert>
		{/if}

		<!-- The picture, on the media plane: dark in both modes. -->
		<section class="dark relative overflow-hidden rounded-panel bg-media text-ink" aria-label="Colour strip">
			<div class="relative aspect-video">
				<CameraPicture
					view={roleView('classification_channel')}
					baseUrl={getBackendHttpBase()}
					alt="Classification channel"
					class="absolute inset-0 h-full w-full"
				/>
				{#if detection}
					<!-- Drawn over the photo: categorical colours, like perception's boxes. -->
					<svg
						class="pointer-events-none absolute inset-0 h-full w-full"
						viewBox="0 0 {detection.frame[0]} {detection.frame[1]}"
						preserveAspectRatio="xMidYMid meet"
						aria-hidden="true"
					>
						{#each detection.tiles as tile (tile.name)}
							{@const flagged = flagsOf(tile.name).length > 0}
							<polygon
								points={pointsAttr(tile.box)}
								fill="none"
								stroke={flagged ? 'rgb(255 213 0)' : 'rgb(0 255 0)'}
								stroke-width={labelPx / 5}
							/>
							<polygon
								points={pointsAttr(tile.read)}
								fill="none"
								stroke="rgb(255 255 255)"
								stroke-dasharray="{labelPx / 3} {labelPx / 3}"
								stroke-width={labelPx / 8}
							/>
						{/each}
						{#each labels as label (label.name)}
							{@const box = labelBoxes[label.name]}
							<!-- A dark line under the white one, so it shows on the light rotor too. -->
							<line
								x1={label.from[0]}
								y1={label.from[1]}
								x2={label.to[0]}
								y2={label.to[1]}
								stroke="rgb(0 0 0 / 0.6)"
								stroke-width={labelPx / 4}
							/>
							<line
								x1={label.from[0]}
								y1={label.from[1]}
								x2={label.to[0]}
								y2={label.to[1]}
								stroke="rgb(255 255 255)"
								stroke-width={labelPx / 10}
							/>
							{#if box}
								<rect
									x={box.x - labelPad}
									y={box.y - labelPad}
									width={box.width + 2 * labelPad}
									height={box.height + 2 * labelPad}
									fill="rgb(0 0 0 / 0.7)"
								/>
							{/if}
							<text
								bind:this={labelTexts[label.name]}
								x={label.at[0]}
								y={label.at[1]}
								text-anchor={label.anchor}
								font-size={labelPx}
								fill="rgb(255 255 255)">{label.text}</text
							>
						{/each}
					</svg>
				{/if}
			</div>
		</section>

		{#if !strip}
			<div class="flex items-center gap-2 text-sm text-ink-muted"><Spinner size={16} /> Loading the colour strip</div>
		{:else if !detection}
			<p class="text-sm text-ink-muted">
				{detecting ? 'Looking for the strip.' : 'The strip has not been found yet. Detect it with pieces off the strip and the lamp on.'}
			</p>
		{:else}
			<div class="flex flex-wrap items-center gap-x-4 gap-y-1 text-sm text-ink-muted">
				<span>Found {foundAt(detection.found_at)}</span>
				<span class="num">{detection.frames_used} frames</span>
				<span class="num">{detection.frame[0]} x {detection.frame[1]}</span>
				{#if lastSearch}<span class="num">Last search {lastSearch.seconds.toFixed(2)} s</span>{/if}
			</div>

			<ul class="flex flex-col gap-1">
				{#each liveChecks as check (check.key)}
					<li class="flex items-start gap-2 text-sm text-ink">
						{#if check.ok}
							<CheckCircle2 size={16} class="mt-0.5 shrink-0 text-success-ink" />
						{:else}
							<AlertTriangle size={16} class="mt-0.5 shrink-0 text-warning-ink" />
						{/if}
						{check.message}
					</li>
				{/each}
			</ul>
		{/if}
	</div>

	{#if detection}
		<div class="overflow-x-auto border-t border-line">
			<table class="w-full text-sm">
				<thead class="text-left text-ink-muted">
					<tr>
						<th class="px-(--pad-panel) py-2 font-medium">Tile</th>
						<th class="px-2 py-2 font-medium">Reference</th>
						<th class="px-2 py-2 font-medium">Now</th>
						<th class="px-2 py-2 text-right font-medium">L</th>
						<th class="px-2 py-2 text-right font-medium">Spread</th>
						<th class="px-(--pad-panel) py-2 font-medium">Flags</th>
					</tr>
				</thead>
				<tbody class="divide-y divide-line">
					{#each detection.tiles as tile, i (tile.name)}
						{@const ref = detection.reference[i]}
						{@const now = liveTiles?.[i]?.reading ?? null}
						<tr>
							<td class="px-(--pad-panel) py-2 text-ink">{tile.name}</td>
							<td class="px-2 py-2"><ColorChip name={readingHex(ref)} rgb={readingHex(ref)} class="num" /></td>
							<td class="px-2 py-2">
								{#if now}<ColorChip name={readingHex(now)} rgb={readingHex(now)} class="num" />{:else}<span class="text-ink-muted">–</span>{/if}
							</td>
							<td class="num px-2 py-2 text-right">{(now ?? ref).lab[0].toFixed(1)}</td>
							<td class="num px-2 py-2 text-right">{(now ?? ref).spread.toFixed(1)}</td>
							<td class="px-(--pad-panel) py-2">
								<span class="flex flex-wrap gap-1">
									{#each flagsOf(tile.name) as flag (flag)}
										<Badge tone={flag === 'missing' ? 'danger' : 'warning'}>{FLAG_TEXT[flag] ?? flag}</Badge>
									{/each}
								</span>
							</td>
						</tr>
					{/each}
				</tbody>
			</table>
		</div>
	{/if}

	{#if recording}
		<div class="divide-y divide-line border-t border-line">
			<SettingRow
				label="Record readings"
				info="Beside every photo C4 takes, how the strip's tiles and the piece read in that same frame, kept on this machine to compare with the colour it chose. Nothing is sent anywhere."
				help={recording.enabled && !detection ? 'Starts once the strip is found.' : undefined}
			>
				<Switch
					label="Record readings"
					checked={recording.enabled}
					disabled={switching}
					onchange={(on) => void switchRecording(on)}
				/>
			</SettingRow>
			<div class="flex flex-wrap items-center gap-x-4 gap-y-2 px-(--pad-panel) py-3 text-sm">
				<span class="text-ink">
					<span class="num">{recording.readings ?? '–'}</span> readings kept
				</span>
				{#if recording.dropped > 0}
					<span class="text-ink-muted"><span class="num">{recording.dropped}</span> skipped while busy</span>
				{/if}
				{#if recording.errors > 0}
					<span class="text-warning-ink" title={recording.last_error ?? ''}>
						<span class="num">{recording.errors}</span> failed
					</span>
				{/if}
				{#if recording.agreement && recording.agreement.compared > 0}
					{@const a = recording.agreement}
					<span class="text-ink">
						Same colour as the machine on <span class="num">{a.agree}</span> of
						<span class="num">{a.compared}</span> pieces (<span class="num">{share(a.agree, a.compared)}</span>)
					</span>
					{#if a.corrected > 0}
						<span class="text-ink">
							and a person's correction on <span class="num">{a.agree_corrected}</span> of
							<span class="num">{a.corrected}</span>
						</span>
					{/if}
				{/if}
				<span class="ml-auto flex gap-2">
					<Button size="sm" icon={Download} href={exportUrl('csv')} download>CSV</Button>
					<Button size="sm" icon={Download} href={exportUrl('jsonl')} download>JSON lines</Button>
				</span>
			</div>
			{#if recording.palette === 0}
				<div class="px-(--pad-panel) py-3">
					<Alert tone="info">
						Readings are kept, but no colour is guessed until the machine has the BrickLink palette. It is saved
						the first time Hive answers, and used from then on without Hive.
					</Alert>
				</div>
			{/if}
			<Disclosure
				title="Searches"
				help="The latest searches, by hand or by the machine when the tiles stop reading as they did."
			>
				{#if recording.searches.length === 0}
					<p class="px-(--pad-panel) text-sm text-ink-muted">None yet.</p>
				{:else}
					<ul class="flex flex-col gap-2 px-(--pad-panel)">
						{#each recording.searches as search (search.at)}
							<li class="flex items-start gap-2 text-sm">
								{#if search.ok}
									<CheckCircle2 size={16} class="mt-0.5 shrink-0 text-success-ink" />
								{:else}
									<XCircle size={16} class="mt-0.5 shrink-0 text-danger-ink" />
								{/if}
								<span class="flex flex-col">
									<span class="text-ink">
										<span class="num">{foundAt(search.at)}</span>,
										{search.trigger === 'manual' ? 'by hand' : search.trigger}
									</span>
									{#if !search.ok && search.problem}<span class="text-ink-muted">{search.problem}</span>{/if}
								</span>
							</li>
						{/each}
					</ul>
				{/if}
			</Disclosure>
		</div>
	{/if}

	{#if strip && draft}
		<div class="border-t border-line">
			<Disclosure title="Detection settings" help="Most machines never need these.">
				<div class="divide-y divide-line">
					{#each SETTINGS as setting (setting.key)}
						{@const spec = strip.setting_specs[setting.key]}
						<SettingRow
							label={setting.label}
							info={setting.info}
							for="strip-{setting.key}"
							changed={Number(draft[setting.key]) !== spec.default}
							defaultText={`Reset to ${spec.default}`}
							onreset={() => (draft![setting.key] = spec.default)}
						>
							<Input
								id="strip-{setting.key}"
								type="number"
								size="sm"
								min={spec.low}
								max={spec.high}
								step={spec.integer ? 1 : 0.1}
								unit={setting.unit}
								bind:value={draft[setting.key]}
								class="w-36"
							/>
						</SettingRow>
					{/each}
				</div>
				<div class="flex justify-end gap-2 px-(--pad-panel) pt-2">
					<Button
						variant="ghost"
						disabled={!settingsChanged || saving}
						onclick={() => (draft = strip ? { ...strip.settings } : draft)}>Discard</Button
					>
					<Button variant="primary" loading={saving || detecting} disabled={!settingsChanged} onclick={() => saveAndDetect()}>
						Save and detect
					</Button>
				</div>
			</Disclosure>
		</div>
	{/if}
</Panel>
