<script lang="ts">
	import { getBackendHttpBase } from '$lib/backend';
	import Alert from '$lib/components/ui/Alert.svelte';
	import Badge from '$lib/components/ui/Badge.svelte';
	import PageHeader from '$lib/components/ui/PageHeader.svelte';
	import Panel from '$lib/components/ui/Panel.svelte';
	import SettingRow from '$lib/components/ui/SettingRow.svelte';
	import Spinner from '$lib/components/ui/Spinner.svelte';
	import Switch from '$lib/components/ui/Switch.svelte';

	// How the cameras' MJPEG frames are decoded. Each choice applies on the
	// next frame, with no restart, so it can be flipped while watching the
	// Monitoring page.
	type Timing = { frames: number; average_ms: number | null; failures: number };
	type HardwareStatus = {
		checked: boolean;
		available: boolean;
		reason: string;
		mode: string | null;
		decoders: number;
	};
	let onDemand = $state(false);
	let hardware = $state(false);
	let hwStatus = $state<HardwareStatus | null>(null);
	let timing = $state<{ software: Timing; hardware: Timing } | null>(null);
	let loading = $state(true);
	let saving = $state(false);
	let error = $state<string | null>(null);

	type Reply = {
		config?: { on_demand?: boolean; hardware?: boolean };
		hardware?: HardwareStatus;
		timing?: { software: Timing; hardware: Timing };
	};
	function apply(data: Reply) {
		onDemand = Boolean(data.config?.on_demand);
		hardware = Boolean(data.config?.hardware);
		hwStatus = data.hardware ?? null;
		timing = data.timing ?? null;
	}

	const timingRows = $derived(
		timing
			? [
					{ name: 'The CPU', row: timing.software },
					{ name: 'The video unit', row: timing.hardware }
				]
			: []
	);

	// The timings and the hardware's state, while the page is open.
	async function refresh() {
		try {
			const res = await fetch(`${getBackendHttpBase()}/api/tuning/camera-decode`);
			if (res.ok && !saving) apply(await res.json());
		} catch {
			// the next one will do
		}
	}

	async function load() {
		loading = true;
		error = null;
		try {
			const res = await fetch(`${getBackendHttpBase()}/api/tuning/camera-decode`);
			if (!res.ok) throw new Error(`HTTP ${res.status}`);
			apply(await res.json());
		} catch (e) {
			error = e instanceof Error ? e.message : 'Could not read the setting';
		} finally {
			loading = false;
		}
	}

	async function save(update: Record<string, boolean>) {
		saving = true;
		error = null;
		try {
			const res = await fetch(`${getBackendHttpBase()}/api/tuning/camera-decode`, {
				method: 'POST',
				headers: { 'Content-Type': 'application/json' },
				body: JSON.stringify(update)
			});
			if (!res.ok) throw new Error(`HTTP ${res.status}`);
			apply(await res.json());
		} catch (e) {
			error = e instanceof Error ? e.message : 'Could not save the setting';
			await load();
		} finally {
			saving = false;
		}
	}

	$effect(() => {
		void load();
		const id = setInterval(() => void refresh(), 3000);
		return () => clearInterval(id);
	});
</script>

<svelte:head><title>Sorter - Camera decoding</title></svelte:head>

<PageHeader
	title="Camera decoding"
	description="How the machine turns each camera's compressed frames into pictures. A camera sends up to 30 frames a second, and decoding a large one is the costliest thing the computer does for it. Each change applies on the next frame; watch Monitoring to see what it does."
>
	<Badge tone="warning">Experimental</Badge>
</PageHeader>

{#if error}
	<Alert tone="danger">{error}</Alert>
{/if}

{#if loading}
	<div class="flex items-center gap-2 text-sm text-ink-muted"><Spinner size={14} /> Loading</div>
{:else}
	<Panel>
		<SettingRow
			label="Decode a frame only when it is read"
			help="Off: every frame is decoded as it arrives, whether anything looks at it or not, and the last 90 are kept as pictures (about 25 MB each at 4K). On: a frame stays as the camera's JPEG until something reads it, so frames nobody uses cost nothing and the last 90 take a few MB each. The reader waits for the decode instead of the capture loop."
		>
			<Switch
				label="Decode a frame only when it is read"
				checked={onDemand}
				disabled={saving}
				onchange={(v) => save({ on_demand: v })}
			/>
		</SettingRow>
		<SettingRow
			label="Decode on the chip's video unit"
			help="On an Orange Pi 5, decode the frames on the RK3588's video unit instead of the CPU, with its 2D unit making the picture. A frame it cannot decode is decoded on the CPU instead, and after 20 failures in a row it stands down until this is turned off and on. Needs software/scripts/install-hw-decode.sh run once on the machine."
		>
			<Switch
				label="Decode on the chip's video unit"
				checked={hardware}
				disabled={saving}
				onchange={(v) => save({ hardware: v })}
			/>
		</SettingRow>
	</Panel>

	{#if hardware && hwStatus?.checked}
		{#if hwStatus.available}
			<Alert tone="success">The video unit is decoding: {hwStatus.mode ?? 'ready'}.</Alert>
			{#if hwStatus.mode && hwStatus.mode.includes('CPU')}
				<Alert tone="warning">
					This video unit's decoder cannot hand back the picture ready to use, so the CPU still
					converts each frame. That is how the first try at this came out slower than decoding on
					the CPU; compare the times below.
				</Alert>
			{/if}
		{:else}
			<Alert tone="warning">The video unit is not decoding: {hwStatus.reason}</Alert>
		{/if}
	{/if}

	{#if timing}
		<Panel flush>
			<div class="overflow-x-auto">
				<table class="data-table">
					<thead>
						<tr>
							<th>Decoded on</th>
							<th class="num">Frames</th>
							<th class="num">Average</th>
							<th class="num">Failed</th>
						</tr>
					</thead>
					<tbody>
						{#each timingRows as { name, row } (name)}
							<tr>
								<td>{name}</td>
								<td class="num">{row.frames.toLocaleString()}</td>
								<td class="num"
									>{row.average_ms == null ? '–' : `${row.average_ms.toFixed(1)} ms`}</td
								>
								<td class="num">{row.failures.toLocaleString()}</td>
							</tr>
						{/each}
					</tbody>
				</table>
			</div>
		</Panel>
		<p class="mt-2 text-sm text-ink-muted">
			Since the backend started, for every camera together. The average is the whole decode, picture
			ready to use.
		</p>
	{/if}
	<p class="mt-3 text-sm text-ink-muted">
		Compare on <a class="font-medium underline" href="/settings/monitoring">Monitoring</a>: the
		capture threads under Sorter backend threads, and the backend's memory under Processes.
	</p>
{/if}
