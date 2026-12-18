<script lang="ts">
	import { getBackendHttpBase } from '$lib/backend';
	import Alert from '$lib/components/ui/Alert.svelte';
	import Badge from '$lib/components/ui/Badge.svelte';
	import PageHeader from '$lib/components/ui/PageHeader.svelte';
	import Panel from '$lib/components/ui/Panel.svelte';
	import SettingRow from '$lib/components/ui/SettingRow.svelte';
	import Spinner from '$lib/components/ui/Spinner.svelte';
	import Switch from '$lib/components/ui/Switch.svelte';
	import { ROLE_LABELS } from '$lib/settings/cameras';

	// How the cameras' MJPEG frames are decoded. Each choice applies on the
	// next frame, with no restart; the Cameras panel on Performance shows what
	// it does to the frame rates.
	const CAMERA_NAMES: Record<string, string> = ROLE_LABELS;
	type Config = { on_demand?: boolean; decode_ahead?: string[] };
	let onDemand = $state(false);
	let decodeAhead = $state<string[]>([]);
	let cameras = $state<string[]>([]);
	let loading = $state(true);
	let saving = $state(false);
	let error = $state<string | null>(null);

	function apply(config: Config | undefined) {
		onDemand = Boolean(config?.on_demand);
		decodeAhead = config?.decode_ahead ?? [];
	}

	async function load() {
		loading = true;
		error = null;
		try {
			const [res, cams] = await Promise.all([
				fetch(`${getBackendHttpBase()}/api/tuning/camera-decode`),
				fetch(`${getBackendHttpBase()}/api/system/cameras`)
			]);
			if (!res.ok) throw new Error(`HTTP ${res.status}`);
			apply((await res.json()).config);
			if (cams.ok) {
				const names: string[] = ((await cams.json()).cameras ?? []).map(
					(c: { camera: string }) => c.camera
				);
				cameras = names.sort((a, b) => (CAMERA_NAMES[a] ?? a).localeCompare(CAMERA_NAMES[b] ?? b));
			}
		} catch (e) {
			error = e instanceof Error ? e.message : 'Could not read the setting';
		} finally {
			loading = false;
		}
	}

	async function save(update: Config) {
		saving = true;
		error = null;
		try {
			const res = await fetch(`${getBackendHttpBase()}/api/tuning/camera-decode`, {
				method: 'POST',
				headers: { 'Content-Type': 'application/json' },
				body: JSON.stringify(update)
			});
			if (!res.ok) throw new Error(`HTTP ${res.status}`);
			apply((await res.json()).config);
		} catch (e) {
			error = e instanceof Error ? e.message : 'Could not save the setting';
			await load();
		} finally {
			saving = false;
		}
	}

	function setAhead(camera: string, on: boolean) {
		const next = new Set(decodeAhead);
		if (on) next.add(camera);
		else next.delete(camera);
		void save({ decode_ahead: [...next].sort() });
	}

	$effect(() => {
		void load();
	});
</script>

<svelte:head><title>Sorter - Camera decoding</title></svelte:head>

<PageHeader
	title="Camera decoding"
	description="How the machine turns each camera's compressed frames into pictures. A camera sends up to 30 frames a second, and decoding a large one is the costliest thing the computer does for it. Each change applies on the next frame."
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
			label="Decode ahead, on two threads"
			help={onDemand
				? "For the cameras chosen here, each new frame is decoded as it arrives, on two threads of the camera's own, so whatever reads it finds the picture ready. A 4K frame takes longer to decode than it lasts at 30 frames a second, so one thread decoding as it goes falls behind; two keep up. A frame that is old by the time a thread is free is skipped."
				: 'Only with "Decode a frame only when it is read" on: with it off, every frame is already decoded as it arrives, on the capture thread.'}
		>
			{#each cameras as camera (camera)}
				{@const name = CAMERA_NAMES[camera] ?? camera}
				<span class="ml-3 text-sm text-ink-muted first:ml-0">{name}</span>
				<Switch
					label={`Decode ${name}'s frames ahead`}
					checked={decodeAhead.includes(camera)}
					disabled={saving || !onDemand}
					onchange={(v) => setAhead(camera, v)}
				/>
			{:else}
				<span class="text-sm text-ink-muted">No cameras running</span>
			{/each}
		</SettingRow>
	</Panel>
	<p class="mt-3 text-sm text-ink-muted">
		Each camera's frame rates and decode time are on
		<a class="font-medium underline" href="/settings/performance">Performance</a>, under Cameras;
		the capture and decode threads are on
		<a class="font-medium underline" href="/settings/monitoring">Monitoring</a>.
	</p>
{/if}
