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
	let onDemand = $state(false);
	let loading = $state(true);
	let saving = $state(false);
	let error = $state<string | null>(null);

	async function load() {
		loading = true;
		error = null;
		try {
			const res = await fetch(`${getBackendHttpBase()}/api/tuning/camera-decode`);
			if (!res.ok) throw new Error(`HTTP ${res.status}`);
			const data = await res.json();
			onDemand = Boolean(data.config?.on_demand);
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
			const data = await res.json();
			onDemand = Boolean(data.config?.on_demand);
		} catch (e) {
			error = e instanceof Error ? e.message : 'Could not save the setting';
			await load();
		} finally {
			saving = false;
		}
	}

	$effect(() => {
		void load();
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
	</Panel>
	<p class="mt-3 text-sm text-ink-muted">
		Compare on <a class="font-medium underline" href="/settings/monitoring">Monitoring</a>: the
		capture threads under Sorter backend threads, and the backend's memory under Processes.
	</p>
{/if}
