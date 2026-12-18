<script lang="ts">
	import { getBackendHttpBase } from '$lib/backend';
	import Alert from '$lib/components/ui/Alert.svelte';
	import Badge from '$lib/components/ui/Badge.svelte';
	import Button from '$lib/components/ui/Button.svelte';
	import PageHeader from '$lib/components/ui/PageHeader.svelte';
	import Panel from '$lib/components/ui/Panel.svelte';
	import SettingRow from '$lib/components/ui/SettingRow.svelte';
	import Spinner from '$lib/components/ui/Spinner.svelte';
	import Switch from '$lib/components/ui/Switch.svelte';

	// How the cameras' MJPEG frames are decoded. Each choice applies on the
	// next frame, with no restart, so it can be flipped while watching the
	// Monitoring page.
	type Timing = {
		frames: number;
		average_ms: number | null;
		failures: number;
		// For the video unit: waiting for a free decoder, the decode, the copy out.
		stages_ms: Record<string, number>;
	};
	type CameraTiming = { camera: string; size: string | null; software: Timing; hardware: Timing };
	type TimingReport = { software: Timing; hardware: Timing; cameras: CameraTiming[] };
	type HardwareStatus = {
		checked: boolean;
		available: boolean;
		reason: string;
		mode: string | null;
		decoders: number;
	};
	// Frames a second over the last few seconds, per camera.
	type Rate = { captured_fps: number | null; decoded_fps: number | null; ahead_dropped: number };
	let onDemand = $state(false);
	let decodeAhead = $state<string[]>([]);
	let rates = $state<Record<string, Rate>>({});
	let hardware = $state(false);
	let hwStatus = $state<HardwareStatus | null>(null);
	let timing = $state<TimingReport | null>(null);
	let loading = $state(true);
	let saving = $state(false);
	let error = $state<string | null>(null);

	type Reply = {
		config?: { on_demand?: boolean; hardware?: boolean; decode_ahead?: string[] };
		hardware?: HardwareStatus;
		timing?: TimingReport;
		rates?: Record<string, Rate>;
	};
	function apply(data: Reply) {
		onDemand = Boolean(data.config?.on_demand);
		hardware = Boolean(data.config?.hardware);
		decodeAhead = data.config?.decode_ahead ?? [];
		rates = data.rates ?? {};
		hwStatus = data.hardware ?? null;
		timing = data.timing ?? null;
	}

	// The channel each camera feeds, as the rest of the app names them.
	const CAMERA_NAMES: Record<string, string> = {
		c_channel_2: 'C2',
		c_channel_3: 'C3',
		carousel: 'C4',
		classification_channel: 'C4 · classification'
	};
	const EMPTY: Timing = { frames: 0, average_ms: null, failures: 0, stages_ms: {} };
	// Every camera that is capturing or has decoded something.
	const cameras = $derived(
		[...new Set([...Object.keys(rates), ...(timing?.cameras ?? []).map((c) => c.camera)])].sort(
			(a, b) => (CAMERA_NAMES[a] ?? a).localeCompare(CAMERA_NAMES[b] ?? b)
		)
	);
	const timingRows = $derived(
		timing
			? [
					...cameras.map((name) => {
						const c = timing!.cameras.find((t) => t.camera === name);
						return {
							key: name,
							name: CAMERA_NAMES[name] ?? name,
							size: c?.size ? c.size.replace('x', '×') : '–',
							rate: rates[name] ?? null,
							software: c?.software ?? EMPTY,
							hardware: c?.hardware ?? EMPTY,
							total: false
						};
					}),
					{
						key: '__all',
						name: 'All cameras',
						size: '',
						rate: null as Rate | null,
						software: timing.software,
						hardware: timing.hardware,
						total: true
					}
				]
			: []
	);
	function fps(v: number | null | undefined): string {
		return v == null ? '–' : `${v.toFixed(1)} fps`;
	}
	function setAhead(camera: string, on: boolean) {
		const next = new Set(decodeAhead);
		if (on) next.add(camera);
		else next.delete(camera);
		void save({ decode_ahead: [...next].sort() });
	}
	function ms(v: number | null | undefined): string {
		return v == null ? '–' : `${v.toFixed(1)} ms`;
	}

	async function resetTiming() {
		try {
			const res = await fetch(`${getBackendHttpBase()}/api/tuning/camera-decode/reset-timing`, {
				method: 'POST'
			});
			if (res.ok) apply(await res.json());
		} catch {
			// the numbers stay as they were
		}
	}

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

	async function save(update: Record<string, boolean | string[]>) {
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
			{/each}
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
							<th>Camera</th>
							<th>Frame</th>
							<th class="num">Captured</th>
							<th class="num">Decoded</th>
							<th class="num">On the CPU</th>
							<th class="num">Frames</th>
							<th class="num">On the video unit</th>
							<th class="num">Frames</th>
							<th class="num">Waiting</th>
							<th class="num">Decoding</th>
							<th class="num">Copying out</th>
						</tr>
					</thead>
					<tbody>
						{#each timingRows as r (r.key)}
							{@const st = r.hardware.stages_ms ?? {}}
							<tr class={r.total ? 'font-medium' : ''}>
								<td>{r.name}</td>
								<td>{r.size}</td>
								<td class="num">{r.total ? '' : fps(r.rate?.captured_fps)}</td>
								<td class="num">
									{r.total ? '' : fps(r.rate?.decoded_fps)}{#if r.rate?.ahead_dropped}{' '}
										<span class="text-ink-muted"
											>· {r.rate.ahead_dropped.toLocaleString()} left</span
										>
									{/if}
								</td>
								<td class="num">{ms(r.software.average_ms)}</td>
								<td class="num text-ink-muted">
									{r.software.frames.toLocaleString()}{#if r.software.failures}{' '}
										· {r.software.failures} failed{/if}
								</td>
								<td class="num">{ms(r.hardware.average_ms)}</td>
								<td class="num text-ink-muted">
									{r.hardware.frames.toLocaleString()}{#if r.hardware.failures}{' '}
										· {r.hardware.failures} failed{/if}
								</td>
								<td class="num">{ms(st.wait)}</td>
								<td class="num">{ms(st.decode)}</td>
								<td class="num">{ms(st.copy)}</td>
							</tr>
						{/each}
					</tbody>
				</table>
			</div>
			<div class="border-t border-line px-2 py-1.5">
				<Button size="sm" variant="ghost" onclick={resetTiming}>Start the averages again</Button>
			</div>
		</Panel>
		<p class="mt-2 text-sm text-ink-muted">
			Captured and Decoded are frames a second since the page last asked, every 3 seconds. Decoded
			counts every decode, so it can top Captured when a frame is read again after its picture is
			let go; "left" counts frames the decode-ahead threads were too busy to take. Then the average
			time per frame, picture ready to use, since the backend started or the averages were started
			again. For the video unit it splits into waiting for a free decoder, the decode itself, and
			copying the picture out of the decoder's memory. Start them again after changing a setting, so
			the averages are of one way of working.
		</p>
	{/if}
	<p class="mt-3 text-sm text-ink-muted">
		Compare on <a class="font-medium underline" href="/settings/monitoring">Monitoring</a>: the
		capture threads under Sorter backend threads, and the backend's memory under Processes.
	</p>
{/if}
