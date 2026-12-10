// The colour strip on the classification channel (backend:
// server/routers/colour_strip.py): where the machine found its eight tiles,
// how they read, and the settings its search takes. The tiles are found by
// the machine, never placed by hand; the page only shows them.
import { getBackendHttpBase } from '$lib/backend';

export type Point = [number, number];

export type StripReading = {
	name: string;
	rgb: [number, number, number];
	lab: [number, number, number];
	spread: number;
	saturated: number;
	pixels: number;
};

export type StripCheck = { key: string; ok: boolean; message: string };

export type StripTileBox = {
	name: string;
	bricklink_id: number;
	center: Point;
	box: Point[];
	read: Point[];
};

export type StripSettings = {
	min_chroma: number;
	tile_min_pct: number;
	tile_max_pct: number;
	read_pct: number;
	max_unevenness: number;
	blocked_delta_e: number;
	frames: number;
};

export type SettingSpec = { default: number; low: number; high: number; integer: boolean };

export type StripDetection = {
	frame: [number, number];
	tiles: StripTileBox[];
	reference: StripReading[];
	settings: StripSettings;
	found_at: number;
	frames_used: number;
	checks: StripCheck[];
	tile_flags: Record<string, string[]>;
};

// One search for the strip: who started it ("manual", or what the machine
// saw that made it look again), and why it failed.
export type StripSearch = { at: number; trigger: string; ok: boolean; problem: string | null };

// Shadow recording: the strip and the piece read beside every C4 photo.
export type StripRecording = {
	enabled: boolean;
	recording: boolean;
	readings: number | null;
	// The strip's colour guesses against what the machine chose.
	agreement: { guessed: number; compared: number; agree: number; corrected: number; agree_corrected: number } | null;
	// Solid colours in the palette saved from Hive; 0 means no guesses.
	palette: number;
	recorded: number;
	dropped: number;
	errors: number;
	last_error: string | null;
	failures: number;
	next_try_at: number | null;
	warning: { failures: number; problem: string | null; next_try_at: number } | null;
	searches: StripSearch[];
};

export type StripState = {
	tiles: { name: string; bricklink_id: number; chromatic: boolean }[];
	settings: StripSettings;
	setting_specs: Record<keyof StripSettings, SettingSpec>;
	detection: StripDetection | null;
	recording: StripRecording;
};

export type DetectResult = {
	ok: boolean;
	problems: string[];
	candidates: Record<string, number>;
	seconds: number;
	detection: StripDetection | null;
	recording: StripRecording;
};

export type LiveTile = { name: string; reading: StripReading | null; flags: string[] };

export type StripLive =
	| { detection: false }
	| { detection: true; frame_mismatch: true; message: string }
	| { detection: true; frame_mismatch?: false; frame_at: number; tiles: LiveTile[]; checks: StripCheck[] };

async function request<T>(path: string, init?: RequestInit): Promise<T> {
	const res = await fetch(`${getBackendHttpBase()}${path}`, init);
	const data = await res.json().catch(() => ({}));
	if (!res.ok) {
		const detail = typeof data?.detail === 'string' ? data.detail : null;
		throw new Error(detail ?? `HTTP ${res.status}`);
	}
	return data as T;
}

export const loadStrip = () => request<StripState>('/api/colour-strip');

export const detectStrip = () => request<DetectResult>('/api/colour-strip/detect', { method: 'POST' });

export const loadLive = () => request<StripLive>('/api/colour-strip/live');

export const saveStripSettings = (settings: Partial<StripSettings>) =>
	request<{ settings: StripSettings }>('/api/colour-strip/settings', {
		method: 'PUT',
		headers: { 'Content-Type': 'application/json' },
		body: JSON.stringify(settings)
	});

export const loadRecording = () => request<StripRecording>('/api/colour-strip/recording');

export const setRecording = (enabled: boolean) =>
	request<StripRecording>('/api/colour-strip/recording', {
		method: 'PUT',
		headers: { 'Content-Type': 'application/json' },
		body: JSON.stringify({ enabled })
	});

export const exportUrl = (format: 'csv' | 'jsonl') => `${getBackendHttpBase()}/api/colour-strip/readings.${format}`;

// A reading's colour as six hex digits, for a ColorChip.
export function readingHex(reading: StripReading | null | undefined): string | null {
	if (!reading) return null;
	return reading.rgb
		.map((v) => Math.max(0, Math.min(255, Math.round(v))).toString(16).padStart(2, '0'))
		.join('');
}

export function pointsAttr(points: Point[]): string {
	return points.map(([x, y]) => `${x},${y}`).join(' ');
}

export type StripLabel = {
	name: string;
	text: string;
	// Where the leader line leaves the tile's box, and where it meets the name.
	from: Point;
	to: Point;
	// The name's anchor, and which end of the text sits there.
	at: Point;
	anchor: 'start' | 'middle' | 'end';
};

// On the picture, where full names side by side would run together.
const SHORT: Record<string, string> = { 'Light Bluish Gray': 'LBG', 'Dark Bluish Gray': 'DBG' };

/**
 * The tiles' names laid out beside the strip, each with a line to its tile,
 * so a name never sits on a neighbouring tile. A strip that runs mostly up
 * and down gets a column of names at its tiles' heights; one that runs mostly
 * across gets a row, its names on two alternating lines since a name can be
 * wider than a tile. The side is the one where every name fits in the
 * picture, the one towards the picture's middle when both do.
 */
export function stripLabels(detection: StripDetection, px: number): StripLabel[] {
	const [w, h] = detection.frame;
	const tiles = detection.tiles;
	if (tiles.length < 2) return [];
	const first = tiles[0].center;
	const last = tiles[tiles.length - 1].center;
	const vertical = Math.abs(last[1] - first[1]) >= Math.abs(last[0] - first[0]);
	const textOf = (name: string) => SHORT[name] ?? name;
	const widthOf = (name: string) => textOf(name).length * px * 0.6;
	const gap = px * 1.5;
	const coords = tiles.flatMap((t) => t.box);
	const axis = vertical ? 0 : 1;
	const low = Math.min(...coords.map((p) => p[axis]));
	const high = Math.max(...coords.map((p) => p[axis]));
	const middle = (low + high) / 2;
	const size = vertical ? w : h;
	const reach = vertical ? Math.max(...tiles.map((t) => widthOf(t.name))) : px * 2.6;
	const fitsHigh = high + gap + reach < size;
	const fitsLow = low - gap - reach > 0;
	const towardsMiddle = middle < size / 2 ? 1 : -1;
	const side = fitsHigh && fitsLow ? towardsMiddle : fitsHigh ? 1 : fitsLow ? -1 : towardsMiddle;
	const line = side > 0 ? high + gap : low - gap;

	// Spread the names along the strip so none overlaps the next.
	const along = vertical ? 1 : 0;
	const order = tiles.map((t, i) => i).sort((a, b) => tiles[a].center[along] - tiles[b].center[along]);
	const spacing = vertical ? px * 1.3 : 0;
	const place = new Map<number, number>();
	let previous = -Infinity;
	for (const i of order) {
		const wanted = Math.max(tiles[i].center[along], previous + spacing);
		place.set(i, wanted);
		previous = wanted;
	}

	return tiles.map((tile, i) => {
		const edge = side > 0 ? Math.max(...tile.box.map((p) => p[axis])) : Math.min(...tile.box.map((p) => p[axis]));
		const offset = vertical ? 0 : (i % 2) * px * 1.3 * side;
		const at: Point = vertical
			? [line, place.get(i)! + px * 0.35]
			: [place.get(i)!, line + offset + (side > 0 ? px * 0.8 : 0)];
		const from: Point = vertical ? [edge, tile.center[1]] : [tile.center[0], edge];
		const to: Point = vertical
			? [line - (side > 0 ? px * 0.4 : -px * 0.4), place.get(i)!]
			: [place.get(i)!, line + offset - (side > 0 ? px * 0.3 : -px * 0.4)];
		return {
			name: tile.name,
			text: textOf(tile.name),
			from,
			to,
			at,
			anchor: vertical ? (side > 0 ? 'start' : 'end') : 'middle'
		};
	});
}
