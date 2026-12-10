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

export type StripState = {
	tiles: { name: string; bricklink_id: number; chromatic: boolean }[];
	settings: StripSettings;
	setting_specs: Record<keyof StripSettings, SettingSpec>;
	detection: StripDetection | null;
};

export type DetectResult = {
	ok: boolean;
	problems: string[];
	candidates: Record<string, number>;
	seconds: number;
	detection: StripDetection | null;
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
