import { getBackendHttpBase } from '$lib/backend';
import type { ChannelZones } from './model';

export type FindReport = {
	center_score: number;
	rim_score: number;
	frames: number;
	notes: string[];
};

// What the machine has seen of its pieces while running (backend/zones/watch.py).
export type PieceWatch = {
	running: boolean;
	channels?: Record<
		string,
		{
			falls?: number;
			handoffs?: number;
			frames?: number;
			landing_delay_s?: { p50: number; p90: number };
		}
	>;
};

// An answer that was not OK: its detail, and its status for the callers that care.
export class ZonesError extends Error {
	constructor(
		message: string,
		readonly status: number
	) {
		super(message);
	}
}

async function json<T>(res: Response): Promise<T> {
	if (!res.ok) {
		let detail = `${res.status}`;
		try {
			const body = await res.json();
			detail = body?.detail ?? detail;
		} catch {
			// The status is all there is.
		}
		throw new ZonesError(detail, res.status);
	}
	return (await res.json()) as T;
}

export async function loadZones(): Promise<Record<number, ChannelZones | null>> {
	const body = await json<{ channels: Record<string, ChannelZones | null> }>(
		await fetch(`${getBackendHttpBase()}/api/zones`, { cache: 'no-store' })
	);
	return Object.fromEntries(Object.entries(body.channels).map(([k, v]) => [Number(k), v]));
}

export async function saveZones(zones: ChannelZones): Promise<ChannelZones> {
	const body = await json<{ zones: ChannelZones }>(
		await fetch(`${getBackendHttpBase()}/api/zones/${zones.channel}`, {
			method: 'PUT',
			headers: { 'Content-Type': 'application/json' },
			body: JSON.stringify(zones)
		})
	);
	return body.zones;
}

export async function findZones(
	channel: number
): Promise<{ zones: ChannelZones; report: FindReport }> {
	return json(await fetch(`${getBackendHttpBase()}/api/zones/${channel}/find`, { method: 'POST' }));
}

export async function defaultZones(channel: number): Promise<ChannelZones> {
	const body = await json<{ zones: ChannelZones }>(
		await fetch(`${getBackendHttpBase()}/api/zones/${channel}/default`, { cache: 'no-store' })
	);
	return body.zones;
}

export async function loadPieceWatch(): Promise<PieceWatch> {
	return json(await fetch(`${getBackendHttpBase()}/api/zones/watch`, { cache: 'no-store' }));
}

// How the camera's picture moved since the zones were saved (backend/zones/align.py).
export type Movement = {
	dx: number;
	dy: number;
	turn_deg: number;
	agreement: number;
	still: boolean;
};

// The saved zones moved to follow the camera; not saved. A ZonesError with
// status 409 means there is no reference picture yet.
export async function realignZones(
	channel: number
): Promise<{ zones: ChannelZones; movement: Movement }> {
	return json(
		await fetch(`${getBackendHttpBase()}/api/zones/${channel}/realign`, { method: 'POST' })
	);
}

// Keep the camera's picture now as the one the saved zones line up with.
export async function keepZonesReference(channel: number): Promise<void> {
	await json(
		await fetch(`${getBackendHttpBase()}/api/zones/${channel}/reference`, { method: 'POST' })
	);
}
