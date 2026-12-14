import { randomUUID } from 'node:crypto';
import { asc, eq } from 'drizzle-orm';
import { decodeRetrievalMode, encodeRetrievalMode, HYBRID_RANKING_RRF } from '#lib/constants';
import { db } from '#lib/server/database/database';
import {
	profiles,
	type AssistantProfile,
	type AssistantProfileRow,
	type AssistantProfileValues,
	type NewAssistantProfile
} from '#lib/server/database/schema';
import { createLogger } from '#lib/server/logging';
import { sanitizeGpuMode } from '#lib/server/utils/profile-values';

const log = createLogger('search');

type ProfileWriteValues = Partial<AssistantProfileValues> & { name?: string };

function toAssistantProfile({ retrievalMode, ...row }: AssistantProfileRow): AssistantProfile {
	const retrieval = decodeRetrievalMode(retrievalMode);
	if (retrievalMode.includes(':') && retrieval.hybridRanking === HYBRID_RANKING_RRF) {
		log.warn('Profile cross-encoder is no longer offered; using RRF', {
			profileId: row.id,
			retrievalMode
		});
	}
	return {
		...row,
		...retrieval,
		// Profiles saved while CUDA was a compute device option can still hold `cuda`.
		gpuMode: sanitizeGpuMode(row.gpuMode)
	};
}

function toRowValues({
	retrievalMode,
	hybridRanking,
	...values
}: ProfileWriteValues): Partial<NewAssistantProfile> {
	if (!retrievalMode) return values;
	return {
		...values,
		retrievalMode: encodeRetrievalMode({
			retrievalMode,
			hybridRanking: hybridRanking ?? HYBRID_RANKING_RRF
		})
	};
}

export class ProfilesRepository {
	static async list(): Promise<AssistantProfile[]> {
		const rows = await db.select().from(profiles).orderBy(asc(profiles.name));
		return rows.map(toAssistantProfile);
	}

	static async find(id: string): Promise<AssistantProfile | undefined> {
		const row = await db.select().from(profiles).where(eq(profiles.id, id)).get();
		return row && toAssistantProfile(row);
	}

	static async create(name: string, values: ProfileWriteValues): Promise<AssistantProfile> {
		const timestamp = new Date();
		const [row] = await db
			.insert(profiles)
			.values({
				...toRowValues(values),
				id: randomUUID(),
				name,
				createdAt: timestamp,
				updatedAt: timestamp
			})
			.returning();
		return toAssistantProfile(row);
	}

	static async update(
		id: string,
		values: ProfileWriteValues
	): Promise<AssistantProfile | undefined> {
		const [row] = await db
			.update(profiles)
			.set({ ...toRowValues(values), updatedAt: new Date() })
			.where(eq(profiles.id, id))
			.returning();
		return row && toAssistantProfile(row);
	}

	static async delete(id: string): Promise<AssistantProfile | undefined> {
		const [row] = await db.delete(profiles).where(eq(profiles.id, id)).returning();
		return row && toAssistantProfile(row);
	}
}
