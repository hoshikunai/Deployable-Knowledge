import { error } from '@sveltejs/kit';

import { toolRegistry } from '#lib/server/tools';
import type { AssistantProfileValues } from '#lib/server/database/schema';
import { ensureActiveProfileId, getActiveProfile } from '#lib/server/profiles/active-profile';
import { ProfilesRepository } from '#lib/server/repositories';
import { readRetrievalSettings, sanitizeGpuMode } from '#lib/server/utils/profile-values';
import type { RequestHandler } from './$types';

export const GET: RequestHandler = async () => {
	const profile = await getActiveProfile();

	return Response.json(profile);
};

export const PATCH: RequestHandler = async ({ request }) => {
	const body = (await request.json()) as AssistantProfileValues;
	const activeProfileId = await ensureActiveProfileId();

	const profile = await ProfilesRepository.update(activeProfileId, {
		provider: body.provider,
		model: body.model,
		maxTokens: body.maxTokens,
		temperature: body.temperature,
		topK: body.topK,
		reasoningBudget: body.reasoningBudget,
		...readRetrievalSettings(body),
		ragTopK: body.ragTopK,
		agentMaxTurns: body.agentMaxTurns,
		gpuMode: sanitizeGpuMode(body.gpuMode),
		enabledTools: toolRegistry.filterIds(body.enabledTools),
		promptTemplateId: body.promptTemplateId,
		persona: body.persona
	});

	if (!profile) {
		throw error(404, 'No active profile');
	}

	return Response.json(profile);
};
