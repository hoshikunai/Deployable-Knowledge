import { error } from '@sveltejs/kit';

import { toolRegistry } from '#lib/server/tools';
import { clearActiveProfileId } from '#lib/server/database/app-state';
import type { AssistantProfileUpdateValues } from '#lib/server/database/schema';
import { ProfilesRepository } from '#lib/server/repositories';
import { readRetrievalSettings, sanitizeGpuMode } from '#lib/server/utils/profile-values';
import type { RequestHandler } from './$types';

export const PATCH: RequestHandler = async ({ params, request }) => {
	const body = (await request.json()) as AssistantProfileUpdateValues;
	const existing = await ProfilesRepository.find(params.id);

	if (!existing) {
		throw error(404, 'Profile not found');
	}

	const name = body.name ? body.name.trim() : existing.name;

	if (!name) {
		throw error(400, 'Profile name is required');
	}

	const profile = await ProfilesRepository.update(params.id, {
		name,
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

	return Response.json(profile);
};

export const DELETE: RequestHandler = async ({ params }) => {
	await clearActiveProfileId(params.id);

	const profile = await ProfilesRepository.delete(params.id);

	if (!profile) {
		throw error(404, 'Profile not found');
	}

	return Response.json(profile);
};
