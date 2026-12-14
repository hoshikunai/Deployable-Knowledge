import { error } from '@sveltejs/kit';

import { setActiveProfileId } from '#lib/server/database/app-state';
import type { AssistantProfileActivationResponse } from '#lib/server/database/schema';
import { ProfilesRepository } from '#lib/server/repositories';
import type { RequestHandler } from './$types';

export const POST: RequestHandler = async ({ params }) => {
	const profile = await ProfilesRepository.find(params.id);

	if (!profile) {
		throw error(404, 'Profile not found');
	}

	await setActiveProfileId(profile.id);

	const response: AssistantProfileActivationResponse = {
		profile,
		activeProfileId: profile.id
	};

	return Response.json(response);
};
