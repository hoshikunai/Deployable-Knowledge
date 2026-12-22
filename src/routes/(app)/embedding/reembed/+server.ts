import { getReembedStatus, refreshStaleEmbeddings } from '#lib/server/rag/embedding';
import type { RequestHandler } from './$types';

export const GET: RequestHandler = () => Response.json(getReembedStatus());

export const POST: RequestHandler = () => {
	refreshStaleEmbeddings();
	return Response.json(getReembedStatus());
};
