import 'dotenv/config';
import { building } from '$app/env';
import { createClient, type Client } from '@libsql/client';
import { drizzle } from 'drizzle-orm/libsql';
import * as schema from './schema';

// The SvelteKit build imports every route in a worker thread to analyse it, and a libsql
// database opened in a worker crashes Node on Windows once that worker exits. Nothing queries
// the database during analysis, so the build gets a client that refuses every use instead.
const buildTimeClient = new Proxy({} as Client, {
	get() {
		throw new Error('The database is not available while the app is being built.');
	}
});

export const databaseClient: Client = building
	? buildTimeClient
	: createClient({
			url: 'file:app.db',
			authToken: process.env.DATABASE_AUTH_TOKEN,
			// Write transactions begin IMMEDIATE, so a second concurrent writer waits for the
			// first instead of failing at once with SQLITE_BUSY.
			timeout: 30_000
		});

/**
 * Puts the database in WAL mode, which is recorded in the file itself and so
 * survives the client reopening its connection. Without it a rollback journal
 * blocks every reader for the length of each write, and a folder sync writing a
 * few thousand documents keeps the library list and search waiting behind it.
 */
export async function configureDatabase(): Promise<void> {
	await databaseClient.execute('PRAGMA journal_mode = WAL');
}

export const db = drizzle({ client: databaseClient, schema });
export type Database = typeof db;
export { schema };
