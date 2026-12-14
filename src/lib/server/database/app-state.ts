import { eq } from 'drizzle-orm';

import {
	DEFAULT_CHAT_PREFERENCES,
	DEFAULT_EMBEDDING_SETTINGS,
	parseThemeColor,
	parseThemeMode
} from '#lib/constants';
import type { ChatPreferences, EmbeddingSettings, ThemeSettings } from '#lib/types';
import { db } from '#lib/server/database/database';
import { appState, type NewAppState } from '#lib/server/database/schema';

const APP_STATE_ID = 'app';

// Only applies when the row is first created. The embedding column default in the schema is kept
// for compatibility, so a new row takes its embedding settings from the app defaults instead.
function newAppStateRow(values: Omit<NewAppState, 'id'>): NewAppState {
	return {
		id: APP_STATE_ID,
		embeddingProvider: DEFAULT_EMBEDDING_SETTINGS.provider,
		embeddingModel: DEFAULT_EMBEDDING_SETTINGS.model,
		embeddingDevice: DEFAULT_EMBEDDING_SETTINGS.device,
		...values
	};
}

export async function getActiveProfileId(): Promise<string | null> {
	const state = await db.select().from(appState).where(eq(appState.id, APP_STATE_ID)).get();
	return state?.activeProfileId ?? null;
}

export async function setActiveProfileId(activeProfileId: string | null): Promise<void> {
	await db
		.insert(appState)
		.values(newAppStateRow({ activeProfileId }))
		.onConflictDoUpdate({ target: appState.id, set: { activeProfileId } });
}

export async function clearActiveProfileId(profileId: string): Promise<void> {
	await db
		.update(appState)
		.set({ activeProfileId: null })
		.where(eq(appState.activeProfileId, profileId));
}

export async function getActiveLayoutId(): Promise<string | null> {
	const state = await db.select().from(appState).where(eq(appState.id, APP_STATE_ID)).get();
	return state?.activeLayoutId ?? null;
}

export async function setActiveLayoutId(activeLayoutId: string | null): Promise<void> {
	await db
		.insert(appState)
		.values(newAppStateRow({ activeLayoutId }))
		.onConflictDoUpdate({ target: appState.id, set: { activeLayoutId } });
}

export async function getThemeSettings(): Promise<ThemeSettings> {
	const state = await db.select().from(appState).where(eq(appState.id, APP_STATE_ID)).get();
	return {
		color: parseThemeColor(state?.themeColor),
		mode: parseThemeMode(state?.themeMode)
	};
}

export async function setThemeSettings({ color, mode }: ThemeSettings): Promise<ThemeSettings> {
	await db
		.insert(appState)
		.values(newAppStateRow({ themeColor: color, themeMode: mode }))
		.onConflictDoUpdate({
			target: appState.id,
			set: { themeColor: color, themeMode: mode }
		});
	return { color, mode };
}

export async function getChatPreferences(): Promise<ChatPreferences> {
	const state = await db.select().from(appState).where(eq(appState.id, APP_STATE_ID)).get();
	return {
		mode: state?.chatMode ?? DEFAULT_CHAT_PREFERENCES.mode,
		toolsEnabled: state?.chatToolsEnabled ?? DEFAULT_CHAT_PREFERENCES.toolsEnabled
	};
}

export async function setChatPreferences({
	mode,
	toolsEnabled
}: ChatPreferences): Promise<ChatPreferences> {
	const values = { chatMode: mode, chatToolsEnabled: toolsEnabled };
	await db
		.insert(appState)
		.values(newAppStateRow(values))
		.onConflictDoUpdate({ target: appState.id, set: values });
	return { mode, toolsEnabled };
}

export async function getEmbeddingSettings(): Promise<EmbeddingSettings> {
	const state = await db.select().from(appState).where(eq(appState.id, APP_STATE_ID)).get();
	return {
		provider: state?.embeddingProvider ?? DEFAULT_EMBEDDING_SETTINGS.provider,
		model: state?.embeddingModel ?? DEFAULT_EMBEDDING_SETTINGS.model,
		device: state?.embeddingDevice ?? DEFAULT_EMBEDDING_SETTINGS.device
	};
}

export async function setEmbeddingSettings(settings: EmbeddingSettings): Promise<void> {
	const values = {
		embeddingProvider: settings.provider,
		embeddingModel: settings.model,
		embeddingDevice: settings.device
	};
	await db
		.insert(appState)
		.values(newAppStateRow(values))
		.onConflictDoUpdate({ target: appState.id, set: values });
}

export async function getVulkanDevice(): Promise<number | null> {
	const state = await db.select().from(appState).where(eq(appState.id, APP_STATE_ID)).get();
	return state?.vulkanDevice ?? null;
}

export async function setVulkanDevice(vulkanDevice: number | null): Promise<void> {
	await db
		.insert(appState)
		.values(newAppStateRow({ vulkanDevice }))
		.onConflictDoUpdate({ target: appState.id, set: { vulkanDevice } });
}

export async function isSetupComplete(): Promise<boolean> {
	const state = await db.select().from(appState).where(eq(appState.id, APP_STATE_ID)).get();
	return Boolean(state?.setupCompletedAt);
}

export async function completeSetup(): Promise<void> {
	const setupCompletedAt = new Date();
	await db
		.insert(appState)
		.values(newAppStateRow({ setupCompletedAt }))
		.onConflictDoUpdate({ target: appState.id, set: { setupCompletedAt } });
}

export async function clearActiveLayoutId(layoutId: string): Promise<void> {
	await db
		.update(appState)
		.set({ activeLayoutId: null })
		.where(eq(appState.activeLayoutId, layoutId));
}
