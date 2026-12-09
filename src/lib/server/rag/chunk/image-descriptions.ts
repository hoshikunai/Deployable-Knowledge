import { createHash } from 'node:crypto';
import { existsSync } from 'node:fs';
import { appendFile, mkdir, readFile } from 'node:fs/promises';
import { join, resolve } from 'node:path';
import {
	AutoModelForVision2Seq,
	AutoProcessor,
	RawImage,
	Tensor,
	type PreTrainedModel,
	type Processor
} from '@huggingface/transformers';
import sharp from 'sharp';
import { createLogger } from '#lib/server/logging';
import { INFERENCE_THREADS } from '#lib/server/utils/inference-threads';
import { TRANSFORMERS_CACHE_DIR } from '#lib/server/utils/transformers-env';
import type { PageImage } from './page-images.ts';

const MODEL_REPOSITORY = 'HuggingFaceTB/SmolVLM-500M-Instruct';
const MODEL_DTYPE = {
	embed_tokens: 'fp32',
	vision_encoder: 'int8',
	decoder_model_merged: 'int8'
} as const;
const PROMPT = 'Can you describe this image?';
const MAX_NEW_TOKENS = 80;
const REPETITION_PENALTY = 1.2;
const MIN_IMAGE_SIDE = 100;

// Keyed by image content and named after the settings that produced them, so a repeated logo is
// described once and a resumed or repeated prepare reuses earlier descriptions
export const IMAGE_DESCRIPTION_CACHE_DIR = resolve(process.cwd(), '.cache', 'image-descriptions');
const CACHE_FILE = join(IMAGE_DESCRIPTION_CACHE_DIR, `smolvlm-500m-int8-t${MAX_NEW_TOKENS}.jsonl`);

type Describer = {
	processor: Processor;
	model: PreTrainedModel;
	prompt: string;
};

type CachedDescription = {
	sha256: string;
	description: string;
};

type DescriberInputs = Record<string, Tensor> & { input_ids: Tensor };

const log = createLogger('ocr');

let describer: Promise<Describer> | undefined;
let cache: Promise<Map<string, string>> | undefined;

async function readCache(): Promise<Map<string, string>> {
	const descriptions = new Map<string, string>();
	if (!existsSync(CACHE_FILE)) return descriptions;

	const lines = (await readFile(CACHE_FILE, 'utf8')).split('\n').filter(Boolean);
	for (const line of lines) {
		const { sha256, description } = JSON.parse(line) as CachedDescription;
		descriptions.set(sha256, description);
	}
	log.info('Loaded cached image descriptions', { count: descriptions.size, file: CACHE_FILE });
	return descriptions;
}

async function loadDescriber(): Promise<Describer> {
	const started = Date.now();
	const [processor, model] = await Promise.all([
		AutoProcessor.from_pretrained(MODEL_REPOSITORY, { cache_dir: TRANSFORMERS_CACHE_DIR }),
		AutoModelForVision2Seq.from_pretrained(MODEL_REPOSITORY, {
			cache_dir: TRANSFORMERS_CACHE_DIR,
			device: 'cpu',
			dtype: MODEL_DTYPE,
			session_options: { intraOpNumThreads: INFERENCE_THREADS, interOpNumThreads: 1 }
		})
	]);
	const prompt = processor.apply_chat_template(
		[{ role: 'user', content: [{ type: 'image' }, { type: 'text', text: PROMPT }] }],
		{ add_generation_prompt: true }
	) as string;
	log.info('Image description model ready', {
		durationMs: Date.now() - started,
		model: MODEL_REPOSITORY
	});
	return { processor, model, prompt };
}

function getDescriber(): Promise<Describer> {
	describer ??= loadDescriber().catch((error: unknown) => {
		describer = undefined;
		throw error;
	});
	return describer;
}

async function toRgb(image: PageImage): Promise<RawImage> {
	const { data, info } = await sharp(image.data)
		.flatten({ background: '#ffffff' })
		.toColourspace('srgb')
		.raw()
		.toBuffer({ resolveWithObject: true });
	return new RawImage(new Uint8ClampedArray(data), info.width, info.height, 3);
}

async function generateDescription(image: PageImage): Promise<string> {
	const { processor, model, prompt } = await getDescriber();
	const inputs = (await processor(prompt, [await toRgb(image)], {
		do_image_splitting: false
	})) as DescriberInputs;
	const output = await model.generate({
		...inputs,
		max_new_tokens: MAX_NEW_TOKENS,
		do_sample: false,
		repetition_penalty: REPETITION_PENALTY
	});
	if (!(output instanceof Tensor)) throw new Error('SmolVLM returned no token sequence.');

	const generated = output.slice(null, [inputs.input_ids.dims[1], output.dims[1]]);
	const [description] = processor.batch_decode(generated, { skip_special_tokens: true });
	return description.trim();
}

// Rendered pages are scans whose text Tesseract already reads; tiny images are icons and bullets
function isDescribable(image: PageImage): boolean {
	return !image.name.startsWith('page_p') && Math.min(image.width, image.height) >= MIN_IMAGE_SIDE;
}

export async function describeImage(image: PageImage): Promise<string | null> {
	if (!isDescribable(image)) return null;

	cache ??= readCache();
	const descriptions = await cache;
	const sha256 = createHash('sha256').update(image.data).digest('hex');
	const cached = descriptions.get(sha256);
	if (cached !== undefined) return cached || null;

	const description = await generateDescription(image);
	descriptions.set(sha256, description);
	await mkdir(IMAGE_DESCRIPTION_CACHE_DIR, { recursive: true });
	await appendFile(CACHE_FILE, `${JSON.stringify({ sha256, description })}\n`);
	return description || null;
}

export async function unloadImageDescriber(): Promise<void> {
	const loaded = describer;
	describer = undefined;
	await loaded?.then(
		({ model }) => model.dispose(),
		() => undefined
	);
}
