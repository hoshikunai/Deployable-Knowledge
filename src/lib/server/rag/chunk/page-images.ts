import sharp from 'sharp';
import { createLogger } from '#lib/server/logging';

const ocrLog = createLogger('ocr');
export const MAX_OCR_PIXELS = 50_000_000;

const PAINT_IMAGE_XOBJECT = 85;
const PAINT_INLINE_IMAGE_XOBJECT = 86;
const PAINT_IMAGE_MASK_OPERATORS = new Set([83, 84, 89, 90]);

const OCR_RENDER_DPI = 300;
const PDF_POINTS_PER_INCH = 72;

const GRAYSCALE_1BPP = 1;
const RGB_24BPP = 2;
const RGBA_32BPP = 3;

export type PageImage = {
	name: string;
	width: number;
	height: number;
	data: Buffer;
};

type RawImage = {
	width?: number;
	height?: number;
	kind?: number;
	data?: Uint8Array | Uint8ClampedArray;
};

type PdfObjects = {
	get(objId: string, callback: (data: unknown) => void): unknown;
};

export type PdfViewport = {
	width: number;
	height: number;
	transform: number[];
};

export type PdfCanvasContext = {
	getImageData(x: number, y: number, width: number, height: number): { data: Uint8ClampedArray };
};

export type PdfCanvasAndContext = {
	canvas: unknown;
	context: PdfCanvasContext;
};

export type PdfPage = {
	getOperatorList(): Promise<{ fnArray: number[]; argsArray: unknown[][] }>;
	getViewport(params: { scale: number }): PdfViewport;
	getTextContent(): Promise<{ items: unknown[] }>;
	render(params: {
		canvas: unknown;
		canvasContext: PdfCanvasContext;
		viewport: PdfViewport;
		transform: number[];
	}): { promise: Promise<void> };
	cleanup(): boolean;
	rotate: number;
	objs: PdfObjects;
	commonObjs: PdfObjects;
};

export type PdfDocument = {
	getPage(pageNumber: number): Promise<PdfPage>;
	canvasFactory: {
		create(width: number, height: number): PdfCanvasAndContext;
		destroy(canvasAndContext: PdfCanvasAndContext): void;
	};
};

function expandBlackAndWhite(src: Buffer, width: number, height: number): Buffer {
	const expanded = Buffer.allocUnsafe(width * height);
	const fullBytes = width >> 3;
	const remainder = width & 7;
	let read = 0;
	let write = 0;

	for (let row = 0; row < height; row += 1) {
		for (let byteIndex = 0; byteIndex < fullBytes; byteIndex += 1) {
			const byte = read < src.length ? src[read] : 0xff;
			read += 1;
			for (let bit = 7; bit >= 0; bit -= 1) expanded[write++] = (byte >> bit) & 1 ? 255 : 0;
		}
		if (remainder === 0) continue;

		const byte = read < src.length ? src[read] : 0xff;
		read += 1;
		for (let bit = 0; bit < remainder; bit += 1) {
			expanded[write++] = (byte >> (7 - bit)) & 1 ? 255 : 0;
		}
	}

	return expanded;
}

type RawPixels = {
	channels: 1 | 3 | 4;
	data: Buffer;
	height: number;
	width: number;
};

function rawPixels(image: RawImage): RawPixels | null {
	const { width, height, kind, data } = image;
	if (!data || !width || !height) return null;

	const bytes = Buffer.from(data.buffer, data.byteOffset, data.byteLength);
	if (kind === GRAYSCALE_1BPP) {
		return { data: expandBlackAndWhite(bytes, width, height), channels: 1, height, width };
	}
	if (kind === RGB_24BPP) return { data: bytes, channels: 3, height, width };
	if (kind === RGBA_32BPP) return { data: bytes, channels: 4, height, width };

	const perPixel = bytes.length / (width * height);
	if (perPixel === 1) return { data: bytes, channels: 1, height, width };
	if (perPixel === 3) return { data: bytes, channels: 3, height, width };
	if (perPixel === 4) return { data: bytes, channels: 4, height, width };
	return null;
}

async function toPng(image: RawImage): Promise<Omit<PageImage, 'name'> | null> {
	const pixels = rawPixels(image);
	if (!pixels) return null;

	const { width, height, channels } = pixels;
	const data = await sharp(pixels.data, { raw: { width, height, channels } }).png().toBuffer();
	return { data, height, width };
}

function resolveImage(page: PdfPage, name: string): Promise<RawImage | null> {
	const container = name.startsWith('g_') ? page.commonObjs : page.objs;
	return new Promise((resolve) => {
		container.get(name, (data) => resolve((data as RawImage) ?? null));
	});
}

async function renderPage(
	document: PdfDocument,
	page: PdfPage,
	pageNumber: number
): Promise<PageImage | null> {
	const viewport = page.getViewport({ scale: 1 });
	const scale = OCR_RENDER_DPI / PDF_POINTS_PER_INCH;
	const width = Math.round(viewport.width * scale);
	const height = Math.round(viewport.height * scale);
	if (width * height > MAX_OCR_PIXELS) {
		ocrLog.warn('Skipped a page too large to render for OCR', { page: pageNumber, width, height });
		return null;
	}

	const canvas = document.canvasFactory.create(width, height);
	try {
		await page.render({
			canvas: canvas.canvas,
			canvasContext: canvas.context,
			viewport,
			transform: [scale, 0, 0, scale, 0, 0]
		}).promise;
		const { data } = canvas.context.getImageData(0, 0, width, height);
		const png = await sharp(Buffer.from(data.buffer, data.byteOffset, data.byteLength), {
			raw: { width, height, channels: 4 }
		})
			.flatten({ background: '#ffffff' })
			.greyscale()
			.png()
			.toBuffer();
		return { name: `page_p${pageNumber}`, width, height, data: png };
	} finally {
		document.canvasFactory.destroy(canvas);
	}
}

export async function extractPageImages(
	document: PdfDocument,
	pageNumber: number,
	{ hasNativeText }: { hasNativeText: boolean }
): Promise<PageImage[]> {
	const page = await document.getPage(pageNumber);

	try {
		const { fnArray, argsArray } = await page.getOperatorList();

		// Mixed-raster scans draw their text as 1-bit image masks, often one per glyph, over a
		// blank background image, and a rotated page stores its scan unrotated; only the
		// rendered page shows that text in place and upright
		const rotated = page.rotate % 360 !== 0;
		const needsRender = fnArray.some(
			(operator) =>
				PAINT_IMAGE_MASK_OPERATORS.has(operator) ||
				(rotated && (operator === PAINT_IMAGE_XOBJECT || operator === PAINT_INLINE_IMAGE_XOBJECT))
		);
		if (!hasNativeText && needsRender) {
			const rendered = await renderPage(document, page, pageNumber);
			if (rendered) return [rendered];
		}

		const images: PageImage[] = [];
		const seen = new Set<string>();

		for (let index = 0; index < fnArray.length; index += 1) {
			const operator = fnArray[index];
			const isInline = operator === PAINT_INLINE_IMAGE_XOBJECT;
			if (!isInline && operator !== PAINT_IMAGE_XOBJECT) continue;

			const operand = argsArray[index][0];
			const name = isInline ? `inline_p${pageNumber}_${index + 1}` : String(operand);
			if (seen.has(name)) continue;
			seen.add(name);

			const raw = isInline ? (operand as RawImage) : await resolveImage(page, name);
			if (!raw) continue;
			if (raw.width && raw.height && raw.width * raw.height > MAX_OCR_PIXELS) {
				ocrLog.warn('Skipped an image too large to OCR', {
					page: pageNumber,
					image: name,
					width: raw.width,
					height: raw.height
				});
				continue;
			}

			const png = await toPng(raw);
			if (!png) continue;

			images.push({ name, ...png });
		}

		return images;
	} finally {
		page.cleanup();
	}
}
