import { spawn, type ChildProcess } from 'node:child_process';
import { createRequire } from 'node:module';
import { pathToFileURL } from 'node:url';
import type { Token } from 'node-llama-cpp';
import type { EmbeddingBackend } from '#lib/types';
import { createLogger } from '#lib/server/logging';

type WorkerGpu = Extract<EmbeddingBackend, 'cuda' | 'vulkan'>;

export type EmbeddingWorkerDevice = { gpu: WorkerGpu; index: number };

export type EmbeddingWorkerModel = {
	modelPath: string;
	// Omitted: the model's training context, which only a fully loaded model reports.
	contextSize?: number;
	threads: number;
};

type PendingEmbedding = {
	resolve: (vector: readonly number[]) => void;
	reject: (error: Error) => void;
};

type WorkerHandle = {
	label: string;
	child: ChildProcess;
	pending: Map<number, PendingEmbedding>;
	exited: boolean;
};

type ReplyMessage = { id: number; vector?: number[]; error?: string };

const VISIBLE_DEVICES_ENV: Record<WorkerGpu, string> = {
	cuda: 'CUDA_VISIBLE_DEVICES',
	vulkan: 'GGML_VK_VISIBLE_DEVICES'
};

const log = createLogger('embedding');

// Each worker sees one GPU and embeds one request at a time on its own context.
const WORKER_SOURCE = `
import(process.argv[2]).then(async ({ getLlama, LlamaLogLevel }) => {
	const { gpu, modelPath, contextSize, threads } = JSON.parse(process.argv[3]);
	const llama = await getLlama({ gpu, build: 'never', logLevel: LlamaLogLevel.error, progressLogs: false });
	if (llama.gpu !== gpu) throw new Error('llama.cpp loaded ' + (llama.gpu || 'cpu') + ', not ' + gpu);
	const model = await llama.loadModel({ modelPath, gpuLayers: 'max' });
	const size = contextSize ?? model.trainContextSize;
	const context = await model.createEmbeddingContext({ contextSize: size, batchSize: size, threads });
	let queue = Promise.resolve();
	process.on('message', ({ id, tokens }) => {
		queue = queue.then(async () => {
			try {
				const { vector } = await context.getEmbeddingFor(Array.from(tokens));
				process.send({ id, vector: Array.from(vector) });
			} catch (error) {
				process.send({ id, error: String(error?.message ?? error) });
			}
		});
	});
	process.on('disconnect', () => process.exit(0));
	process.send({ ready: true, contextSize: size });
}).catch((error) => {
	process.send({ fatal: String(error?.message ?? error) }, () => process.exit(1));
});
`;

export function parseEmbeddingWorkers(value: string | undefined): EmbeddingWorkerDevice[] {
	if (!value?.trim()) return [];
	return value.split(',').map((entry) => {
		const match = /^(cuda|vulkan):(\d+)$/.exec(entry.trim());
		if (!match) {
			throw new Error(`RAG_EMBEDDING_WORKERS entry "${entry}" must look like cuda:0 or vulkan:1.`);
		}
		return { gpu: match[1] as WorkerGpu, index: Number(match[2]) };
	});
}

function isReply(message: unknown): message is ReplyMessage {
	return typeof message === 'object' && message !== null && 'id' in message;
}

function failPending(worker: WorkerHandle, error: Error): void {
	for (const request of worker.pending.values()) request.reject(error);
	worker.pending.clear();
}

function startWorker(device: EmbeddingWorkerDevice, model: EmbeddingWorkerModel) {
	const moduleUrl = pathToFileURL(createRequire(import.meta.url).resolve('node-llama-cpp')).href;
	const label = `${device.gpu}:${device.index}`;
	const config = JSON.stringify({ gpu: device.gpu, ...model });
	const child = spawn(process.execPath, ['-', moduleUrl, config], {
		env: {
			...process.env,
			CUDA_DEVICE_ORDER: 'PCI_BUS_ID',
			[VISIBLE_DEVICES_ENV[device.gpu]]: String(device.index)
		},
		stdio: ['pipe', 'inherit', 'inherit', 'ipc'],
		serialization: 'advanced'
	});
	child.stdin?.on('error', () => undefined);
	child.stdin?.end(WORKER_SOURCE);

	const worker: WorkerHandle = { label, child, pending: new Map(), exited: false };
	const ready = new Promise<number>((resolve, reject) => {
		child.once('error', reject);
		child.once('exit', (code) => reject(new Error(`exited (code ${code}) before it was ready`)));
		child.on('message', (message: unknown) => {
			if (typeof message !== 'object' || message === null) return;
			if ('ready' in message && 'contextSize' in message) resolve(Number(message.contextSize));
			if ('fatal' in message) reject(new Error(String(message.fatal)));
		});
	});

	child.on('message', (message: unknown) => {
		if (!isReply(message)) return;
		const request = worker.pending.get(message.id);
		if (!request) return;
		worker.pending.delete(message.id);
		if (message.vector) request.resolve(message.vector);
		else request.reject(new Error(`Embedding worker ${label} failed: ${message.error}`));
	});
	child.on('exit', (code) => {
		worker.exited = true;
		failPending(worker, new Error(`Embedding worker ${label} exited (code ${code}).`));
	});

	return { worker, ready };
}

// llama.cpp splits one model across every GPU it sees and runs the layers in turn, so the only
// way to embed on several GPUs at once is a separate process per GPU, each with its own model.
export class EmbeddingWorkerPool {
	private nextId = 0;

	private constructor(
		private readonly workers: WorkerHandle[],
		readonly contextSize: number
	) {}

	static async start(
		devices: EmbeddingWorkerDevice[],
		model: EmbeddingWorkerModel
	): Promise<EmbeddingWorkerPool> {
		const started = devices.map((device) => startWorker(device, model));
		const results = await Promise.allSettled(started.map(({ ready }) => ready));
		const failures = results.flatMap((result, index) =>
			result.status === 'rejected' ? [`${started[index].worker.label}: ${result.reason}`] : []
		);
		const [first] = results;
		const contextSize = first.status === 'fulfilled' ? first.value : 0;
		const pool = new EmbeddingWorkerPool(
			started.map(({ worker }) => worker),
			contextSize
		);
		if (failures.length > 0) {
			await pool.dispose();
			throw new Error(`Embedding workers failed to start (${failures.join('; ')}).`);
		}
		log.info('Embedding workers ready', {
			workers: started.map(({ worker }) => worker.label).join(', ')
		});
		return pool;
	}

	embed(tokens: Token[]): Promise<readonly number[]> {
		const live = this.workers.filter((worker) => !worker.exited);
		if (live.length === 0) return Promise.reject(new Error('No embedding worker is running.'));
		const worker = live.reduce((least, candidate) =>
			candidate.pending.size < least.pending.size ? candidate : least
		);
		const id = this.nextId++;
		return new Promise((resolve, reject) => {
			worker.pending.set(id, { resolve, reject });
			worker.child.send({ id, tokens: Uint32Array.from(tokens) }, (error) => {
				if (!error) return;
				worker.pending.delete(id);
				reject(error);
			});
		});
	}

	async dispose(): Promise<void> {
		await Promise.all(
			this.workers.map(
				(worker) =>
					new Promise<void>((resolve) => {
						const { child } = worker;
						if (worker.exited || child.pid === undefined || child.exitCode !== null) {
							return resolve();
						}
						child.once('exit', () => resolve());
						child.kill();
					})
			)
		);
	}
}
