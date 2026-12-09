from __future__ import annotations

from contextlib import closing

import argparse
import json
import os
import subprocess
import sys
import time
import socket
import signal
import sqlite3
import hashlib
from datetime import datetime
from pathlib import Path
from typing import Any, BinaryIO
from urllib import error, request

from dataset_catalog import (DATASETS, QUERY_SPLITS, download_dataset, is_pdf_dataset,
    nvidia_gpu_names, validate_dataset_name)
from app_client import APP_DEFAULT_EMBEDDING_MODEL


HARNESS_ROOT = Path(__file__).resolve().parent
REPOSITORY_ROOT = HARNESS_ROOT.parent.parent
DATASETS_ROOT = HARNESS_ROOT / "datasets"
RUNS_ROOT = HARNESS_ROOT / "runs"
RUNTIME_ROOT = REPOSITORY_ROOT / ".cache" / "beir"
SERVER_ENTRYPOINT = REPOSITORY_ROOT / "build" / "index.js"
MIGRATIONS_ROOT = REPOSITORY_ROOT / "drizzle"
SHARED_MODEL_CACHE = REPOSITORY_ROOT / ".cache" / "transformersjs"
SHARED_EMBEDDING_CACHE = REPOSITORY_ROOT / ".cache" / "embeddings"
# TableFormer/Heron models and Tesseract data, so PDF ingestion runs offline in every runtime
SHARED_TABLE_CACHE = REPOSITORY_ROOT / ".cache" / "tables"
SHARED_OCR_CACHE = REPOSITORY_ROOT / ".cache" / "tessdata"
# SmolVLM descriptions keyed by image content, so every corpus copy reuses earlier ones
SHARED_IMAGE_DESCRIPTION_CACHE = REPOSITORY_ROOT / ".cache" / "image-descriptions"
sys.path.insert(0, str(REPOSITORY_ROOT))
from benchmarks.benchmark_lease import (MemoryWatchdog, memory_preflight,
    BenchmarkLease, TimedOutError, MemoryPausedError, PREPARE_MIN_AVAILABLE, QUERY_MIN_AVAILABLE)
from benchmarks.benchmark_lease import start_identity, atomic_json
from benchmarks.process_group import WINDOWS, interrupt_signals, new_group_kwargs, terminate_group


def is_directory_link(path: Path) -> bool:
    """A link to a shared cache (a symlink, or a junction on Windows); never followed or emptied."""
    return path.is_symlink() or path.is_junction()


def link_directory(link: Path, target: Path) -> None:
    """Junctions on Windows need neither admin rights nor Developer Mode, unlike symlinks."""
    if WINDOWS:
        import _winapi
        _winapi.CreateJunction(str(target), str(link))
    else:
        link.symlink_to(target, target_is_directory=True)


def port_is_available(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind(("127.0.0.1", port))
        except OSError:
            return False
        return True


def select_available_port(preferred: int) -> int:
    if port_is_available(preferred):
        return preferred
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run deterministic query-count sweeps against isolated BEIR "
            "dataset databases."
        ),
    )
    parser.add_argument(
        "datasets",
        nargs="+",
        help="BEIR dataset names, for example scifact nfcorpus.",
    )
    parser.add_argument("--split", default="test")
    parser.add_argument(
        "--query-counts",
        default="10,50,100,all",
        help="Nested query checkpoints (default: 10,50,100,all).",
    )
    parser.add_argument(
        "--search-depth",
        type=int,
        default=10,
        help="Chunks requested per retrieval method (default: 10).",
    )
    parser.add_argument("--sample-seed", type=int, default=42)
    parser.add_argument("--port", type=int, default=4179)
    parser.add_argument(
        "--startup-timeout",
        type=int,
        default=120,
        help="Seconds to wait for each TypeScript server.",
    )
    parser.add_argument(
        "--no-shared-model-cache",
        action="store_true",
        help="Do not link the repository Transformers.js cache.",
    )
    return parser.parse_args()


def validate_arguments(arguments: argparse.Namespace) -> list[str]:
    if arguments.split not in QUERY_SPLITS:
        raise ValueError(f"--split must be one of {', '.join(QUERY_SPLITS)}")
    if arguments.search_depth < 10:
        raise ValueError("--search-depth must be at least 10")
    if not 1 <= arguments.port <= 65_535:
        raise ValueError("--port must be between 1 and 65535")

    datasets = [validate_dataset_name(value) for value in arguments.datasets]
    if len(set(datasets)) != len(datasets):
        raise ValueError("Each dataset may only appear once in a suite")

    catalog = {dataset.name: dataset for dataset in DATASETS}
    for dataset in datasets:
        info = catalog.get(dataset)
        if info and arguments.split not in info.splits:
            supported = ", ".join(info.splits)
            raise ValueError(
                f"{dataset} has no {arguments.split} split; use {supported}"
            )

    return datasets


def ensure_build_exists() -> None:
    if not SERVER_ENTRYPOINT.is_file():
        raise RuntimeError(
            "The application server build is missing. Run "
            "'npm run build' from the repository root first."
        )


def prepare_runtime(dataset: str, share_model_cache: bool, runtime_id: str | None = None) -> Path:
    runtime = RUNTIME_ROOT / (runtime_id or f"runtime-{dataset}-001")
    marker_path = runtime / "beir-dataset.json"
    database_path = runtime / "app.db"

    runtime.mkdir(parents=True, exist_ok=True)

    if marker_path.exists():
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
        if marker.get("dataset") != dataset:
            raise RuntimeError(
                f"Runtime {runtime} belongs to {marker.get('dataset')}"
            )
    elif database_path.exists():
        raise RuntimeError(
            f"Refusing to reuse unlabelled database {database_path}. "
            "Move it aside or use a clean dataset-specific runtime."
        )
    else:
        marker_path.write_text(
            json.dumps({"dataset": dataset}, indent=2) + "\n",
            encoding="utf-8",
        )

    if share_model_cache:
        for shared in (SHARED_MODEL_CACHE, SHARED_EMBEDDING_CACHE, SHARED_TABLE_CACHE,
                       SHARED_OCR_CACHE, SHARED_IMAGE_DESCRIPTION_CACHE):
            if not shared.is_dir():
                continue
            cache_parent = runtime / ".cache"
            cache_parent.mkdir(parents=True, exist_ok=True)
            runtime_cache = cache_parent / shared.name
            if not runtime_cache.exists() and not is_directory_link(runtime_cache):
                link_directory(runtime_cache, shared.resolve())

    return runtime


def heartbeat(base_url: str, timeout: float = 2) -> bool:
    try:
        with request.urlopen(f"{base_url}/heartbeat", timeout=timeout):
            return True
    except (error.URLError, TimeoutError):
        return False


def tail(path: Path, line_count: int = 30) -> str:
    if not path.exists():
        return ""
    return "\n".join(
        path.read_text(encoding="utf-8", errors="replace")
        .splitlines()[-line_count:]
    )


def validate_existing_runtime_schema(runtime: Path, dataset: str | None = None,
                                     mapping: Path | None = None) -> dict[str, Any]:
    marker = runtime / "beir-dataset.json"
    if dataset is not None:
        if not marker.is_file() or json.loads(marker.read_text()).get("dataset") != dataset:
            raise RuntimeError("Existing runtime dataset marker mismatch")
    database_path = runtime / "app.db"
    with closing(sqlite3.connect(database_path.resolve().as_uri() + "?mode=ro", uri=True)) as database:
        existing_tables = {
            row[0]
            for row in database.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }
        required_tables = {
            "__drizzle_migrations",
            "app_state",
            "documents",
            "document_chunks",
        }
        if not required_tables.issubset(existing_tables):
            raise RuntimeError(
                "Existing benchmark database is missing required tables: "
                f"{sorted(required_tables - existing_tables)}"
            )
        migration_count = database.execute(
            "SELECT COUNT(*) FROM __drizzle_migrations"
        ).fetchone()[0]
        if migration_count < 1:
            raise RuntimeError("Existing benchmark database has no applied migration")
        columns = {row[1] for row in database.execute("PRAGMA table_info(__drizzle_migrations)")}
        migration_column = "hash" if "hash" in columns else None
        migrations = database.execute(f"SELECT {migration_column} FROM __drizzle_migrations ORDER BY id").fetchall() if migration_column else database.execute("SELECT * FROM __drizzle_migrations ORDER BY id").fetchall()
        migration_hash = hashlib.sha256(json.dumps(migrations).encode()).hexdigest()
        if mapping is not None:
            value = json.loads(mapping.read_text())
            expected = set(value.get("applicationToBeir", {}))
            actual = {row[0] for row in database.execute("SELECT id FROM documents")}
            if actual != expected:
                raise RuntimeError("Existing runtime document IDs do not match mapping")
    ids_hash = hashlib.sha256(json.dumps(sorted(actual)).encode()).hexdigest() if mapping is not None else None
    return {"dataset": dataset, "migrationHash": migration_hash, "documentCount": len(actual) if mapping is not None else None, "documentIdsHash": ids_hash}


def pipeline_environment(pipeline: dict[str, Any] | None) -> dict[str, str]:
    if pipeline is None:
        return {}
    return {
        "RAG_HYBRID_FUSION": pipeline.get("fusion", "rrf"),
        "RAG_HYBRID_RERANKER": pipeline["reranker"] or "none",
        "RAG_RETRIEVAL_MULTIPLIER": str(pipeline["retrievalMultiplier"]),
        "RAG_RERANK_MULTIPLIER": str(pipeline["rerankMultiplier"]),
        "RAG_RRF_K": str(pipeline["rrfRankConstant"]),
        "RAG_RERANK_MAX_TOKENS": str(pipeline["rerankMaxTokens"]),
        "RAG_HYBRID_DEDUP": pipeline.get("dedup", "none"),
        "RAG_HYBRID_DOC_CAP": str(pipeline.get("maxChunksPerDocument", 2)),
        "RAG_RRF_SEMANTIC_WEIGHT": str(pipeline.get("rrfSemanticWeight", 1)),
        "RAG_RRF_BM25_WEIGHT": str(pipeline.get("rrfBm25Weight", 1)),
        "RAG_RRF_LEVEL": pipeline.get("fusionLevel", "chunk"),
        "RAG_HYBRID_DOCUMENT_ORDER": pipeline.get("documentOrder", "none"),
        "RAG_RERANK_TITLE": "true" if pipeline.get("rerankTitle") else "false",
    }


def embedding_environment(embedding_model: str | None) -> dict[str, str]:
    """The model that embeds chunks at ingestion and queries at search; None keeps the default."""
    if embedding_model in (None, APP_DEFAULT_EMBEDDING_MODEL):
        return {}
    return {"RAG_EMBEDDING_MODEL": embedding_model}


def chunking_environment(chunking: dict[str, Any] | None) -> dict[str, str]:
    """Ingestion-time chunk sizing; None keeps the app's default character chunking."""
    if chunking is None:
        return {}
    return {
        "RAG_CHUNK_MAX_TOKENS": str(chunking["maxTokens"]),
        "RAG_CHUNK_OVERLAP_TOKENS": str(chunking["overlapTokens"]),
    }


def vulkan_environment(vulkan_device: int | None) -> dict[str, str]:
    """llama.cpp sees only this Vulkan device; None or -1 leaves every device visible."""
    if vulkan_device is None or vulkan_device < 0:
        return {}
    return {"GGML_VK_VISIBLE_DEVICES": str(vulkan_device)}


def embedding_worker_environment(embedding_device: str | None) -> dict[str, str]:
    """The gpus device embeds in one CUDA worker process per NVIDIA GPU."""
    if embedding_device != "gpus":
        return {}
    gpus = nvidia_gpu_names()
    if not gpus:
        raise RuntimeError("The gpus embedding device found no NVIDIA GPU")
    return {"RAG_EMBEDDING_WORKERS": ",".join(f"cuda:{index}" for index in range(len(gpus)))}


def selected_vulkan_device(arguments: argparse.Namespace) -> int | None:
    """The gpus device uses every NVIDIA GPU, so the Vulkan device setting does not apply."""
    if getattr(arguments, "embedding_device", None) == "gpus":
        return None
    return getattr(arguments, "vulkan_device", None)


def parsing_environment(document_parsing: str | None) -> dict[str, str]:
    """PDF cleanups and image descriptions exist only behind server flags; table recognition is
    switched over HTTP."""
    if document_parsing == "docling-cleanup":
        return {"RAG_PDF_PAGE_CLEANUP": "true"}
    if document_parsing == "image-descriptions":
        return {"RAG_PDF_IMAGE_DESCRIPTIONS": "true"}
    return {}


def start_server(
    runtime: Path,
    base_url: str,
    port: int,
    startup_timeout: int,
    reuse_existing_schema: bool = False,
    dataset: str | None = None,
    mapping: Path | None = None,
    pipeline: dict[str, Any] | None = None,
    chunking: dict[str, Any] | None = None,
    embedding_model: str | None = None,
    document_parsing: str | None = None,
    low_memory_pdf_prepare: bool = False,
    vulkan_device: int | None = None,
    embedding_device: str | None = None,
) -> tuple[subprocess.Popen[bytes], BinaryIO, Path]:
    if heartbeat(base_url):
        raise RuntimeError(
            f"A server is already responding at {base_url}. Stop it before "
            "running the isolated suite."
        )

    if reuse_existing_schema:
        validate_existing_runtime_schema(runtime, dataset=dataset, mapping=mapping)

    log_path = runtime / "server.log"
    log_file = log_path.open("ab")
    environment = {
        **os.environ,
        "HOST": "127.0.0.1",
        "PORT": str(port),
        "ORIGIN": base_url,
        # As in electron/server.ts: adapter-node takes the scheme from this header (default
        # https), and SvelteKit's CSRF check compares it with the Origin of form uploads.
        "PROTOCOL_HEADER": "x-forwarded-proto",
        "BODY_SIZE_LIMIT": "Infinity",
        "DK_MIGRATIONS_DIR": str(MIGRATIONS_ROOT),
        **pipeline_environment(pipeline),
        **chunking_environment(chunking),
        **embedding_environment(embedding_model),
        **parsing_environment(document_parsing),
        **vulkan_environment(vulkan_device),
        **embedding_worker_environment(embedding_device),
        "RAG_LOW_MEMORY_PDF_PREPARE": "true" if low_memory_pdf_prepare else "false",
    }
    if low_memory_pdf_prepare and sys.platform.startswith("linux"):
        # The renderer allocates large native buffers. Limit glibc arenas and trim freed
        # heap pages between PDFs instead of retaining the high-water mark of each thread.
        environment.setdefault("MALLOC_ARENA_MAX", "2")
        environment.setdefault("MALLOC_TRIM_THRESHOLD_", str(128 * 1024))
    if reuse_existing_schema:
        environment.pop("DK_MIGRATIONS_DIR", None)
    process = subprocess.Popen(
        ["node", str(SERVER_ENTRYPOINT)],
        cwd=runtime,
        env=environment,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        **new_group_kwargs(),
    )
    marker = runtime / 'benchmark-owner.json'
    atomic_json(marker, {'pid':process.pid,'startIdentity':start_identity(process.pid),'pgid':process.pid,'command':'node '+str(SERVER_ENTRYPOINT),'runtimePath':str(runtime.resolve()),'port':port,'heartbeatAt':time.time()})
    process._benchmark_marker = marker
    deadline = time.monotonic() + startup_timeout

    try:
        while time.monotonic() < deadline:
            if process.poll() is not None:
                log_file.flush()
                raise RuntimeError(
                    f"The server exited with status {process.returncode}.\n"
                    f"{tail(log_path)}"
                )
            if heartbeat(base_url):
                return process, log_file, log_path
            time.sleep(0.5)

        raise RuntimeError(
            f"The server did not become ready within {startup_timeout}s.\n"
            f"{tail(log_path)}"
        )
    except BaseException:
        terminate_group(process.pid)
        process.wait(timeout=15)
        marker.unlink(missing_ok=True)
        log_file.close()
        raise


def stop_server(
    process: subprocess.Popen[bytes],
    log_file: BinaryIO,
) -> None:
    if process.poll() is None:
        terminate_group(process.pid)
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=15)
    marker = getattr(process, '_benchmark_marker', None)
    if marker and marker.exists(): marker.unlink()
    log_file.close()


def harness_options(arguments: argparse.Namespace, prepare_runtime_path: Path | None) -> list[str]:
    """Optional run.py flags; run.py records and checks the Vulkan device the server sees."""
    options: list[str] = []
    vulkan_device = selected_vulkan_device(arguments)
    if getattr(arguments, "pipeline", None) is not None:
        options += ["--pipeline-json", json.dumps(arguments.pipeline)]
    if getattr(arguments, "corpus", None) is not None:
        options += ["--corpus-json", json.dumps(arguments.corpus)]
    if getattr(arguments, "document_parsing", None) is not None:
        options += ["--document-parsing", arguments.document_parsing]
    if getattr(arguments, "embedding_device", None) is not None:
        options += ["--embedding-device", arguments.embedding_device]
    if vulkan_device is not None and vulkan_device >= 0:
        options += ["--vulkan-device", str(vulkan_device)]
    if getattr(arguments, "prepare_only", False):
        options.append("--prepare-only")
    if prepare_runtime_path is not None:
        options += ["--prepare-runtime", str(prepare_runtime_path)]
    if getattr(arguments, "resume", False):
        options.append("--resume")
    return options


def run_dataset(
    dataset: str,
    arguments: argparse.Namespace,
    suite_id: str,
    lease_owner: BenchmarkLease | None = None,
) -> dict[str, Any]:
    if lease_owner is None:
        memory_preflight(PREPARE_MIN_AVAILABLE if getattr(arguments, "prepare_only", False)
                         else QUERY_MIN_AVAILABLE)
        with BenchmarkLease(runName=suite_id, dataset=dataset, port=arguments.port) as owner:
            return run_dataset(dataset, arguments, suite_id, owner)
    if lease_owner.fd is None or lease_owner.metadata.get('pid') != os.getpid():
        raise RuntimeError('invalid lease owner')
    dataset_path = download_dataset(dataset, DATASETS_ROOT)
    prepare = getattr(arguments, "prepare_only", False)
    pdf_prepare = prepare and is_pdf_dataset(dataset_path)
    runtime = prepare_runtime(
        dataset,
        share_model_cache=not arguments.no_shared_model_cache,
        runtime_id=getattr(arguments, "runtime_id", None),
    )
    runtime_identity = validate_existing_runtime_schema(
        runtime, dataset=dataset,
        mapping=getattr(arguments, "reuse_document_mapping", None)
        if getattr(arguments, "reuse_existing_runtime", False) else None,
    ) if getattr(arguments, "reuse_existing_runtime", False) else None
    port = select_available_port(arguments.port)
    base_url = f"http://127.0.0.1:{port}"
    process, log_file, log_path = start_server(
        runtime,
        base_url,
        port,
        arguments.startup_timeout,
        reuse_existing_schema=getattr(arguments, "reuse_existing_schema", False),
        dataset=dataset,
        mapping=getattr(arguments, "reuse_document_mapping", None)
        if getattr(arguments, "reuse_existing_runtime", False) else None,
        pipeline=getattr(arguments, "pipeline", None),
        chunking=getattr(arguments, "chunking", None),
        embedding_model=getattr(arguments, "embedding_model", None),
        document_parsing=getattr(arguments, "document_parsing", None),
        low_memory_pdf_prepare=pdf_prepare,
        vulkan_device=selected_vulkan_device(arguments),
        embedding_device=getattr(arguments, "embedding_device", None),
    )
    run_name = getattr(arguments, "run_name", None) or f"{suite_id}-{arguments.split}"
    run_directory = RUNS_ROOT / f"{dataset}-{run_name}"
    child: subprocess.Popen[bytes] | None = None

    try:
        command = [
                sys.executable,
                "-u",  # unbuffered, so progress reaches logs and the GUI as it happens
                str(HARNESS_ROOT / "run.py"),
                "--dataset",
                dataset,
                "--split",
                arguments.split,
                "--base-url",
                base_url,
                "--search-depth",
                str(arguments.search_depth),
                "--query-counts",
                arguments.query_counts,
                "--sample-seed",
                str(arguments.sample_seed),
                "--run-name",
                run_name,
            ]
        if getattr(arguments, "reuse_existing_runtime", False):
            command += ["--reuse-existing-runtime", "--reuse-document-mapping",
                        str(arguments.reuse_document_mapping), "--runtime-fingerprint",
                        hashlib.sha256(json.dumps(runtime_identity, sort_keys=True).encode()).hexdigest()]
        command += harness_options(arguments, runtime if prepare else None)
        child =subprocess.Popen(command, cwd=REPOSITORY_ROOT, **new_group_kwargs())
        resume_command = (f"python benchmarks/rag-evaluation/full_beir_plan.py --execute --resume "
                          f"--dataset {dataset} --run-name {run_name} "
                          f"--search-depth {arguments.search_depth} "
                          f"--timeout-minutes {getattr(arguments, 'timeout_seconds', 2700) // 60}")
        if getattr(arguments, "reuse_existing_runtime", False):
            resume_command += f" --reuse-existing-runtime --reuse-document-mapping {arguments.reuse_document_mapping}"
        if prepare:
            resume_command = f"npm run bench -- resume {dataset}-{run_name}"
        supervisor_directory = RUNS_ROOT / f".supervisor-{dataset}-{run_name}"
        watchdog = MemoryWatchdog([process.pid, child.pid], ceiling=getattr(arguments, "memory_ceiling", 7*1024**3), warning=getattr(arguments, "memory_warning", 6*1024**3), resume_command=resume_command, status_path=supervisor_directory/'status.json', samples_path=supervisor_directory/'memory-samples.jsonl')
        deadline = time.monotonic() + getattr(arguments, "timeout_seconds", 10**9)
        while child.poll() is None:
            if watchdog.poll() == "memory-paused":
                terminate_group(child.pid)
                child.wait(timeout=15)
                raise MemoryPausedError("memory-paused", peak_owned_rss=watchdog.peak,
                    last_sample=watchdog.last, resume_command=watchdog.resume_command)
            if time.monotonic() >= deadline:
                terminate_group(child.pid)
                child.wait(timeout=15)
                raise TimedOutError("benchmark timed out", peak_owned_rss=watchdog.peak,
                    last_sample=watchdog.last, resume_command=watchdog.resume_command)
            time.sleep(min(watchdog.interval, .5))
        try:
            child.wait(timeout=1)
        except subprocess.TimeoutExpired:
            terminate_group(child.pid)
            child.wait(timeout=15)
            raise
        if child.returncode:
            raise subprocess.CalledProcessError(child.returncode, command)
    finally:
        if child is not None and child.poll() is None:
            terminate_group(child.pid)
            try:
                child.wait(timeout=15)
            except subprocess.TimeoutExpired:
                child.kill(); child.wait(timeout=15)
        stop_server(process, log_file)

    summary = {
        "dataset": dataset,
        "runtime": str(runtime.relative_to(REPOSITORY_ROOT)),
        "serverLog": str(log_path.relative_to(REPOSITORY_ROOT)),
        "runDirectory": str(run_directory.relative_to(REPOSITORY_ROOT)),
        "port": port,
    }
    if getattr(arguments, "prepare_only", False):
        return summary
    return {
        **summary,
        "metricsByQueryCount": json.loads(
            (run_directory / "metrics-by-query-count.json").read_text(
                encoding="utf-8"
            )
        ),
    }


def print_summary(results: list[dict[str, Any]]) -> None:
    print("\nSuite summary (largest query checkpoint)")
    print("dataset      queries method     NDCG@10 Recall@10")
    for result in results:
        metrics_by_count = result["metricsByQueryCount"]
        largest_count = max(int(value) for value in metrics_by_count)
        metrics = metrics_by_count[str(largest_count)]
        for method in ("bm25", "semantic", "hybrid"):
            ndcg = metrics[method]["ndcg"]["NDCG@10"]
            recall = metrics[method]["recall"]["Recall@10"]
            print(
                f"{result['dataset']:12} {largest_count:7} "
                f"{method:10} {ndcg:7.4f} {recall:9.4f}"
            )


def main() -> None:
    arguments = parse_arguments()
    datasets = validate_arguments(arguments)
    ensure_build_exists()

    suite_id = datetime.now().strftime("suite-%Y%m%d-%H%M%S-%f")
    suite_directory = RUNS_ROOT / "suites" / suite_id
    suite_directory.mkdir(parents=True, exist_ok=False)
    results: list[dict[str, Any]] = []
    previous_handlers = {
        signum: signal.getsignal(signum)
        for signum in interrupt_signals()
    }

    def interrupted(signum: int, _frame: object) -> None:
        raise KeyboardInterrupt(f"benchmark suite interrupted by signal {signum}")

    for signum in previous_handlers:
        signal.signal(signum, interrupted)

    try:
        for dataset in datasets:
            print(f"\n=== {dataset} ===")
            result = run_dataset(dataset, arguments, suite_id)
            results.append(result)

        summary = {
            "suiteId": suite_id,
            "split": arguments.split,
            "queryCounts": arguments.query_counts,
            "sampleSeed": arguments.sample_seed,
            "searchDepth": arguments.search_depth,
            "results": results,
        }
        summary_path = suite_directory / "summary.json"
        summary_path.write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

        print_summary(results)
        print(f"\nSuite summary written to {summary_path}")
    finally:
        for signum, handler in previous_handlers.items():
            signal.signal(signum, handler)


if __name__ == "__main__":
    main()
