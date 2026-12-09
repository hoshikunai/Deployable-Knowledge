from __future__ import annotations

import json
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from beir import util


BEIR_DATASET_BASE_URL = (
    "https://public.ukp.informatik.tu-darmstadt.de/"
    "thakur/BEIR/datasets"
)
DATASET_NAME_PATTERN = re.compile(r"^[a-z0-9][a-z0-9-]*$")
# PDF datasets (built by build_pdf_dataset.py) carry this manifest; their corpus.jsonl lists
# one entry per page, and the PDFs themselves are uploaded through the app's file ingestion.
PDF_MANIFEST = "pdf-manifest.json"
# Corpora built from private documents by private_corpus.py. Git ignores their folders, and they
# are listed from this file in each folder rather than named in DATASETS.
PRIVATE_DATASET_PREFIX = "private-"
PRIVATE_CORPUS_INFO = "private-corpus.json"
# How PDFs are parsed at ingestion: "standard" is the app default (pdf-parse tables);
# "docling" turns on table recognition (Heron layout + TableFormer). OCR is the same for both.
DOCUMENT_PARSING_MODES = ("standard", "docling", "docling-cleanup", "image-descriptions")
TABLE_RECOGNITION_MODES = ("docling", "docling-cleanup")
# Where llama.cpp embeds, mapped to the app's embedding device setting. "vulkan" is the app's
# "gpu", which refuses to fall back to the CPU. "gpus" is "gpu" too, served by one CUDA worker
# process per NVIDIA GPU (RAG_EMBEDDING_WORKERS) while several documents ingest at once.
EMBEDDING_DEVICE_SETTINGS = {"auto": "auto", "cpu": "cpu", "vulkan": "gpu", "gpus": "gpu"}
# The llama.cpp backend each fixed device must report.
EMBEDDING_DEVICE_BACKENDS = {"cpu": "cpu", "vulkan": "vulkan", "gpus": "cuda"}
# A PDF manifest may score some qrel splits by page and others by whole document.
RANKING_UNITS = ("page", "document")
# Qrel splits the harness accepts; "doc" is the whole-document split of a PDF dataset.
QUERY_SPLITS = ("test", "train", "dev", "doc")


def nvidia_gpu_names() -> list[str]:
    """NVIDIA GPUs in PCI bus order, which is how the app's CUDA workers number them."""
    try:
        listing = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True, text=True, check=True, timeout=30,
        ).stdout
    except (OSError, subprocess.SubprocessError) as error:
        raise RuntimeError(f"The gpus embedding device needs nvidia-smi: {error}") from error
    return [line.strip() for line in listing.splitlines() if line.strip()]


@dataclass(frozen=True)
class DatasetInfo:
    name: str
    description: str
    splits: tuple[str, ...]
    corpus_size: str
    test_queries: str


DATASETS = (
    DatasetInfo(
        name="scifact",
        description="Scientific claim-to-evidence retrieval",
        splits=("train", "test"),
        corpus_size="5K",
        test_queries="300",
    ),
    DatasetInfo(
        # Built locally by dedup_experiment/make_scifact_dup.py; not downloadable.
        name="scifact-dup",
        description="SciFact with duplicated relevant documents (dedup experiment)",
        splits=("test",),
        corpus_size="5.5K",
        test_queries="300",
    ),
    DatasetInfo(
        name="nfcorpus",
        description="Biomedical and nutrition information retrieval",
        splits=("train", "dev", "test"),
        corpus_size="3.6K",
        test_queries="323",
    ),
    DatasetInfo(
        name="arguana",
        description="Counterargument retrieval",
        splits=("test",),
        corpus_size="8.67K",
        test_queries="1,406",
    ),
    DatasetInfo(
        name="scidocs",
        description="Scientific document citation retrieval",
        splits=("test",),
        corpus_size="25K",
        test_queries="1,000",
    ),
    DatasetInfo(
        name="fiqa",
        description="Financial question-to-answer retrieval",
        splits=("train", "dev", "test"),
        corpus_size="57K",
        test_queries="648",
    ),
    DatasetInfo(
        name="trec-covid",
        description="COVID-19 literature retrieval (lexical-favoured: BM25 is a strong baseline)",
        splits=("test",),
        corpus_size="171K",
        test_queries="50",
    ),
    DatasetInfo(
        name="webis-touche2020",
        description="Argument retrieval, Touché-2020 (lexical-favoured: BM25 beats dense models)",
        splits=("test",),
        corpus_size="382K",
        test_queries="49",
    ),
    # The three T2-RAGBench subsets, built locally by build_t2ragbench_dataset.py; not
    # downloadable. Their test split holds every question of the source splits, as the paper
    # reports, and each question has one gold context.
    DatasetInfo(
        name="t2rag-finqa",
        description="Financial report pages with tables, T2-RAGBench FinQA (lexical-favoured)",
        splits=("test",),
        corpus_size="2.8K",
        test_queries="8,281",
    ),
    DatasetInfo(
        name="t2rag-convfinqa",
        description="Financial report pages with tables, T2-RAGBench ConvFinQA (lexical-favoured)",
        splits=("test",),
        corpus_size="1.8K",
        test_queries="3,458",
    ),
    DatasetInfo(
        name="t2rag-tatdqa",
        description="Financial report pages with tables, T2-RAGBench TAT-DQA (lexical-favoured)",
        splits=("test",),
        corpus_size="2.7K",
        test_queries="11,349",
    ),
    DatasetInfo(
        # Built locally by build_pdf_dataset.py from the app's PDF eval set; not downloadable.
        name="pdf-eval",
        description="Air Force publications as PDFs, scored by page (X queries target tables)",
        splits=("test",),
        corpus_size="8 PDFs, 1,071 pages",
        test_queries="81",
    ),
    DatasetInfo(
        # Built locally by build_openrag_dataset.py from Vectara's Open RAG Benchmark (arXiv);
        # "test" scores pages of the aligned section, "doc" scores whole papers.
        name="openrag-arxiv",
        description="arXiv papers as PDFs (Open RAG Benchmark); test scores pages, doc scores papers",
        splits=("test", "doc"),
        corpus_size="250 PDFs (default subset)",
        test_queries="~700",
    ),
    DatasetInfo(
        # Built locally by build_ohr_bench_dataset.py from OHR-Bench (finance, academic, manual
        # and administration by default); query groups label table evidence and scanned pages.
        name="ohr-bench",
        description="OHR-Bench PDFs in four table-heavy domains, scored by page (1,909 table queries)",
        splits=("test", "doc"),
        corpus_size="383 PDFs, 6,209 pages",
        test_queries="5,029",
    ),
    DatasetInfo(
        # Built locally by build_financebench_dataset.py from FinanceBench's open-source sample.
        name="financebench",
        description="SEC filings as PDFs (FinanceBench), mostly financial-table questions, scored by page",
        splits=("test", "doc"),
        corpus_size="84 PDFs, 12,013 pages",
        test_queries="150",
    ),
    DatasetInfo(
        # Built locally by build_mmlongbench_dataset.py from MMLongBench-Doc.
        name="mmlongbench-doc",
        description="Long mixed PDFs (MMLongBench-Doc), scored by page (209 table queries)",
        splits=("test", "doc"),
        corpus_size="132 PDFs, 6,252 pages",
        test_queries="825",
    ),
)


def discover_private_datasets(datasets_root: Path) -> tuple[DatasetInfo, ...]:
    """Private corpora built on this machine, from their private-corpus.json."""
    found = []
    for path in sorted(datasets_root.glob(f"{PRIVATE_DATASET_PREFIX}*/{PRIVATE_CORPUS_INFO}")):
        try:
            info = json.loads(path.read_text(encoding="utf-8"))
            found.append(DatasetInfo(
                name=path.parent.name,
                description=info["description"],
                splits=tuple(info["splits"]),
                corpus_size=info["corpusSize"],
                test_queries=f"{info['testQueries']:,}",
            ))
        except (ValueError, KeyError, TypeError) as error:
            raise RuntimeError(f"Invalid {path}: {error}") from error
    return tuple(found)


DATASETS += discover_private_datasets(Path(__file__).resolve().parent / "datasets")


def validate_dataset_name(dataset: str) -> str:
    if not DATASET_NAME_PATTERN.fullmatch(dataset):
        raise ValueError(f"Invalid BEIR dataset name: {dataset}")
    return dataset


def dataset_url(dataset: str) -> str:
    name = validate_dataset_name(dataset)
    return f"{BEIR_DATASET_BASE_URL}/{name}.zip"


def load_pdf_manifest(dataset_path: Path) -> dict[str, Any] | None:
    path = dataset_path / PDF_MANIFEST
    if not path.is_file():
        return None
    manifest = json.loads(path.read_text(encoding="utf-8"))
    documents = manifest.get("documents")
    if not isinstance(documents, list) or not documents or not all(
        isinstance(item, dict)
        and isinstance(item.get("id"), str)
        and isinstance(item.get("file"), str)
        and isinstance(item.get("pages"), int)
        and item["pages"] > 0
        for item in documents
    ):
        raise RuntimeError(f"Invalid PDF manifest: {path}")
    split_units = manifest.get("splitUnits", {})
    if not isinstance(split_units, dict) or not all(
        isinstance(split, str) and unit in RANKING_UNITS for split, unit in split_units.items()
    ):
        raise RuntimeError(f"Invalid splitUnits in PDF manifest: {path}")
    return manifest


def split_ranking_unit(manifest: dict[str, Any] | None, split: str) -> str:
    """What a split's qrels judge: a text corpus's documents, or a PDF's pages unless the
    manifest names the split a whole-document split."""
    if manifest is None:
        return "document"
    return manifest.get("splitUnits", {}).get(split, "page")


def is_pdf_dataset(dataset_path: Path) -> bool:
    return (dataset_path / PDF_MANIFEST).is_file()


def download_dataset(dataset: str, datasets_root: Path) -> Path:
    # Datasets already on disk (including locally built ones such as scifact-dup) are used
    # as they are; BEIR's helper would otherwise try to download a missing archive.
    local = datasets_root / dataset
    if all((local / name).is_file() for name in ("corpus.jsonl", "queries.jsonl")):
        return local
    datasets_root.mkdir(parents=True, exist_ok=True)
    downloaded_path = util.download_and_unzip(
        dataset_url(dataset),
        str(datasets_root),
    )
    return Path(downloaded_path)
