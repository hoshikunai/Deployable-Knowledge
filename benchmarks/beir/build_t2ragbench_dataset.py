"""Build BEIR text datasets from T2-RAGBench (University of Hamburg, EACL 2026; CC-BY-4.0).

Financial-report questions rewritten to make sense without their page. Each question has one
gold context: a report page's text with its table in markdown, about 920 tokens. Each subset
becomes its own dataset, as the paper evaluates them:

    t2rag-finqa       FinQA      (S&P 500 annual reports)
    t2rag-convfinqa   ConvFinQA  (first-turn questions only)
    t2rag-tatdqa      TAT-DQA    (numerical questions only)

Documents carry the context text only; company name and year stay out of them, as in the
papers, so BM25 gains no free matches. Every question of every source split goes into
qrels/test.tsv, since the papers report on all of them and nothing here is trained. The 11
questions the source leaves empty are skipped and listed in t2ragbench.json.

    benchmarks/beir/.venv/bin/python benchmarks/beir/build_t2ragbench_dataset.py
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

from dataset_catalog import validate_dataset_name
from pdf_dataset_tools import fetch, prepare_output

HARNESS_ROOT = Path(__file__).resolve().parent
DATASETS_ROOT = HARNESS_ROOT / "datasets"
REPOSITORY = "G4KMU/t2-ragbench"
# Pinned so a rebuild reads the same questions; VQAonBD was removed before this revision.
REVISION = "adf7fe1541ac37351ce1142544d8e3b43010ed92"
SOURCE_URL = f"https://huggingface.co/datasets/{REPOSITORY}/resolve/{REVISION}/data"
# Subset → (dataset name, metadata files under data/).
SUBSETS: dict[str, tuple[str, tuple[str, ...]]] = {
    "FinQA": ("t2rag-finqa", ("FinQA/train/metadata.jsonl", "FinQA/dev/metadata.jsonl",
                              "FinQA/test/metadata.jsonl")),
    "ConvFinQA": ("t2rag-convfinqa", ("ConvFinQA/turn_0.jsonl",)),
    "TAT-DQA": ("t2rag-tatdqa", ("TAT-DQA/train/metadata.jsonl", "TAT-DQA/dev/metadata.jsonl",
                                 "TAT-DQA/test/metadata.jsonl")),
}


def read_records(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def convert(records: list[dict]) -> tuple[dict[str, str], dict[str, str], dict[str, str], dict]:
    """Contexts, questions and each question's gold context, refusing malformed records."""
    contexts: dict[str, str] = {}
    questions: dict[str, str] = {}
    gold: dict[str, str] = {}
    source_splits: Counter[str] = Counter()
    empty_questions: list[str] = []
    for record in records:
        question_id, context_id = record.get("id"), record.get("context_id")
        question, context = record.get("question"), record.get("context")
        if not all(isinstance(value, str) and value.strip()
                   for value in (question_id, context_id, context)):
            raise RuntimeError(f"Record {question_id!r} lacks an id, context id or context")
        if question_id in questions or question_id in empty_questions:
            raise RuntimeError(f"Question id {question_id} appears twice")
        if contexts.setdefault(context_id, context) != context:
            raise RuntimeError(f"Context {context_id} has two different texts")
        # The source has a few questions whose reformulation came out empty (11 of 23,088 at the
        # pinned revision). Nothing can be searched for them; their pages stay in the corpus.
        if not isinstance(question, str) or not question.strip():
            empty_questions.append(question_id)
            continue
        questions[question_id] = question
        gold[question_id] = context_id
        source_splits[str(record.get("split"))] += 1

    # Distinct ids with identical text become one app document; the harness maps both ids to it.
    texts = Counter(contexts.values())
    summary = {
        "documents": len(contexts),
        "questions": len(questions),
        "duplicateContextTexts": sum(count - 1 for count in texts.values() if count > 1),
        "skippedEmptyQuestions": empty_questions,
        "sourceSplits": dict(sorted(source_splits.items())),
    }
    return contexts, questions, gold, summary


def write_dataset(output: Path, contexts: dict[str, str], questions: dict[str, str],
                  gold: dict[str, str], provenance: dict) -> None:
    (output / "qrels").mkdir(parents=True)
    with (output / "corpus.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
        for context_id, text in contexts.items():
            stream.write(json.dumps({"_id": context_id, "title": "", "text": text}) + "\n")
    with (output / "queries.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
        for question_id, text in questions.items():
            stream.write(json.dumps({"_id": question_id, "text": text}) + "\n")
    with (output / "qrels" / "test.tsv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(["query-id", "corpus-id", "score"])
        writer.writerows([question_id, context_id, 1] for question_id, context_id in gold.items())
    (output / "t2ragbench.json").write_text(json.dumps(provenance, indent=2) + "\n",
                                            encoding="utf-8", newline="\n")


def build(subset: str, output: Path, cache: Path) -> dict:
    _, files = SUBSETS[subset]
    records: list[dict] = []
    checksums: dict[str, str] = {}
    for name in files:
        path = cache / REVISION[:12] / name
        if fetch(f"{SOURCE_URL}/{name}", path):
            print(f"Downloaded {name}")
        checksums[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        records += read_records(path)
    contexts, questions, gold, summary = convert(records)
    write_dataset(output, contexts, questions, gold, {
        "source": f"{REPOSITORY} at {REVISION} (CC-BY-4.0)",
        "subset": subset,
        "sourceSha256": checksums,
        **summary,
    })
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("subsets", nargs="*",
                        help=f"Subsets to build: {', '.join(SUBSETS)} (default: all three).")
    parser.add_argument("--source-cache", type=Path, default=DATASETS_ROOT / ".t2ragbench-source",
                        help="Where the downloaded question files are kept.")
    parser.add_argument("--replace", action="store_true", help="Rebuild existing dataset folders.")
    arguments = parser.parse_args()
    if unknown := sorted(set(arguments.subsets) - set(SUBSETS)):
        parser.error(f"unknown subsets {unknown}; choose from {list(SUBSETS)}")
    cache = arguments.source_cache.expanduser().resolve()
    for subset in arguments.subsets or list(SUBSETS):
        output = DATASETS_ROOT / validate_dataset_name(SUBSETS[subset][0])
        prepare_output(output, arguments.replace)
        summary = build(subset, output, cache)
        print(f"Built {output}: {json.dumps(summary)}")


if __name__ == "__main__":
    main()
