"""Build a BEIR-style page-scored corpus from private PDFs without sending them anywhere.

Every step runs on this machine. Questions are drafted by a local Ollama model, checked by a
person in a local review page, and written as a BEIR PDF dataset (or a plain-text one) that the
harness runs like any other corpus. See report_docs/BUILDING_A_PRIVATE_CORPUS.md.

    python private_corpus.py init   --pdfs D:/source-pdfs --work D:/corpus-work
    python private_corpus.py draft  --work D:/corpus-work --target 150
    python private_corpus.py import --work D:/corpus-work questions.csv
    python private_corpus_review.py --work D:/corpus-work
    python private_corpus.py status --work D:/corpus-work
    python private_corpus.py build  --work D:/corpus-work --name private-manuals
    python private_corpus.py pool   --work D:/corpus-work runs/private-manuals-RUN
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import re
import subprocess
import time
import unicodedata
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from build_pdf_dataset import REPOSITORY_ROOT, page_id
from dataset_catalog import PRIVATE_CORPUS_INFO, PRIVATE_DATASET_PREFIX, validate_dataset_name
from pdf_dataset_tools import (PdfDocument, PdfQuestion, document_id, evidence_on_page,
                               prepare_output, read_page_texts, text_layer, write_pdf_dataset)

HARNESS_ROOT = Path(__file__).resolve().parent
DATASETS_ROOT = HARNESS_ROOT / "datasets"

WORKSPACE = "workspace.json"
PAGES = "pages.json"
DRAFTS = "drafts.jsonl"
ATTEMPTS = "attempts.jsonl"
REVIEWS = "reviews.jsonl"
POOLED = "candidates.jsonl"

DECISIONS = ("accepted", "rejected", "skipped")
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
DEFAULT_OLLAMA = "http://127.0.0.1:11434"
DEFAULT_MODEL = "gemma4:e4b"
MAX_PAGE_CHARS = 12_000

TOKEN = re.compile(r"[a-z0-9]+")
PAGE_ID = re.compile(r"^(?P<document>.+)#p(?P<page>\d+)$")
CONTEXT_DEPENDENT = re.compile(
    r"\b(this|the|that) (document|passage|text|page|excerpt|section|chapter|paragraph|table|figure"
    r"|publication|manual|instruction)\b|\b(above|below|aforementioned)\b|\baccording to\b",
    re.IGNORECASE)
TOC_LINE = re.compile(r"(\.{3,}|\s{2,}|\t)\s*[A-Z]?-?\d{1,4}\s*$")
STOPWORDS = frozenset("""
a an and are as at be been but by can could did do does for from had has have how i if in into
is it its may must not of on or shall should so than that the their them then there these they
this those to under was were what when where which who whom whose why will with would you your
""".split())

# Each draft gets one style so the questions don't all start "What is".
QUESTION_STYLES = (
    "a 'what' question about a specific fact",
    "a 'how many', 'how long' or 'how often' question about a number or limit",
    "a 'who is responsible' or 'who approves' question",
    "a 'when' or 'under what conditions' question",
    "a 'how do I' question about a procedure or step",
    "a 'what is required' or 'is it allowed' question",
    "a question phrased as a short search query of 4 to 8 words, not a full sentence",
)
LLM_SCHEMA = {
    "type": "object",
    "properties": {
        "usable": {"type": "boolean"},
        "question": {"type": "string"},
        "answer": {"type": "string"},
        "evidence": {"type": "string"},
    },
    "required": ["usable", "question", "answer", "evidence"],
}
SYSTEM_PROMPT = """You write test questions for a search engine that indexes a library of \
documents. A user types a question; the engine must find the page that answers it. You are \
shown one page. Reply only with JSON."""
KIND_RULES = {
    "fact": "The answer must be one specific detail stated in the page's text.",
    "table": "The answer must be one specific value in a table on this page (a cell, or a row "
             "and column). The page text below shows tables as rows of text.",
}
USER_PROMPT = """Write {style} that this page answers.

Rules:
- {kind_rule}
- Ask as a knowledgeable user who has NOT seen this page would ask. The question must make sense \
on its own: never mention "this document", "this page", "the table", "the section", "above" or \
"according to".
- Use your own words. Do not copy more than three words in a row from the page, except names, \
acronyms, form numbers, numbers and technical terms a user would also know.
- Ask about something specific to this page, not general knowledge.
- "answer": the short answer, a few words or one sentence.
- "evidence": copy, exactly as written, the one sentence or table row from the page that holds \
the answer.
- Set "usable" to false, with empty strings, if the page is a table of contents, index, \
glossary list, distribution list, blank form, signature block, list of references, change log, \
or otherwise has nothing a user would search for.

PAGE TEXT:
<<<
{text}
>>>"""


# --- workspace -------------------------------------------------------------------------------


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n",
                         encoding="utf-8", newline="\n")
    temporary.replace(path)


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def append_jsonl(path: Path, record: dict) -> None:
    with path.open("a", encoding="utf-8", newline="\n") as output:
        output.write(json.dumps(record, ensure_ascii=False) + "\n")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def require_safe_location(path: Path) -> None:
    """Refuse a folder inside the repository unless Git ignores it, so derived text can't be committed."""
    resolved = path.resolve()
    if not resolved.is_relative_to(REPOSITORY_ROOT):
        return
    probe = resolved / "corpus.jsonl"
    ignored = subprocess.run(["git", "check-ignore", "-q", str(probe)], cwd=REPOSITORY_ROOT,
                             capture_output=True).returncode == 0
    if not ignored:
        raise SystemExit(f"{resolved} is inside the repository and not ignored by Git. Put the "
                         "workspace outside the repository (recommended) or in an ignored folder.")


@dataclass
class Workspace:
    root: Path
    documents: list[dict]
    pages: dict[str, list[str]]

    @classmethod
    def load(cls, root: Path) -> Workspace:
        root = root.expanduser().resolve()
        if not (root / WORKSPACE).is_file():
            raise SystemExit(f"{root} is not a workspace; run init first")
        return cls(root, read_json(root / WORKSPACE)["documents"], read_json(root / PAGES))

    @property
    def page_counts(self) -> dict[str, int]:
        return {document["id"]: document["pages"] for document in self.documents}

    def pdf_path(self, document: str) -> Path:
        for entry in self.documents:
            if entry["id"] == document:
                return Path(entry["file"])
        raise KeyError(document)

    def page_text(self, page: str) -> str:
        document, number = split_page_id(page)
        return self.pages[document][number - 1]

    def drafts(self) -> list[dict]:
        return read_jsonl(self.root / DRAFTS)


def split_page_id(page: str) -> tuple[str, int]:
    match = PAGE_ID.fullmatch(page)
    if not match:
        raise ValueError(f"Not a page ID: {page!r}")
    return match["document"], int(match["page"])


def init_workspace(pdfs: Path, root: Path) -> dict:
    pdfs, root = pdfs.expanduser().resolve(), root.expanduser().resolve()
    require_safe_location(root)
    files = sorted(path for path in pdfs.rglob("*") if path.suffix.lower() == ".pdf" and path.is_file())
    if not files:
        raise SystemExit(f"No PDFs under {pdfs}")
    if (root / WORKSPACE).exists():
        raise SystemExit(f"{root} already holds a workspace")
    identifiers: dict[str, Path] = {}
    for path in files:
        identifier = document_id(path.stem)
        if identifier in identifiers:
            raise SystemExit(f"{path} and {identifiers[identifier]} both become document ID "
                             f"{identifier!r}; rename one")
        identifiers[identifier] = path
    hashes = {identifier: sha256_file(path) for identifier, path in identifiers.items()}
    duplicates = [ids for ids in invert(hashes).values() if len(ids) > 1]
    if duplicates:
        raise SystemExit(f"Byte-identical PDFs (the app stores them as one): {duplicates}")

    print(f"Reading page text from {len(files)} PDFs with pdf-parse ...")
    texts = read_page_texts(list(identifiers.values()))
    pages = {identifier: texts[path] for identifier, path in identifiers.items()}
    documents = [{"id": identifier, "file": str(path), "pages": len(pages[identifier]),
                  "sha256": hashes[identifier]} for identifier, path in identifiers.items()]
    root.mkdir(parents=True, exist_ok=True)
    write_json(root / PAGES, pages)
    write_json(root / WORKSPACE, {"pdfs": str(pdfs), "createdAt": now(), "documents": documents})
    blank = {identifier: sum(not page.strip() for page in texts) for identifier, texts in pages.items()}
    return {"documents": len(documents), "pages": sum(len(texts) for texts in pages.values()),
            "pagesWithoutText": sum(blank.values()),
            "mostlyScanned": sorted(identifier for identifier, count in blank.items()
                                    if count > 0.5 * len(pages[identifier]))}


def invert(mapping: dict[str, str]) -> dict[str, list[str]]:
    inverted: dict[str, list[str]] = defaultdict(list)
    for key, value in mapping.items():
        inverted[value].append(key)
    return inverted


# --- text analysis ---------------------------------------------------------------------------


def normalize(text: str) -> str:
    return " ".join(TOKEN.findall(unicodedata.normalize("NFKC", text).lower()))


def tokens(text: str) -> list[str]:
    return normalize(text).split()


def content_tokens(text: str) -> list[str]:
    return [token for token in tokens(text) if token not in STOPWORDS and len(token) > 2]


def classify_page(text: str, min_words: int) -> str:
    """"blank", "short", "toc" (contents or index), "table" (likely tabular) or "prose"."""
    if not text.strip():
        return "blank"
    if len(tokens(text)) < min_words:
        return "short"
    lines = [line for line in text.splitlines() if line.strip()]
    if sum(bool(TOC_LINE.search(line)) for line in lines) >= 0.4 * len(lines):
        return "toc"
    tabular = sum("\t" in line or len(re.findall(r"\b\d[\d,.:/%-]*\b", line)) >= 2 for line in lines)
    return "table" if tabular >= 0.3 * len(lines) else "prose"


def longest_copied_run(question: str, page_tokens: str) -> int:
    """The longest run of consecutive question words that appears word-for-word in the page."""
    words = tokens(question)
    padded = f" {page_tokens} "
    longest = 0
    for start in range(len(words)):
        for end in range(start + longest + 1, len(words) + 1):
            if f" {' '.join(words[start:end])} " not in padded:
                break
            longest = end - start
    return longest


def evidence_found(evidence: str, page_text: str) -> bool:
    wanted = normalize(evidence)
    return bool(wanted) and (wanted in normalize(page_text) or evidence_on_page(evidence, page_text))


def jaccard(first: set[str], second: set[str]) -> float:
    return len(first & second) / len(first | second) if first | second else 0.0


class PageIndex:
    """BM25 over every page (k1=0.9, b=0.4, Anserini's defaults), used to pool candidate pages."""

    def __init__(self, pages: dict[str, list[str]], k1: float = 0.9, b: float = 0.4) -> None:
        self.ids: list[str] = []
        self.normalized: list[str] = []
        self.postings: dict[str, dict[int, int]] = defaultdict(dict)
        lengths = []
        for document, texts in pages.items():
            for number, text in enumerate(texts, start=1):
                index = len(self.ids)
                self.ids.append(page_id(document, number))
                words = tokens(text)
                self.normalized.append(" ".join(words))
                lengths.append(len(words))
                for term, count in Counter(words).items():
                    self.postings[term][index] = count
        self.lengths = lengths
        self.average = sum(lengths) / len(lengths) if lengths else 0.0
        self.k1, self.b = k1, b

    def search(self, query: str, limit: int) -> list[tuple[str, float]]:
        scores: dict[int, float] = defaultdict(float)
        total = len(self.ids)
        for term in set(content_tokens(query)):
            postings = self.postings.get(term, {})
            if not postings:
                continue
            idf = math.log(1 + (total - len(postings) + 0.5) / (len(postings) + 0.5))
            for index, count in postings.items():
                norm = self.k1 * (1 - self.b + self.b * self.lengths[index] / (self.average or 1))
                scores[index] += idf * count * (self.k1 + 1) / (count + norm)
        ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:limit]
        return [(self.ids[index], round(score, 3)) for index, score in ranked]

    def pages_containing(self, phrase: str) -> list[str]:
        wanted = f" {normalize(phrase)} "
        return [self.ids[index] for index, text in enumerate(self.normalized)
                if wanted in f" {text} "]


def distinctive_answer(answer: str) -> bool:
    """Worth a phrase search: a number with 2+ digits, or 2+ content words."""
    return bool(re.search(r"\d{2,}", answer)) or len(content_tokens(answer)) >= 2


def pool_candidates(index: PageIndex, question: str, answer: str, seeds: list[str],
                    depth: int, max_answer_hits: int) -> tuple[list[dict], int | None]:
    """Pages other than the seeds that may also answer the question, for the reviewer to judge."""
    candidates: dict[str, set[str]] = defaultdict(set)
    for page, _ in index.search(f"{question} {answer}", depth + len(seeds)):
        candidates[page].add("bm25")
    answer_hits = None
    if distinctive_answer(answer):
        hits = index.pages_containing(answer)
        answer_hits = len(hits)
        if len(hits) <= max_answer_hits:
            for page in hits:
                candidates[page].add("answer")
    return ([{"page": page, "sources": sorted(sources)} for page, sources in candidates.items()
             if page not in seeds], answer_hits)


def quality_flags(question: str, answer: str, evidence: str | None, seeds: list[str],
                  workspace: Workspace, earlier: list[dict], answer_hits: int | None) -> dict:
    seed_text = "\n".join(workspace.page_text(page) for page in seeds)
    page_tokens = normalize(seed_text)
    page_vocabulary = set(page_tokens.split())
    words = content_tokens(question)
    own = set(words)
    duplicate = next((draft["id"] for draft in earlier
                      if jaccard(own, set(content_tokens(draft["question"]))) >= 0.6), None)
    flags = {
        "overlap": round(sum(word in page_vocabulary for word in words) / len(words), 2) if words else 0.0,
        "copiedRun": longest_copied_run(question, page_tokens),
        "contextDependent": bool(CONTEXT_DEPENDENT.search(question)),
        "nearDuplicateOf": duplicate,
        "answerOnPages": answer_hits,
        "seedTextMissing": not seed_text.strip(),
    }
    if evidence is not None:
        flags["evidenceFound"] = evidence_found(evidence, seed_text)
    return flags


def warnings(flags: dict) -> list[str]:
    """Human-readable problems, shared by status and the review page."""
    found = []
    if flags.get("evidenceFound") is False:
        found.append("evidence not on page")
    if flags.get("contextDependent"):
        found.append("refers to its context")
    if flags.get("nearDuplicateOf"):
        found.append(f"near duplicate of {flags['nearDuplicateOf']}")
    if flags.get("copiedRun", 0) >= 6 or flags.get("overlap", 0) >= 0.85:
        found.append("copies page wording")
    if (flags.get("answerOnPages") or 0) > 10:
        found.append(f"answer text on {flags['answerOnPages']} pages")
    if flags.get("seedTextMissing"):
        found.append("page has no text layer")
    return found


# --- drafting with a local model -------------------------------------------------------------


def require_local_ollama(url: str, allow_remote: bool) -> str:
    host = urllib.parse.urlparse(url).hostname
    if host not in LOOPBACK_HOSTS and not allow_remote:
        raise SystemExit(f"Ollama at {url} is not on this machine; pass --allow-remote-ollama only "
                         "if that host is approved for this data")
    return url.rstrip("/")


def ollama_post(base: str, path: str, body: dict, timeout: float) -> dict:
    request = urllib.request.Request(f"{base}{path}", data=json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def check_model(base: str, model: str) -> list[str]:
    """Refuse cloud-hosted models, which forward prompts off the machine. Returns capabilities."""
    if re.search(r"[-:]cloud\b", model):
        raise SystemExit(f"{model} is an Ollama cloud model; use a local one")
    shown = ollama_post(base, "/api/show", {"model": model}, timeout=60)
    if any(key.startswith("remote") for key in shown):
        raise SystemExit(f"{model} is served remotely by Ollama; use a local model")
    return list(shown.get("capabilities", []))


def parse_draft(content: str) -> dict | None:
    """The model's JSON reply, or None when it judged the page unusable. Raises on malformed replies."""
    reply = json.loads(content)
    if not isinstance(reply, dict) or not isinstance(reply.get("usable"), bool):
        raise ValueError(f"Reply lacks a usable flag: {content[:200]}")
    if not reply["usable"]:
        return None
    fields = {key: reply.get(key) for key in ("question", "answer", "evidence")}
    if not all(isinstance(value, str) and value.strip() for value in fields.values()):
        raise ValueError(f"Reply lacks question, answer or evidence: {content[:200]}")
    return {key: " ".join(value.split()) for key, value in fields.items()}


def ask_model(base: str, model: str, thinking: bool, text: str, kind: str, style: str,
              seed: int, timeout: float) -> dict | None:
    body: dict[str, Any] = {
        "model": model,
        "stream": False,
        "format": LLM_SCHEMA,
        "options": {"temperature": 0.4, "num_ctx": 8192, "seed": seed},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": USER_PROMPT.format(
                style=style, kind_rule=KIND_RULES[kind], text=text[:MAX_PAGE_CHARS])},
        ],
    }
    if thinking:
        body["think"] = False
    return parse_draft(ollama_post(base, "/api/chat", body, timeout)["message"]["content"])


def allocate(eligible: dict[str, int], total: int) -> dict[str, int]:
    """Spread drafts over documents by the square root of their eligible pages (largest remainder),
    so a long manual can't supply most of the questions."""
    weights = {document: math.sqrt(count) for document, count in eligible.items() if count}
    if not weights or total <= 0:
        return {}
    scale = total / sum(weights.values())
    shares = {document: min(eligible[document], weight * scale) for document, weight in weights.items()}
    counts = {document: int(share) for document, share in shares.items()}
    by_remainder = sorted(shares, key=lambda document: (counts[document] - shares[document], document))
    for document in by_remainder:
        if sum(counts.values()) >= total:
            break
        if counts[document] < eligible[document]:
            counts[document] += 1
    return {document: count for document, count in counts.items() if count}


def choose_pages(workspace: Workspace, attempted: set[str], total: int, table_share: float,
                 min_words: int, rng: random.Random) -> list[tuple[str, str]]:
    """(page ID, kind) for the next drafts, skipping pages already tried."""
    classes: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for document, texts in workspace.pages.items():
        for number, text in enumerate(texts, start=1):
            page = page_id(document, number)
            if page not in attempted:
                classes[document][classify_page(text, min_words)].append(page)
    eligible = {document: len(kinds["prose"]) + len(kinds["table"]) for document, kinds in classes.items()}
    chosen = []
    for document, count in allocate(eligible, total).items():
        prose, tables = classes[document]["prose"], classes[document]["table"]
        table_count = min(len(tables), round(count * table_share), count)
        prose_count = min(len(prose), count - table_count)
        table_count = min(len(tables), count - prose_count)
        chosen += [(page, "table") for page in rng.sample(tables, table_count)]
        chosen += [(page, "fact") for page in rng.sample(prose, prose_count)]
    rng.shuffle(chosen)
    return chosen


def next_id(drafts: list[dict], prefix: str) -> str:
    numbers = [int(draft["id"][len(prefix):]) for draft in drafts
               if draft["id"].startswith(prefix) and draft["id"][len(prefix):].isdigit()]
    return f"{prefix}{max(numbers, default=0) + 1:04d}"


def draft_questions(workspace: Workspace, arguments: argparse.Namespace) -> None:
    base = require_local_ollama(arguments.ollama, arguments.allow_remote_ollama)
    capabilities = check_model(base, arguments.model)
    drafts = workspace.drafts()
    attempted = {record["page"] for record in read_jsonl(workspace.root / ATTEMPTS)}
    wanted = math.ceil(arguments.target * arguments.oversample)
    existing = sum(draft["origin"] == "llm" for draft in drafts)
    remaining = wanted - existing
    if remaining <= 0:
        print(f"Already {existing} model drafts for a target of {arguments.target}; raise --target for more")
        return
    rng = random.Random(f"{arguments.seed}:{len(attempted)}")
    plan = choose_pages(workspace, attempted, remaining, arguments.table_share, arguments.min_words, rng)
    print(f"Drafting from {len(plan)} pages with {arguments.model} (local). Ctrl+C stops safely; "
          "running draft again resumes.")
    index = PageIndex(workspace.pages)
    started = time.monotonic()
    made = unusable = failed = consecutive_failures = 0
    for position, (page, kind) in enumerate(plan, start=1):
        style = QUESTION_STYLES[rng.randrange(len(QUESTION_STYLES))]
        try:
            draft = ask_model(base, arguments.model, "thinking" in capabilities,
                              workspace.page_text(page), kind, style, arguments.seed + position,
                              arguments.timeout)
        except (ValueError, KeyError, OSError) as error:
            failed += 1
            consecutive_failures += 1
            print(f"  {page}: model reply failed ({error}); it will be retried next run")
            if consecutive_failures >= 5:
                raise SystemExit("Five replies in a row failed; check that Ollama is running") from error
            continue
        consecutive_failures = 0
        outcome = "drafted" if draft is not None else "unusable"
        if draft is None:
            unusable += 1
        else:
            record = make_draft(workspace, index, drafts, next_id(drafts, "q"), "llm", kind,
                                draft["question"], draft["answer"], draft["evidence"], [page],
                                arguments.depth, {"model": arguments.model, "style": style})
            append_jsonl(workspace.root / DRAFTS, record)
            drafts.append(record)
            made += 1
        append_jsonl(workspace.root / ATTEMPTS, {"page": page, "kind": kind, "outcome": outcome, "at": now()})
        elapsed = time.monotonic() - started
        print(f"[{position}/{len(plan)}] {page} {outcome}; "
              f"~{elapsed / position * (len(plan) - position) / 60:.0f} min left")
    print(f"Done: {made} drafted, {unusable} pages judged unusable, {failed} failed replies.")


def make_draft(workspace: Workspace, index: PageIndex, earlier: list[dict], identifier: str,
               origin: str, kind: str, question: str, answer: str, evidence: str | None,
               seeds: list[str], depth: int, extra: dict) -> dict:
    candidates, answer_hits = pool_candidates(index, question, answer, seeds, depth, max_answer_hits=10)
    return {
        "id": identifier, "origin": origin, "kind": kind,
        "question": question, "answer": answer, "evidence": evidence,
        "seedPages": seeds, "candidates": candidates,
        "flags": quality_flags(question, answer, evidence, seeds, workspace, earlier, answer_hits),
        "createdAt": now(), **extra,
    }


def import_questions(workspace: Workspace, csv_path: Path, depth: int) -> int:
    """Questions people wrote, in a CSV with question, document, first, last (and optional id,
    answer, kind). They get the same checks and candidate pooling as model drafts."""
    drafts = workspace.drafts()
    known = {draft["id"] for draft in drafts}
    counts = workspace.page_counts
    index = PageIndex(workspace.pages)
    with csv_path.open(encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))
    missing = {"question", "document", "first", "last"} - set(rows[0] if rows else {})
    if missing:
        raise SystemExit(f"{csv_path} lacks columns: {', '.join(sorted(missing))}")
    added = 0
    for line, row in enumerate(rows, start=2):
        document = row["document"].strip()
        if document not in counts:
            raise SystemExit(f"Line {line}: unknown document {document!r}; IDs are listed by status")
        first, last = int(row["first"]), int(row["last"])
        if not 1 <= first <= last <= counts[document]:
            raise SystemExit(f"Line {line}: pages {first}-{last} are outside {document} "
                             f"(1-{counts[document]})")
        identifier = (row.get("id") or "").strip() or next_id(drafts, "m")
        if identifier in known:
            raise SystemExit(f"Line {line}: question ID {identifier} already exists")
        record = make_draft(workspace, index, drafts, identifier, "manual",
                            (row.get("kind") or "").strip() or "fact", row["question"].strip(),
                            (row.get("answer") or "").strip(), None,
                            [page_id(document, page) for page in range(first, last + 1)], depth, {})
        append_jsonl(workspace.root / DRAFTS, record)
        drafts.append(record)
        known.add(identifier)
        added += 1
    return added


# --- review state ----------------------------------------------------------------------------


def latest_reviews(root: Path) -> dict[str, dict]:
    latest: dict[str, dict] = {}
    for event in read_jsonl(root / REVIEWS):
        latest[event["id"]] = event
    return latest


def pooled_candidates(root: Path) -> dict[str, list[dict]]:
    pooled: dict[str, list[dict]] = defaultdict(list)
    for record in read_jsonl(root / POOLED):
        pooled[record["id"]].append(record)
    return pooled


def item_state(draft: dict, review: dict | None, pooled: list[dict]) -> dict:
    """A draft with its latest review applied and every candidate page it still needs judged."""
    sources: dict[str, list[str]] = {}
    for candidate in draft["candidates"]:
        sources[candidate["page"]] = list(candidate["sources"])
    for record in pooled:
        for page in record["pages"]:
            sources.setdefault(page, []).append(record["source"])
    relevant = list(review["relevant"]) if review else list(draft["seedPages"])
    not_relevant = list(review["notRelevant"]) if review else []
    judged = set(relevant) | set(not_relevant)
    candidates = [{"page": page, "sources": page_sources} for page, page_sources in sources.items()
                  if page not in draft["seedPages"]]
    pending = [candidate["page"] for candidate in candidates if candidate["page"] not in judged]
    decision = review["decision"] if review else "new"
    status = "needs-judging" if decision == "accepted" and pending else decision
    return {
        **draft,
        "question": review["question"] if review else draft["question"],
        "answer": review["answer"] if review else draft["answer"],
        "table": review.get("table") if review else draft["kind"] == "table",
        "note": review.get("note", "") if review else "",
        "relevant": relevant, "notRelevant": not_relevant,
        "candidates": candidates, "pending": pending,
        "decision": decision, "status": status, "warnings": warnings(draft["flags"]),
    }


def review_items(workspace: Workspace) -> list[dict]:
    reviews = latest_reviews(workspace.root)
    pooled = pooled_candidates(workspace.root)
    return [item_state(draft, reviews.get(draft["id"]), pooled.get(draft["id"], []))
            for draft in workspace.drafts()]


def validate_review(event: dict, workspace: Workspace, draft_ids: set[str]) -> dict:
    """A review event from the review page, checked before it is stored."""
    if event.get("id") not in draft_ids:
        raise ValueError(f"Unknown question {event.get('id')!r}")
    if event.get("decision") not in DECISIONS:
        raise ValueError(f"decision must be one of {', '.join(DECISIONS)}")
    for key in ("question", "answer", "note"):
        if not isinstance(event.get(key, ""), str):
            raise ValueError(f"{key} must be text")
    if not isinstance(event.get("table"), bool):
        raise ValueError("table must be true or false")
    counts = workspace.page_counts
    for key in ("relevant", "notRelevant"):
        pages = event.get(key)
        if not isinstance(pages, list):
            raise ValueError(f"{key} must be a list of page IDs")
        for page in pages:
            document, number = split_page_id(page)
            if not 1 <= number <= counts.get(document, 0):
                raise ValueError(f"{page} is not a page of the corpus")
    if set(event["relevant"]) & set(event["notRelevant"]):
        raise ValueError("A page cannot be both relevant and not relevant")
    if event["decision"] == "accepted":
        if not event.get("question", "").strip():
            raise ValueError("An accepted question needs text")
        if not event["relevant"]:
            raise ValueError("An accepted question needs at least one relevant page")
    return {
        "id": event["id"], "decision": event["decision"],
        "question": " ".join(event.get("question", "").split()), "answer": event.get("answer", "").strip(),
        "relevant": sorted(set(event["relevant"]), key=page_sort_key),
        "notRelevant": sorted(set(event["notRelevant"]), key=page_sort_key),
        "table": event["table"], "note": event.get("note", "").strip(),
        "reviewer": str(event.get("reviewer", "")), "at": now(),
    }


def page_sort_key(page: str) -> tuple[str, int]:
    return split_page_id(page)


def status_report(workspace: Workspace) -> dict:
    items = review_items(workspace)
    statuses = Counter(item["status"] for item in items)
    by_warning: dict[str, Counter] = defaultdict(Counter)
    for item in items:
        if item["decision"] in ("accepted", "rejected"):
            for warning in item["warnings"] or ["no warning"]:
                by_warning[re.sub(r"\d+", "N", warning)][item["decision"]] += 1
    accepted = [item for item in items if item["status"] == "accepted"]
    per_document = Counter(split_page_id(item["relevant"][0])[0] for item in accepted)
    return {
        "documents": len(workspace.documents),
        "pages": sum(workspace.page_counts.values()),
        "questions": dict(statuses),
        "acceptedByKind": dict(Counter(item["kind"] for item in accepted)),
        "acceptedPerDocument": {document["id"]: per_document.get(document["id"], 0)
                                for document in workspace.documents},
        "multiPageAnswers": sum(len(item["relevant"]) > 1 for item in accepted),
        "decisionsByWarning": {warning: dict(counts) for warning, counts in by_warning.items()},
    }


# --- pooling from a harness run --------------------------------------------------------------


def pool_from_run(workspace: Workspace, run_directory: Path, depth: int) -> dict:
    """Add the top unjudged pages each method ranked to the questions' candidates (TREC pooling)."""
    config = read_json(run_directory / "run-config.json")
    rankings = read_json(run_directory / "document-rankings.json")
    items = {item["id"]: item for item in review_items(workspace)}
    source = f"run:{run_directory.name}"
    added = Counter()
    for method, by_query in rankings.items():
        if not isinstance(by_query, dict):
            raise ValueError(f"Unexpected document-rankings.json shape under {method!r}")
        for query, scores in by_query.items():
            item = items.get(query)
            if item is None or item["decision"] != "accepted":
                continue
            known = set(item["relevant"]) | set(item["notRelevant"]) | set(item["pending"])
            ranked = sorted(scores.items(), key=lambda entry: -entry[1])
            pages = [page for page, _ in ranked if PAGE_ID.fullmatch(page)][:depth]
            new = [page for page in pages if page not in known]
            if new:
                append_jsonl(workspace.root / POOLED, {"id": query, "pages": new, "source": f"{source}:{method}",
                                                       "at": now()})
                item["pending"] = item["pending"] + new
                added[method] += len(new)
    return {"dataset": config.get("dataset"), "split": config.get("split"), "added": dict(added)}


# --- build -----------------------------------------------------------------------------------


def assign_dev(items: list[dict], share: float, rng: random.Random) -> set[str]:
    """Question IDs for the dev split, drawn per document. Questions sharing a first relevant page
    stay together so dev and test never judge the same page for near-identical questions."""
    if share <= 0:
        return set()
    groups: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for item in items:
        first = item["relevant"][0]
        groups[split_page_id(first)[0]][first].append(item["id"])
    dev: set[str] = set()
    for document in sorted(groups):
        pages = sorted(groups[document])
        rng.shuffle(pages)
        for page in pages[:round(len(pages) * share)]:
            dev.update(groups[document][page])
    return dev


def check_unchanged(workspace: Workspace) -> None:
    for document in workspace.documents:
        path = Path(document["file"])
        if not path.is_file() or sha256_file(path) != document["sha256"]:
            raise SystemExit(f"{path} is missing or changed since init; its page judgments may be wrong")


def write_lines(path: Path, lines: list[str]) -> None:
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def qrel_lines(items: list[dict], unit: str) -> list[str]:
    rows = ["query-id\tcorpus-id\tscore"]
    for item in items:
        targets = item["relevant"] if unit == "page" else sorted({split_page_id(page)[0] for page in item["relevant"]})
        rows += [f"{item['id']}\t{target}\t1" for target in targets]
    return rows


def build_dataset(workspace: Workspace, arguments: argparse.Namespace) -> dict:
    name = validate_dataset_name(arguments.name)
    if not name.startswith(PRIVATE_DATASET_PREFIX):
        raise SystemExit(f"Name it {PRIVATE_DATASET_PREFIX}<something>: Git ignores those folders")
    check_unchanged(workspace)
    items = [item for item in review_items(workspace) if item["decision"] == "accepted"]
    unjudged = [item["id"] for item in items if item["pending"]]
    if unjudged and not arguments.allow_unjudged:
        raise SystemExit(f"{len(unjudged)} accepted questions still have unjudged candidate pages "
                         f"(e.g. {', '.join(unjudged[:5])}); finish them or pass --allow-unjudged")
    if arguments.format == "text":
        items = drop_blank_evidence(workspace, items)
    if not items:
        raise SystemExit("No accepted questions to build from")
    dev = assign_dev(items, arguments.dev_share, random.Random(arguments.seed))
    test_items = [item for item in items if item["id"] not in dev]
    dev_items = [item for item in items if item["id"] in dev]

    output = DATASETS_ROOT / name
    require_safe_location(output)
    prepare_output(output, arguments.replace)
    if arguments.format == "pdf":
        write_pdf_corpus(workspace, items, output)
        write_lines(output / "qrels" / "doc.tsv", qrel_lines(test_items, "document"))
    else:
        write_text_corpus(workspace, items, output)
    write_lines(output / "qrels" / "test.tsv", qrel_lines(test_items, "page"))
    splits = ["test"] + (["doc"] if arguments.format == "pdf" else [])
    if dev_items:
        write_lines(output / "qrels" / "dev.tsv", qrel_lines(dev_items, "page"))
        splits.append("dev")
        if arguments.format == "pdf":
            manifest = read_json(output / "pdf-manifest.json")
            manifest["splitUnits"]["dev"] = "page"
            write_json(output / "pdf-manifest.json", manifest)
    pages = sum(workspace.page_counts.values())
    corpus_size = (f"{len(workspace.documents)} PDFs, {pages:,} pages" if arguments.format == "pdf"
                   else f"{sum(bool(text.strip()) for texts in workspace.pages.values() for text in texts):,} pages")
    info = {
        "description": arguments.description, "format": arguments.format, "splits": splits,
        "corpusSize": corpus_size, "testQueries": len(test_items), "devQueries": len(dev_items),
        "builtAt": now(), "seed": arguments.seed, "unjudgedCandidatesTreatedAsIrrelevant": len(unjudged),
        "models": sorted({item.get("model", "") for item in items if item["origin"] == "llm"}),
        "origins": dict(Counter(item["origin"] for item in items)),
        "kinds": dict(Counter(item["kind"] for item in items)),
        "multiPageAnswers": sum(len(item["relevant"]) > 1 for item in items),
        "marking": arguments.marking,
    }
    write_json(output / PRIVATE_CORPUS_INFO, info)
    if arguments.marking:
        write_lines(output / "MARKING.txt", [arguments.marking])
    return {"output": str(output), **{key: info[key] for key in ("splits", "corpusSize", "testQueries", "devQueries")}}


def drop_blank_evidence(workspace: Workspace, items: list[dict]) -> list[dict]:
    """A text corpus has no page without text, so evidence pages without text are dropped."""
    kept = []
    for item in items:
        relevant = [page for page in item["relevant"] if workspace.page_text(page).strip()]
        if relevant:
            kept.append({**item, "relevant": relevant})
        else:
            print(f"Leaving out {item['id']}: its evidence pages have no text layer")
    return kept


def write_pdf_corpus(workspace: Workspace, items: list[dict], output: Path) -> None:
    documents = [PdfDocument(entry["id"], Path(entry["file"]), entry["pages"]) for entry in workspace.documents]
    questions = [PdfQuestion(
        id=item["id"], text=item["question"],
        evidence=tuple(split_page_id(page) for page in item["relevant"]),
        source=item["origin"], type=item["kind"],
        text_layer=text_layer(tuple(split_page_id(page) for page in item["relevant"]), workspace.pages),
        table=item["table"], answer={"answer": item["answer"], "evidence": item.get("evidence")},
    ) for item in items]
    write_pdf_dataset(output, documents, questions, {"source": "private_corpus.py"})


def write_text_corpus(workspace: Workspace, items: list[dict], output: Path) -> None:
    (output / "qrels").mkdir(parents=True)
    corpus = [{"_id": page_id(document, number), "title": "", "text": text}
              for document, texts in workspace.pages.items()
              for number, text in enumerate(texts, start=1) if text.strip()]
    write_lines(output / "corpus.jsonl", [json.dumps(record, ensure_ascii=False) for record in corpus])
    write_lines(output / "queries.jsonl", [json.dumps({"_id": item["id"], "text": item["question"]},
                                                      ensure_ascii=False) for item in items])
    write_json(output / "query-groups.json", {item["id"]: {
        "source": item["origin"], "type": item["kind"], "table": "yes" if item["table"] else "no",
    } for item in items})
    write_json(output / "answers.json", {item["id"]: {"answer": item["answer"], "evidence": item.get("evidence")}
                                         for item in items})


# --- command line ----------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    init = commands.add_parser("init", help="Read the PDFs' page text into a new workspace.")
    init.add_argument("--pdfs", type=Path, required=True, help="Folder of PDFs (searched recursively).")
    init.add_argument("--work", type=Path, required=True, help="New workspace folder, outside the repository.")

    draft = commands.add_parser("draft", help="Draft questions from sampled pages with a local Ollama model.")
    draft.add_argument("--work", type=Path, required=True)
    draft.add_argument("--target", type=int, required=True, help="Questions you want to end up accepting.")
    draft.add_argument("--oversample", type=float, default=1.6,
                       help="Drafts per wanted question, since reviewers reject some (default 1.6).")
    draft.add_argument("--table-share", type=float, default=0.25,
                       help="Share of drafts taken from table-like pages, where there are any (default 0.25).")
    draft.add_argument("--model", default=DEFAULT_MODEL)
    draft.add_argument("--ollama", default=DEFAULT_OLLAMA)
    draft.add_argument("--allow-remote-ollama", action="store_true")
    draft.add_argument("--min-words", type=int, default=60, help="Skip pages with fewer words (default 60).")
    draft.add_argument("--depth", type=int, default=5, help="BM25 candidate pages per question (default 5).")
    draft.add_argument("--seed", type=int, default=42)
    draft.add_argument("--timeout", type=float, default=600, help="Seconds to wait per page (default 600).")

    importer = commands.add_parser("import", help="Add questions people wrote, from a CSV.")
    importer.add_argument("--work", type=Path, required=True)
    importer.add_argument("csv", type=Path, help="Columns: question, document, first, last [, id, answer, kind].")
    importer.add_argument("--depth", type=int, default=5)

    status = commands.add_parser("status", help="Show review progress.")
    status.add_argument("--work", type=Path, required=True)

    build = commands.add_parser("build", help="Write the BEIR dataset from accepted questions.")
    build.add_argument("--work", type=Path, required=True)
    build.add_argument("--name", required=True, help=f"Dataset name; must start with {PRIVATE_DATASET_PREFIX}.")
    build.add_argument("--format", choices=("pdf", "text"), default="pdf",
                       help="pdf: the app ingests the PDFs (default). text: page text in corpus.jsonl.")
    build.add_argument("--description", default="Private PDF corpus, scored by page",
                       help="Shown in the bench GUI. Keep it generic.")
    build.add_argument("--dev-share", type=float, default=0.0,
                       help="Share of questions held out as a dev split for tuning (e.g. 0.3).")
    build.add_argument("--seed", type=int, default=42)
    build.add_argument("--marking", default=None, help="Handling marking written to MARKING.txt.")
    build.add_argument("--allow-unjudged", action="store_true",
                       help="Treat candidate pages nobody judged as not relevant.")
    build.add_argument("--replace", action="store_true")

    pool = commands.add_parser("pool", help="Add pages a harness run ranked highly as new candidates.")
    pool.add_argument("--work", type=Path, required=True)
    pool.add_argument("run", type=Path, help="A run folder under benchmarks/beir/runs/.")
    pool.add_argument("--depth", type=int, default=10, help="Top pages per method to add (default 10).")

    arguments = parser.parse_args()
    if arguments.command == "init":
        print(json.dumps(init_workspace(arguments.pdfs, arguments.work), indent=2))
        return
    workspace = Workspace.load(arguments.work)
    if arguments.command == "draft":
        draft_questions(workspace, arguments)
    elif arguments.command == "import":
        print(f"Imported {import_questions(workspace, arguments.csv, arguments.depth)} questions")
    elif arguments.command == "status":
        print(json.dumps(status_report(workspace), indent=2))
    elif arguments.command == "build":
        print(json.dumps(build_dataset(workspace, arguments), indent=2))
    elif arguments.command == "pool":
        print(json.dumps(pool_from_run(workspace, arguments.run.resolve(), arguments.depth), indent=2))


if __name__ == "__main__":
    main()
