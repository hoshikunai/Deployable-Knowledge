from __future__ import annotations

import argparse
import json
import random
import re
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

import private_corpus as pc
from dataset_catalog import discover_private_datasets
from private_corpus_review import serve

FILLER = ("Supervisors keep the training records current and forward them to the unit "
          "training manager each quarter for review and filing in the official system. ")
PAGES = {
    "manual-a": [
        "Chapter 1 Overview .......... 1\nChapter 2 Training .......... 4\nChapter 3 Records .......... 9",
        FILLER + "A waiver request must reach the wing commander at least 30 days before the event.",
        FILLER + "Hearing protection is required whenever noise exceeds 85 decibels on the flight line.",
        "",
    ],
    "manual-b": [
        FILLER + "Fuel samples are drawn from each sump before the first flight of the day.",
        "Item\tLimit\tUnit\nTire pressure\t210\tpsi\nOil quantity\t12\tquarts\nBrake wear\t3\tmm",
    ],
}


def make_workspace(root: Path, pages: dict[str, list[str]] = PAGES) -> pc.Workspace:
    root.mkdir(parents=True, exist_ok=True)
    documents = []
    for document, texts in pages.items():
        pdf = root / f"{document}.pdf"
        pdf.write_bytes(f"%PDF-1.4 fake {document}".encode())
        documents.append({"id": document, "file": str(pdf), "pages": len(texts),
                          "sha256": pc.sha256_file(pdf)})
    pc.write_json(root / pc.WORKSPACE, {"pdfs": str(root), "createdAt": pc.now(), "documents": documents})
    pc.write_json(root / pc.PAGES, pages)
    return pc.Workspace.load(root)


def add_draft(workspace: pc.Workspace, identifier: str, question: str, answer: str, seeds: list[str],
              kind: str = "fact", origin: str = "llm") -> dict:
    record = pc.make_draft(workspace, pc.PageIndex(workspace.pages), workspace.drafts(), identifier,
                           origin, kind, question, answer, None, seeds, 5, {"model": "test-model"})
    pc.append_jsonl(workspace.root / pc.DRAFTS, record)
    return record


def review(workspace: pc.Workspace, identifier: str, decision: str = "accepted", **overrides) -> dict:
    item = next(item for item in pc.review_items(workspace) if item["id"] == identifier)
    event = {"id": identifier, "decision": decision, "question": item["question"], "answer": item["answer"],
             "relevant": item["relevant"], "notRelevant": item["pending"], "table": False, "note": "",
             **overrides}
    record = pc.validate_review(event, workspace, {draft["id"] for draft in workspace.drafts()})
    pc.append_jsonl(workspace.root / pc.REVIEWS, record)
    return record


def build_arguments(**overrides) -> argparse.Namespace:
    values = {"name": "private-test", "format": "text", "description": "Test corpus", "dev_share": 0.0,
              "seed": 42, "marking": None, "allow_unjudged": False, "replace": False}
    return argparse.Namespace(**(values | overrides))


class TempWorkspaceTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.workspace = make_workspace(self.root / "work")
        patcher = mock.patch.object(pc, "DATASETS_ROOT", self.root / "datasets")
        patcher.start()
        self.addCleanup(patcher.stop)

    def tearDown(self) -> None:
        self.temporary.cleanup()


class PageAnalysisTests(unittest.TestCase):
    def test_page_classes(self) -> None:
        classes = [pc.classify_page(text, 10) for text in PAGES["manual-a"]]
        self.assertEqual(classes, ["toc", "prose", "prose", "blank"])
        self.assertEqual(pc.classify_page(PAGES["manual-b"][1], 10), "table")
        self.assertEqual(pc.classify_page("Too few words here", 10), "short")

    def test_allocation_favours_no_single_document(self) -> None:
        counts = pc.allocate({"long": 400, "short": 25, "empty": 0}, 30)
        self.assertEqual(sum(counts.values()), 30)
        self.assertNotIn("empty", counts)
        self.assertLess(counts["long"], 30 * 400 / 425)

    def test_allocation_never_exceeds_eligible_pages(self) -> None:
        self.assertEqual(pc.allocate({"a": 2, "b": 1}, 10), {"a": 2, "b": 1})

    def test_copied_run_counts_consecutive_page_words(self) -> None:
        page = pc.normalize("the wing commander approves every waiver request in writing")
        self.assertEqual(pc.longest_copied_run("Does the wing commander approve waivers?", page), 3)

    def test_context_dependent_questions_are_flagged(self) -> None:
        self.assertTrue(pc.CONTEXT_DEPENDENT.search("What does the table list?"))
        self.assertTrue(pc.CONTEXT_DEPENDENT.search("According to the manual, who signs?"))
        self.assertFalse(pc.CONTEXT_DEPENDENT.search("Who signs a waiver request?"))

    def test_evidence_found_handles_short_quotes(self) -> None:
        self.assertTrue(pc.evidence_found("85 decibels", PAGES["manual-a"][2]))
        self.assertFalse(pc.evidence_found("120 decibels", PAGES["manual-a"][2]))


class PoolingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.index = pc.PageIndex(PAGES)

    def test_bm25_ranks_the_matching_page_first(self) -> None:
        self.assertEqual(self.index.search("noise decibels hearing protection", 3)[0][0], "manual-a#p3")

    def test_phrase_search_finds_every_page(self) -> None:
        self.assertEqual(self.index.pages_containing("training manager"),
                         ["manual-a#p2", "manual-a#p3", "manual-b#p1"])

    def test_candidates_exclude_seeds_and_mark_answer_hits(self) -> None:
        candidates, hits = pc.pool_candidates(self.index, "Who gets training records?", "unit training manager",
                                              ["manual-a#p2"], depth=5, max_answer_hits=10)
        pages = {candidate["page"]: candidate["sources"] for candidate in candidates}
        self.assertEqual(hits, 3)
        self.assertNotIn("manual-a#p2", pages)
        self.assertIn("answer", pages["manual-b#p1"])

    def test_common_answers_are_not_phrase_searched(self) -> None:
        self.assertFalse(pc.distinctive_answer("yes"))
        self.assertTrue(pc.distinctive_answer("30 days"))


class ReviewStateTests(TempWorkspaceTest):
    def test_new_item_needs_its_candidates_judged(self) -> None:
        add_draft(self.workspace, "q0001", "Who reviews training records each quarter?", "unit training manager",
                  ["manual-a#p2"])
        item = pc.review_items(self.workspace)[0]
        self.assertEqual(item["status"], "new")
        self.assertEqual(item["relevant"], ["manual-a#p2"])
        self.assertTrue(item["pending"])

    def test_pooled_pages_reopen_an_accepted_item(self) -> None:
        add_draft(self.workspace, "q0001", "When must a waiver request reach the commander?", "30 days",
                  ["manual-a#p2"])
        review(self.workspace, "q0001")
        self.assertEqual(pc.review_items(self.workspace)[0]["status"], "accepted")
        pc.append_jsonl(self.workspace.root / pc.POOLED,
                        {"id": "q0001", "pages": ["manual-b#p2"], "source": "run:x:bm25"})
        item = pc.review_items(self.workspace)[0]
        self.assertEqual(item["status"], "needs-judging")
        self.assertEqual(item["pending"], ["manual-b#p2"])

    def test_invalid_reviews_are_refused(self) -> None:
        add_draft(self.workspace, "q0001", "Question?", "answer words", ["manual-a#p2"])
        ids = {"q0001"}
        base = {"id": "q0001", "decision": "accepted", "question": "Q?", "answer": "", "table": False,
                "relevant": ["manual-a#p2"], "notRelevant": []}
        for change, message in (({"relevant": []}, "at least one"),
                                ({"notRelevant": ["manual-a#p2"]}, "both"),
                                ({"relevant": ["manual-a#p9"]}, "not a page"),
                                ({"decision": "maybe"}, "decision"),
                                ({"id": "q9999"}, "Unknown")):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, message):
                pc.validate_review(base | change, self.workspace, ids)

    def test_status_counts_decisions(self) -> None:
        add_draft(self.workspace, "q0001", "When must a waiver request arrive?", "30 days", ["manual-a#p2"])
        add_draft(self.workspace, "q0002", "What does the table list?", "limits", ["manual-b#p2"])
        review(self.workspace, "q0001")
        review(self.workspace, "q0002", "rejected")
        report = pc.status_report(self.workspace)
        self.assertEqual(report["questions"], {"accepted": 1, "rejected": 1})
        self.assertEqual(report["decisionsByWarning"]["refers to its context"], {"rejected": 1})


class SafetyTests(unittest.TestCase):
    def test_remote_ollama_needs_explicit_permission(self) -> None:
        with self.assertRaises(SystemExit):
            pc.require_local_ollama("http://10.0.0.5:11434", allow_remote=False)
        self.assertEqual(pc.require_local_ollama("http://10.0.0.5:11434/", allow_remote=True),
                         "http://10.0.0.5:11434")
        self.assertEqual(pc.require_local_ollama("http://localhost:11434", False), "http://localhost:11434")

    def test_cloud_models_are_refused_by_name(self) -> None:
        for model in ("gpt-oss:120b-cloud", "qwen3:cloud"):
            with self.subTest(model=model), self.assertRaises(SystemExit):
                pc.check_model("http://127.0.0.1:1", model)

    def test_workspace_inside_the_repository_is_refused(self) -> None:
        with self.assertRaises(SystemExit):
            pc.require_safe_location(pc.HARNESS_ROOT / "not-ignored-workspace")
        pc.require_safe_location(pc.DATASETS_ROOT / "private-anything")


class ModelReplyTests(unittest.TestCase):
    def test_unusable_page_gives_no_draft(self) -> None:
        self.assertIsNone(pc.parse_draft('{"usable": false, "question": "", "answer": "", "evidence": ""}'))

    def test_usable_reply_is_normalised(self) -> None:
        draft = pc.parse_draft('{"usable": true, "question": " Who  signs? ", "answer": "CC", "evidence": "CC signs"}')
        self.assertEqual(draft, {"question": "Who signs?", "answer": "CC", "evidence": "CC signs"})

    def test_malformed_replies_raise(self) -> None:
        for content in ('{"question": "x"}', '{"usable": true, "question": "x"}', "not json"):
            with self.subTest(content=content), self.assertRaises(ValueError):
                pc.parse_draft(content)


class FakeOllama(BaseHTTPRequestHandler):
    requests: list[dict] = []

    def log_message(self, format: str, *args: object) -> None:
        return

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeOllama.requests.append(body)
        if self.path == "/api/show":
            reply = {"capabilities": ["completion", "thinking"]}
        else:
            page = re.search(r"<<<\n(.*)\n>>>", body["messages"][1]["content"], re.DOTALL)[1]
            sentence = page.split(". ")[-1]
            reply = {"message": {"content": json.dumps({
                "usable": True, "question": f"Question about {sentence[:30]}?", "answer": sentence[:20],
                "evidence": sentence})}}
        data = json.dumps(reply).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class DraftTests(TempWorkspaceTest):
    def test_drafts_resume_and_skip_unusable_pages(self) -> None:
        server = ThreadingHTTPServer(("127.0.0.1", 0), FakeOllama)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        FakeOllama.requests = []
        arguments = argparse.Namespace(
            ollama=f"http://127.0.0.1:{server.server_address[1]}", allow_remote_ollama=False,
            model="local-model", target=2, oversample=1.5, table_share=0.5, min_words=10, depth=3,
            seed=1, timeout=30)
        with mock.patch("builtins.print"):
            pc.draft_questions(self.workspace, arguments)
            pc.draft_questions(self.workspace, arguments)
        drafts = self.workspace.drafts()
        self.assertEqual(len(drafts), 3)
        self.assertNotIn("manual-a#p1", [draft["seedPages"][0] for draft in drafts])
        self.assertTrue(all(draft["flags"]["evidenceFound"] for draft in drafts))
        chats = [request for request in FakeOllama.requests if "messages" in request]
        self.assertEqual(len(chats), 3)
        self.assertTrue(all(request["think"] is False for request in chats))
        self.assertEqual(len(pc.read_jsonl(self.workspace.root / pc.ATTEMPTS)), 3)


class ImportTests(TempWorkspaceTest):
    def write_csv(self, rows: str) -> Path:
        path = self.root / "questions.csv"
        path.write_text("question,document,first,last,answer\n" + rows, encoding="utf-8")
        return path

    def test_import_adds_manual_questions(self) -> None:
        path = self.write_csv("How loud before ear protection?,manual-a,3,3,85 decibels\n"
                              "When are fuel samples drawn?,manual-b,1,1,\n")
        self.assertEqual(pc.import_questions(self.workspace, path, 3), 2)
        drafts = self.workspace.drafts()
        self.assertEqual([draft["id"] for draft in drafts], ["m0001", "m0002"])
        self.assertEqual(drafts[0]["origin"], "manual")

    def test_import_refuses_pages_outside_the_document(self) -> None:
        with self.assertRaisesRegex(SystemExit, "outside"):
            pc.import_questions(self.workspace, self.write_csv("Q?,manual-b,2,3,\n"), 3)


class BuildTests(TempWorkspaceTest):
    def accept_three(self) -> None:
        add_draft(self.workspace, "q0001", "When must a waiver request arrive?", "30 days", ["manual-a#p2"])
        add_draft(self.workspace, "q0002", "How loud before ear protection?", "85 decibels", ["manual-a#p3"])
        add_draft(self.workspace, "q0003", "What is the tire pressure limit?", "210 psi", ["manual-b#p2"],
                  kind="table")
        for identifier in ("q0001", "q0002", "q0003"):
            review(self.workspace, identifier)

    def test_text_build_writes_a_beir_dataset(self) -> None:
        self.accept_three()
        summary = pc.build_dataset(self.workspace, build_arguments(dev_share=0.5, marking="TEST MARKING"))
        output = Path(summary["output"])
        corpus = pc.read_jsonl(output / "corpus.jsonl")
        self.assertNotIn("manual-a#p4", [record["_id"] for record in corpus])
        self.assertEqual(len(pc.read_jsonl(output / "queries.jsonl")), 3)
        test = (output / "qrels" / "test.tsv").read_text(encoding="utf-8").splitlines()[1:]
        dev = (output / "qrels" / "dev.tsv").read_text(encoding="utf-8").splitlines()[1:]
        self.assertEqual(len(test) + len(dev), 3)
        self.assertEqual((output / "MARKING.txt").read_text(encoding="utf-8"), "TEST MARKING\n")
        info = pc.read_json(output / pc.PRIVATE_CORPUS_INFO)
        self.assertEqual(info["splits"], ["test", "dev"])
        listed = discover_private_datasets(self.root / "datasets")
        self.assertEqual([(entry.name, entry.splits) for entry in listed], [("private-test", ("test", "dev"))])

    def test_pdf_build_scores_pages_and_documents(self) -> None:
        self.accept_three()
        output = Path(pc.build_dataset(self.workspace, build_arguments(format="pdf", dev_share=0.5))["output"])
        manifest = pc.read_json(output / "pdf-manifest.json")
        self.assertEqual(manifest["splitUnits"], {"test": "page", "doc": "document", "dev": "page"})
        test_ids = {line.split("\t")[0] for line in (output / "qrels" / "test.tsv").read_text().splitlines()[1:]}
        doc_ids = {line.split("\t")[0] for line in (output / "qrels" / "doc.tsv").read_text().splitlines()[1:]}
        self.assertEqual(test_ids, doc_ids)
        self.assertEqual(pc.read_json(output / "query-groups.json")["q0003"]["source"], "llm")

    def test_build_refuses_unjudged_candidates_and_public_names(self) -> None:
        add_draft(self.workspace, "q0001", "Who gets training records?", "unit training manager", ["manual-a#p2"])
        review(self.workspace, "q0001", notRelevant=[])
        with self.assertRaisesRegex(SystemExit, "unjudged"):
            pc.build_dataset(self.workspace, build_arguments())
        with self.assertRaisesRegex(SystemExit, "private-"):
            pc.build_dataset(self.workspace, build_arguments(name="manuals"))
        summary = pc.build_dataset(self.workspace, build_arguments(allow_unjudged=True))
        self.assertEqual(summary["testQueries"], 1)

    def test_build_refuses_changed_pdfs(self) -> None:
        self.accept_three()
        Path(self.workspace.documents[0]["file"]).write_bytes(b"%PDF-1.4 edited")
        with self.assertRaisesRegex(SystemExit, "changed"):
            pc.build_dataset(self.workspace, build_arguments())

    def test_dev_split_keeps_questions_on_one_page_together(self) -> None:
        items = [{"id": f"q{index}", "relevant": [f"doc#p{index // 2 + 1}"]} for index in range(20)]
        dev = pc.assign_dev(items, 0.3, random.Random(1))
        for index in range(0, 20, 2):
            self.assertEqual(f"q{index}" in dev, f"q{index + 1}" in dev)
        self.assertEqual(dev, pc.assign_dev(items, 0.3, random.Random(1)))


class PoolFromRunTests(TempWorkspaceTest):
    def test_top_unjudged_pages_become_candidates(self) -> None:
        add_draft(self.workspace, "q0001", "When must a waiver request arrive?", "30 days", ["manual-a#p2"])
        review(self.workspace, "q0001")
        run = self.root / "run"
        run.mkdir()
        pc.write_json(run / "run-config.json", {"dataset": "private-test", "split": "test"})
        pc.write_json(run / "document-rankings.json", {
            "bm25": {"q0001": {"manual-a#p2": 9.0, "manual-b#p2": 5.0, "manual-a#p4": 4.0}},
            "semantic": {"q0001": {"manual-b#p2": 0.9}, "unknown": {"manual-a#p1": 1.0}},
        })
        result = pc.pool_from_run(self.workspace, run, depth=2)
        self.assertEqual(result["added"], {"bm25": 1})
        self.assertEqual(pc.review_items(self.workspace)[0]["pending"], ["manual-b#p2"])


class ReviewServerTests(TempWorkspaceTest):
    def setUp(self) -> None:
        super().setUp()
        add_draft(self.workspace, "q0001", "When must a waiver request arrive?", "30 days", ["manual-a#p2"])
        self.server = serve(self.workspace, 0, "tester")
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"

    def call(self, path: str, body: dict | None = None, headers: dict | None = None) -> tuple[int, dict]:
        data = None if body is None else json.dumps(body).encode()
        request = urllib.request.Request(self.base + path, data=data, headers={
            **({"Content-Type": "application/json"} if body is not None else {}), **(headers or {})})
        try:
            with urllib.request.urlopen(request) as response:
                return response.status, json.loads(response.read())
        except urllib.error.HTTPError as error:
            return error.code, {}

    def test_review_round_trip(self) -> None:
        status, summary = self.call("/api/summary")
        self.assertEqual((status, summary["items"][0]["status"]), (200, "new"))
        _, item = self.call("/api/item?id=q0001")
        self.assertTrue(all("snippet" in candidate for candidate in item["candidates"]))
        status, saved = self.call("/api/review", {
            "id": "q0001", "decision": "accepted", "question": "When is a waiver due?", "answer": "30 days",
            "relevant": ["manual-a#p2"], "notRelevant": item["pending"], "table": False, "note": ""})
        self.assertEqual((status, saved["status"], saved["question"]), (200, "accepted", "When is a waiver due?"))
        self.assertEqual(pc.read_jsonl(self.workspace.root / pc.REVIEWS)[0]["reviewer"], "tester")

    def test_new_question_from_a_page(self) -> None:
        status, item = self.call("/api/question", {"page": "manual-b#p1", "question": "When are fuel samples taken?"})
        self.assertEqual((status, item["id"], item["origin"]), (200, "m0001", "manual"))

    def test_bad_requests_are_refused(self) -> None:
        self.assertEqual(self.call("/api/summary", headers={"Host": "evil.example"})[0], 403)
        self.assertEqual(self.call("/api/review", {"id": "q0001", "decision": "accepted", "relevant": []})[0], 400)
        request = urllib.request.Request(self.base + "/api/review", data=b"{}", headers={"Content-Type": "text/plain"})
        with self.assertRaises(urllib.error.HTTPError) as caught:
            urllib.request.urlopen(request)
        self.assertEqual(caught.exception.code, 415)


if __name__ == "__main__":
    unittest.main()
