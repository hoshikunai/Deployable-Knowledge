"""Review drafted questions in the browser: edit them, accept or reject them, and judge every
candidate page that might also answer them. Serves only this machine (127.0.0.1).

    python private_corpus_review.py --work D:/corpus-work [--port 8765] [--reviewer initials]

Open the printed address in a Chromium browser (its PDF viewer jumps to #page=N). Decisions are
appended to reviews.jsonl in the workspace as you make them, so the server can be stopped anytime.
"""

from __future__ import annotations

import argparse
import json
import re
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from build_pdf_dataset import page_id
from private_corpus import (DRAFTS, REVIEWS, PageIndex, Workspace, append_jsonl, content_tokens,
                            item_state, latest_reviews, make_draft, next_id, pooled_candidates,
                            review_items, split_page_id, validate_review)

PAGE_HTML = Path(__file__).with_name("private_corpus_review.html")
SNIPPET_CHARS = 360
MAX_BODY_BYTES = 1 << 20


def snippet(text: str, terms: list[str]) -> str:
    """Page text around the first answer or question term, so a candidate can be judged at a glance."""
    lowered = text.lower()
    positions = [match.start() for term in terms
                 if (match := re.search(rf"\b{re.escape(term)}\b", lowered))]
    start = max(0, min(positions) - SNIPPET_CHARS // 3) if positions else 0
    if start:
        start = next((index + 1 for index in range(start, min(positions)) if text[index].isspace()), start)
    return " ".join(text[start:start + SNIPPET_CHARS].split())


class ReviewApp:
    def __init__(self, workspace: Workspace, reviewer: str) -> None:
        self.workspace = workspace
        self.reviewer = reviewer
        self.lock = threading.Lock()
        self.index: PageIndex | None = None

    def summary(self) -> dict:
        items = review_items(self.workspace)
        return {
            "reviewer": self.reviewer,
            "documents": [{"id": entry["id"], "pages": entry["pages"]} for entry in self.workspace.documents],
            "items": [{key: item[key] for key in ("id", "status", "kind", "origin", "warnings")}
                      | {"question": item["question"], "page": item["seedPages"][0]} for item in items],
        }

    def item(self, identifier: str) -> dict:
        draft = next((draft for draft in self.workspace.drafts() if draft["id"] == identifier), None)
        if draft is None:
            raise KeyError(identifier)
        state = item_state(draft, latest_reviews(self.workspace.root).get(identifier),
                           pooled_candidates(self.workspace.root).get(identifier, []))
        terms = content_tokens(state["answer"]) + content_tokens(state["question"])
        for candidate in state["candidates"]:
            candidate["snippet"] = snippet(self.workspace.page_text(candidate["page"]), terms)
        return state

    def page(self, document: str, number: int) -> dict:
        texts = self.workspace.pages.get(document)
        if texts is None or not 1 <= number <= len(texts):
            raise KeyError(f"{document} page {number}")
        return {"page": page_id(document, number), "text": texts[number - 1]}

    def review(self, event: dict) -> dict:
        with self.lock:
            ids = {draft["id"] for draft in self.workspace.drafts()}
            record = validate_review({**event, "reviewer": self.reviewer}, self.workspace, ids)
            append_jsonl(self.workspace.root / REVIEWS, record)
        return self.item(record["id"])

    def add_question(self, body: dict) -> dict:
        """A question the reviewer writes while reading a page, pooled like an imported one."""
        question, answer = str(body.get("question", "")).strip(), str(body.get("answer", "")).strip()
        document, number = split_page_id(str(body.get("page", "")))
        if not question:
            raise ValueError("Write the question first")
        self.page(document, number)
        with self.lock:
            if self.index is None:
                self.index = PageIndex(self.workspace.pages)
            drafts = self.workspace.drafts()
            record = make_draft(self.workspace, self.index, drafts, next_id(drafts, "m"), "manual",
                                str(body.get("kind") or "fact"), question, answer, None,
                                [page_id(document, number)], depth=5, extra={})
            append_jsonl(self.workspace.root / DRAFTS, record)
        return self.item(record["id"])


def make_handler(app: ReviewApp, port: int) -> type[BaseHTTPRequestHandler]:
    allowed_hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def refuse_foreign_host(self) -> bool:
            # Blocks DNS rebinding: a web page can't reach this server under another host name.
            if self.headers.get("Host") in allowed_hosts:
                return False
            self.send_error(HTTPStatus.FORBIDDEN, "Unexpected Host header")
            return True

        def send_json(self, value: object, status: HTTPStatus = HTTPStatus.OK) -> None:
            body = json.dumps(value, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def send_file(self, path: Path, content_type: str) -> None:
            body = path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.refuse_foreign_host():
                return
            url = urlparse(self.path)
            query = {key: values[0] for key, values in parse_qs(url.query).items()}
            try:
                if url.path == "/":
                    self.send_file(PAGE_HTML, "text/html; charset=utf-8")
                elif url.path == "/api/summary":
                    self.send_json(app.summary())
                elif url.path == "/api/item":
                    self.send_json(app.item(query["id"]))
                elif url.path == "/api/page":
                    self.send_json(app.page(query["doc"], int(query["page"])))
                elif url.path == "/pdf":
                    self.send_file(app.workspace.pdf_path(query["doc"]), "application/pdf")
                else:
                    self.send_error(HTTPStatus.NOT_FOUND)
            except (KeyError, ValueError) as error:
                self.send_json({"error": str(error)}, HTTPStatus.BAD_REQUEST)

        def do_POST(self) -> None:
            if self.refuse_foreign_host():
                return
            # Requiring JSON forces a CORS preflight, which this server never approves.
            if not self.headers.get("Content-Type", "").startswith("application/json"):
                self.send_error(HTTPStatus.UNSUPPORTED_MEDIA_TYPE)
                return
            length = int(self.headers.get("Content-Length", "0"))
            if length > MAX_BODY_BYTES:
                self.send_error(HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
                return
            try:
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                if not isinstance(body, dict):
                    raise ValueError("Expected a JSON object")
                if self.path == "/api/review":
                    self.send_json(app.review(body))
                elif self.path == "/api/question":
                    self.send_json(app.add_question(body))
                else:
                    self.send_error(HTTPStatus.NOT_FOUND)
            except (KeyError, ValueError) as error:
                self.send_json({"error": str(error)}, HTTPStatus.BAD_REQUEST)

    return Handler


def serve(workspace: Workspace, port: int, reviewer: str) -> ThreadingHTTPServer:
    app = ReviewApp(workspace, reviewer)
    server = ThreadingHTTPServer(("127.0.0.1", port), BaseHTTPRequestHandler)
    server.RequestHandlerClass = make_handler(app, server.server_address[1])
    return server


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--reviewer", default="", help="Stored with each decision, e.g. your initials.")
    arguments = parser.parse_args()
    server = serve(Workspace.load(arguments.work), arguments.port, arguments.reviewer)
    print(f"Review at http://127.0.0.1:{server.server_address[1]}/  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
