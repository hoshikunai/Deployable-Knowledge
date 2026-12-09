# Building a corpus from private (CUI) documents

This guide builds a BEIR-style retrieval benchmark from documents that can't leave your machine.
The documents might be Controlled Unclassified Information (CUI), proprietary manuals or anything
else no outside service may see. Every step runs locally:

| Step                         | Tool                                        | What you do                                        |
| ---------------------------- | ------------------------------------------- | -------------------------------------------------- |
| 1. Read the PDFs             | `private_corpus.py init`                    | Point it at a folder of PDFs                       |
| 2. Get candidate questions   | `private_corpus.py draft` and/or `import`   | Let a local model draft, or bring your own         |
| 3. Review                    | `private_corpus_review.py` (browser, local) | Fix or reject questions; judge the suggested pages |
| 4. Build the dataset         | `private_corpus.py build`                   | One command                                        |
| 5. Run the benchmark         | bench GUI or `run_suite.py`                 | As for any corpus                                  |
| 6. Fill the gaps, then rerun | `private_corpus.py pool`, review, `build`   | Judge pages the systems found that nobody checked  |

The tools take on the slow parts: picking pages, drafting questions, checking that each quoted
answer really is on its page, flagging questions that copy the page's wording, and finding
**other pages that might also answer each question**. That last check is what makes a hand-built
benchmark trustworthy, and the part people usually skip. Your job is judgment: is this a
question a real user would ask, and does this page answer it?

Like `pdf-eval`, the corpus is **scored by page**. Each question lists every page that answers
it. A search hit counts when any chunk from one of those pages is ranked. See
`BUILDING_A_PDF_CORPUS.md` for how page scoring works in the harness.

---

## 0. Before you start: handling the data

These rules are for CUI. Use the same care for any restricted data, and follow your
organization's CUI program and system security plan where they say more.

- **Use a system authorized for the data.** CUI must be processed on systems that meet your
  organization's requirements, typically NIST SP 800-171. If you're unsure whether your
  workstation qualifies, ask your ISSM or CUI program office before copying anything onto it.
- **Treat everything the tools produce as CUI.** The questions, answers, quoted evidence,
  `pages.json` (the full text of every page), the built dataset and the benchmark's runtime
  copies are all derived from the documents. Mark and store them like the source. `build
--marking "..."` writes a `MARKING.txt` into the dataset folder.
- **No cloud AI on this data.** Keep cloud assistants away from the workspace, the built dataset
  and anything else derived from the documents. That includes Claude Code, ChatGPT and Copilot
  chat, and an Ollama "cloud" model. The scripts help enforce this:
  - `draft` refuses an Ollama server that isn't on this machine unless you pass
    `--allow-remote-ollama`. Pass that only for a server that is approved for the data.
  - It refuses Ollama cloud models (`…:cloud`, `…-cloud`, or any model Ollama reports as served
    remotely).
  - The review page only accepts connections from this machine (`127.0.0.1`).

  Run them in a plain terminal, not inside an AI coding session that can read files. If you must
  use Claude Code in this repository on the same machine, keep the workspace outside the
  repository and add `Read` deny rules for the workspace and `benchmarks/beir/datasets/private-*/`
  to `.claude/settings.local.json`. Check the Claude Code permissions documentation for how to
  write absolute Windows paths. Deny rules stop the file tools, not every shell command, so treat
  them as a second safeguard, never as your only control.

- **Keep it out of Git.** The workspace refuses to live inside the repository unless Git ignores
  that folder. Dataset names must start with `private-`, and `benchmarks/beir/.gitignore` ignores
  `datasets/private-*/`. The bench GUI lists private corpora from the dataset folder itself, so
  their names never appear in a committed file. Check `git status` before any commit anyway.
- **Know where the copies are.** Besides the workspace (step 1) and
  `benchmarks/beir/datasets/private-<name>/`, preparing a corpus creates
  `.cache/beir/runtime-private-<name>-*/`, an app database plus a copy of every document. Run
  folders under `benchmarks/beir/runs/` hold query IDs, page IDs and scores, and the bench GUI
  keeps job logs in `.cache/bench-gui/`. When the work is
  finished, delete these according to your organization's procedures.

### Moving the tools to an offline machine

If the authorized machine has no internet, copy over:

1. this repository, with `node_modules` installed and the app built (`npm run build`);
2. the Python environment `benchmarks/beir/.venv` (or a wheelhouse of `requirements.txt`);
3. Ollama and a model, e.g. `ollama pull gemma4:e4b` on a connected machine, then copy the
   `~/.ollama/models` folder;
4. the embedding and reranker model caches under `.cache/` if you'll run the benchmark there.

The scripts never use the network except to reach Ollama on `127.0.0.1`.

---

## 1. Plan the corpus

**Documents.** Choose the documents your users actually search, then add distractors:

- **Several kinds**: prose instructions, table-heavy pages, forms, scanned pages and slides
  exported to PDF. Include several of each kind you care about, so one odd file can't dominate.
- **Distractors**: documents on similar topics that no question targets. They make the search
  harder in a realistic way. Every page of every PDF in the folder goes into the corpus, whether
  or not a question points at it.
- **No duplicates**: two byte-identical PDFs are refused, because the app would store them as one
  document. Near-duplicates (an old and a new revision) are allowed but make many questions
  correct on two pages. Keep one revision unless that ambiguity is what you want to test.

**How many questions.** Decide first which groups you will compare (for example table questions
versus prose questions, or questions from model drafts versus questions people wrote). Aim for
**at least 50 accepted questions per group**, and 150–300 overall. With fewer than about 40, a
handful of questions decides the p-values. That figure is a rule of thumb, not a power
calculation.

**Where the questions come from.** In order of value:

1. **Real questions users asked**, from help-desk tickets, chat logs or interviews. These are the
   only ones that show how people really phrase a search. Bring them in with `import`.
2. **Questions experts write while reading the documents** (`import`, or the review page's
   "Write a question" button).
3. **Model drafts** (`draft`). They are fast and plentiful but systematically different from
   real questions, so always report them as a separate group.

A mix works well. Drafts give you coverage quickly; real and expert questions keep the benchmark
honest.

---

## 2. Create a workspace

Put the workspace on encrypted storage, **outside the repository**:

```powershell
cd benchmarks\beir
$env:Path = "C:\Program Files\nodejs;$env:Path"   # init runs Node's pdf-parse
.venv\Scripts\python.exe private_corpus.py init --pdfs D:\cui\source-pdfs --work D:\cui\corpus-work
```

`init` reads every page with pdf-parse, the parser the app's PDF ingestion uses. A page number
in this toolkit therefore always means the **physical page**, counted from 1 at the first page of
the file, not the number printed on the page. The output lists:

- `pagesWithoutText`: pages with no text layer (scans). The app can only search them after OCR.
  The draft step skips them, and questions you aim at them measure OCR rather than retrieval.
- `mostlyScanned`: documents that are mostly scans. Run OCR on them first (for example with
  `ocrmypdf`) and start a fresh workspace, or keep them as distractors.

Document IDs come from the file names (`AFMAN 11-2.pdf` becomes `AFMAN-11-2`). If two files map
to the same ID, `init` stops; rename one. After `init`, **don't edit the PDFs**: `build` checks
their SHA-256 and refuses files that changed, since every page judgment would be suspect.

---

## 3. Get candidate questions

### 3a. Model drafts (optional)

```powershell
.venv\Scripts\python.exe private_corpus.py draft --work D:\cui\corpus-work --target 150
```

For a target of 150 accepted questions it drafts 240 (`--oversample 1.6`, since reviewers reject
some). It:

1. **Sorts every page** into blank, short (`--min-words`, default 60), contents/index, table-like
   or prose. Only table-like and prose pages are used.
2. **Spreads the drafts across documents** by the square root of each document's usable pages, so
   a 600-page manual doesn't supply most of the questions. About a quarter (`--table-share`) come
   from table-like pages, where there are any.
3. **Asks the local model** (`--model`, default `gemma4:e4b`) for one question per page, with a
   short answer and the exact sentence that holds it. Each draft is given one style (what / how
   many / who / when / how do I / is it allowed / short keyword query), so the questions vary.
   The model may also say the page has nothing worth asking (a distribution list, a signature
   block, and so on); such pages are skipped.
4. **Checks each draft** (see the warnings table in step 4) and **pools candidate pages**: the top
   BM25 pages for the question and answer, plus every page containing the answer's exact wording
   when that wording is distinctive.

Speed depends on the model and hardware, and a CPU-only machine is much slower than a GPU.
Run a small target first (`--target 5`): `draft` prints the time left after each page, and
running it again with the real target continues from there. Press Ctrl+C anytime: running `draft` again resumes, and raising `--target` adds more. Pages
already tried are never drafted twice.

Any local instruction-tuned model works. A larger one writes more natural questions with fewer
copied phrases, but takes longer.

### 3b. Questions people wrote

Collect them in a spreadsheet and save it as CSV (UTF-8):

| question                                           | document    | first | last | answer (optional) | kind (optional) | id (optional) |
| -------------------------------------------------- | ----------- | ----- | ---- | ----------------- | --------------- | ------------- |
| How long is a waiver good for once it's approved?  | AFMAN-11-2  | 37    | 37   | one year          | fact            |               |
| What has to be in a mishap report's first section? | DAFI-91-204 | 52    | 53   |                   | topic           |               |

- `document` is the workspace document ID. Run `status` to list them.
- `first` and `last` are physical pages. Give the range where the writer expects the answer; the
  review step still checks it.
- `kind` is a free label you want to score separately (`fact`, `table`, `topic`, …). It defaults
  to `fact`.
- IDs default to `m0001`, `m0002`, … Model drafts are `q0001`, ….

```powershell
.venv\Scripts\python.exe private_corpus.py import --work D:\cui\corpus-work D:\cui\user-questions.csv
```

Imported questions get the same checks and candidate pages as drafts.

---

## 4. Review

```powershell
.venv\Scripts\python.exe private_corpus_review.py --work D:\cui\corpus-work --reviewer CP
```

Open `http://127.0.0.1:8765/` in Edge, Chrome or Brave. Their built-in PDF viewer opens at the
right page; Firefox's may not. Every decision is saved the moment you make it, so stop and resume
whenever you like.

The page has three columns: the question list, the question you're reviewing, and the PDF.
**Show extracted text** switches the viewer to the text pdf-parse read from the page, which is
what the app indexes. If the answer isn't in that text, no search method can find it.

### For each question

1. **Is it a good question?** Reject it unless all of these hold:
   - **Real**: someone doing the job could plausibly search for it.
   - **Standalone**: it makes sense without the page. "What does the table show?" fails.
   - **Answerable here**: the page truly answers it, not merely mentions the topic.
   - **Specific**: not general knowledge that most documents would answer.

   Edit freely. Rewording a good question is faster than rejecting it. In particular, **reword
   phrases copied from the page** into what a user would type. Copied wording rewards keyword
   search and makes BM25 look better than it is. Keep the acronyms, form numbers and names users
   really use.

2. **Judge every candidate page.** Each candidate shows why it was suggested (`bm25`, `answer`,
   or later `run:…`) and an excerpt. Mark it **Relevant** if a user who reached that page could
   answer the question from it, and **Not relevant** otherwise. A glossary entry that only
   defines a term usually isn't relevant to a "where" or "how" question; the paragraph that
   gives the actual rule is. **Accept stays disabled until every candidate is judged.** When the
   rest are clearly unrelated, press **n** to mark them all not relevant at once.
3. **Add pages you know about.** If the same fact is repeated elsewhere (in a summary table, an
   attachment, a later chapter), add those pages with **Add relevant page**. A page that answers
   the question but isn't listed counts as a miss, which penalizes whichever method found it.
4. **Tick "The answer is in a table"** when it is. This drives `group_metrics.py --by table`.
5. **Accept** (`a`), **Reject** (`r`) or **Skip** (`s`) for later. The next question opens
   automatically.

Keys (when you're not typing in a field): `j`/`k` next/previous question, `a`/`r`/`s` decide,
`n` mark the remaining candidates not relevant, `[`/`]` previous/next page, `t` PDF or text.

### Warnings

| Warning                | Meaning                                                                            | Usual action                    |
| ---------------------- | ---------------------------------------------------------------------------------- | ------------------------------- |
| evidence not on page   | The model's quoted sentence isn't on the page, so the model may have made it up    | Check closely; often reject     |
| refers to its context  | Says "this document", "the table", "above", "according to" …                       | Reword or reject                |
| copies page wording    | Six or more consecutive words from the page, or 85%+ of its key words on the page  | Reword                          |
| near duplicate of …    | Very similar to an earlier question                                                | Keep one                        |
| answer text on N pages | The answer's wording appears on more than 10 pages, too many to list as candidates | Make the question more specific |
| page has no text layer | The question targets a scanned page                                                | Reject, or keep as an OCR test  |

The **To do with warnings** filter shows only the questions with warnings. `overlap` and `copied
run` are always shown; lower is better.

### Write questions while you read

When a page suggests a better question than the draft, use **Write a question for the viewed
page**. It is added as a manual question with its own candidate pages.

### Pace and a second opinion

Time your first 20 questions to estimate the rest; reviewing gets faster once the rules are
familiar. If you can, have a second person review 10–20% of the questions
separately (copy the workspace, run with their `--reviewer`, compare the two `reviews.jsonl`
files). Disagreements show which rules need to be written down more clearly.

Check progress anytime:

```powershell
.venv\Scripts\python.exe private_corpus.py status --work D:\cui\corpus-work
```

`status` counts questions by state and kind, and accepted questions per document (look for
documents with too few). `decisionsByWarning` shows how often you rejected questions with each
warning. If one warning almost never leads to a rejection, you can skim those questions faster.

---

## 5. Build

```powershell
.venv\Scripts\python.exe private_corpus.py build --work D:\cui\corpus-work `
    --name private-manuals --dev-share 0.3 --marking "CUI" --description "Private manuals, scored by page"
```

- **`--name`** must start with `private-`. The dataset goes to
  `benchmarks/beir/datasets/private-manuals/`.
- **`--format pdf`** (the default) copies the PDFs and has the app ingest them, so parsing modes
  (standard, Docling, PDF cleanups) can be compared. It writes a `test` split scored by page and a
  `doc` split scored by whole document. **`--format text`** writes each page's text into
  `corpus.jsonl` instead: plain BEIR that any retriever (Anserini, Pyserini, …) can read, but the
  app's PDF parsing is skipped. Questions whose only relevant pages have no text are left out.
- **`--dev-share 0.3`** holds 30% of the questions out as a `dev` split. **Tune on `dev`, report
  on `test`.** Choosing settings by their `test` score leaks the test set into the design. The
  split is drawn per document, and questions that share a relevant page stay in the same split.
- **`--description`** is what the bench GUI shows. Keep it generic.
- `build` refuses while any accepted question has unjudged candidates. `--allow-unjudged` counts
  them as not relevant, and records how many it did that for.
- `--replace` rebuilds an existing dataset. You'll need it after step 7.

Besides the usual BEIR files, the folder holds `query-groups.json` (origin, kind, table and
text-layer labels for each question), `answers.json` (answers and evidence, for later answer
evaluation; the retrieval run ignores them) and `private-corpus.json`, a record of how the
dataset was built (models, counts, seed). That record is also how the bench GUI finds the corpus.

## 6. Run the benchmark

Private corpora appear in the bench GUI like any other. From the command line:

```powershell
npm run bench -- prepare private-manuals
npm run bench -- run private-manuals --split dev
```

For PDF corpora, compare parsing modes with `--document-parsing docling` or `docling-cleanup`, as
in `BUILDING_A_PDF_CORPUS.md`. Then break a finished run down by group:

```powershell
.venv\Scripts\python.exe group_metrics.py runs\RUN_FOLDER --by source     # llm vs manual
.venv\Scripts\python.exe group_metrics.py runs\RUN_FOLDER --by type       # fact / table / topic …
.venv\Scripts\python.exe group_metrics.py runs\RUN_FOLDER --by table
.venv\Scripts\python.exe group_metrics.py runs\RUN_FOLDER --by textLayer  # PDF format only
```

## 7. Fill the gaps (pooling), then rerun

Your candidate pages came from BM25 and phrase search. Semantic search can find a page that also
answers a question but shares none of its words. As things stand that counts as a miss, which
unfairly penalizes semantic search. TREC handles this by judging the top results of every system,
and you can do the same:

```powershell
.venv\Scripts\python.exe private_corpus.py pool --work D:\cui\corpus-work runs\RUN_FOLDER --depth 10
```

This adds each accepted question's top 10 unjudged pages from every method (BM25, semantic,
hybrid) as new candidates. Those questions go back to **needs judging**. Review them (the
**To do** filter shows them), rebuild with `--replace`, and rerun. Pool from runs on the `test`
split too. Pooling adds judgments without changing any question, so it doesn't leak the test set.
One round is usually enough. If the second round still turns up many new relevant pages, the
questions are probably too vague.

## 8. Report honestly

- Report each group separately (origin, kind) with its question count. An overall average depends
  on whatever mix you happened to build.
- Say how the questions were made: model, number of reviewers, the pooling depth and runs used,
  and the acceptance rate (`status`).
- Model-drafted questions come from a single page and tend to name that page's terms, which
  favours keyword search even after rewording. If drafts and real questions rank methods
  differently, trust the real questions.
- Read per-question rank changes before trusting a small average difference, and confirm a
  conclusion on a second corpus when you can.

---

## Workspace files

All are plain JSON or JSON Lines, so you can inspect or fix them by hand. Every one is CUI if the
source is.

| File               | Contents                                                                                     |
| ------------------ | -------------------------------------------------------------------------------------------- |
| `workspace.json`   | Source folder, documents (ID, path, page count, SHA-256)                                     |
| `pages.json`       | Every page's pdf-parse text                                                                  |
| `drafts.jsonl`     | Every question: origin, kind, text, answer, evidence, seed pages, candidates, warnings       |
| `attempts.jsonl`   | Pages the drafter has tried and what happened, so `draft` resumes                            |
| `reviews.jsonl`    | Every review decision, appended; the latest one for a question wins (undo by deciding again) |
| `candidates.jsonl` | Candidate pages added by `pool`                                                              |

## Troubleshooting

| Problem                                        | Fix                                                                        |
| ---------------------------------------------- | -------------------------------------------------------------------------- |
| `init` fails running `node`                    | Put Node on PATH: `$env:Path = "C:\Program Files\nodejs;$env:Path"`        |
| "inside the repository and not ignored by Git" | Move the workspace outside the repository                                  |
| `draft`: "Five replies in a row failed"        | Start Ollama (`ollama serve`) and check the model name with `ollama list`  |
| Many drafts warn "evidence not on page"        | The model is too small or the pages are noisy; try a larger model          |
| Most drafts on some document are unusable      | It's mostly front matter, forms or lists; leave it as a distractor         |
| The PDF opens at page 1                        | Use a Chromium browser, or switch to extracted text                        |
| `build`: "changed since init"                  | The PDFs were edited or moved; restore them, or start a new workspace      |
| The GUI doesn't list the corpus                | The folder must be `datasets/private-*/` and contain `private-corpus.json` |
