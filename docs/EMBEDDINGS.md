# Embeddings and models

Every model the app uses, and where it fits. All of them run on your machine. The setup page
downloads them on first run, and anything skipped there downloads the first time it's needed.
Cross-encoders are the exception: Hybrid search needs none by default, so one downloads only when
you pick it in **Settings › Agent › Hybrid ranking**.

### PDF, Word and PowerPoint

Word and PowerPoint files are converted to PDF first.

```mermaid
flowchart LR
    F["PDF"] --> T["Read the text"]
    F --> O["Tesseract<br/>reads text in images"]
    T --> C["Chunks"]
    O --> C
    C --> E["EmbeddingGemma 2"]
    E --> I[("Embeddings index")]
```

### Audio

```mermaid
flowchart LR
    A["Audio file"] --> W["Whisper<br/>writes down what's said"]
    W --> S["WeSpeaker<br/>labels who is speaking"]
    S --> C["Chunks"]
    C --> E["EmbeddingGemma 2"]
    E --> I[("Embeddings index")]
```

### Text and everything else

Text, Markdown, Excel and YouTube captions need no extra model. CSV files skip embedding.

```mermaid
flowchart LR
    T["Text"] --> C["Chunks"]
    C --> E["EmbeddingGemma 2"]
    E --> I[("Embeddings index")]
```

### Searching and answering

```mermaid
flowchart LR
    PDF["PDF"] --> I[("Embeddings index")]
    Audio["Audio"] --> I
    Text["Text"] --> I

    Q["Your question"] --> QE["EmbeddingGemma 2"]
    QE --> M["Closest chunks"]
    I --> M
    K["Keyword (BM25) matches"] --> H
    M -->|"Hybrid"| H{"Hybrid ranking"}
    H -->|"default"| RRF["Reciprocal rank fusion"]
    H -->|"if chosen"| R["Cross-encoder"]
    M -->|"Semantic"| Chat["Chat model"]
    RRF --> Chat
    R --> Chat
```

Hybrid search merges the semantic and keyword rankings with **reciprocal rank fusion** (RRF),
which needs no model: a chunk scores `1 / (60 + rank)` in each list that returned it. Choosing a
cross-encoder in Settings turns RRF off for that profile and rescores the merged candidates with
the model instead.

## The models

| Model                           | Job                                       | Stored in                |
| ------------------------------- | ----------------------------------------- | ------------------------ |
| **Gemma 4** (E2B, E4B, 26B A4B) | Writes answers and names new chats        | `models/`                |
| **EmbeddingGemma 2** (default)  | Turns chunks and searches into embeddings | `.cache/embeddings/`     |
| **Nomic Embed Text v1.5**       | Alternative embedding model               | `.cache/embeddings/`     |
| **Ettin 32M**, **MS Marco L6**  | Optional Hybrid cross-encoders            | `.cache/transformersjs/` |
| **Whisper tiny (English)**      | Transcribes audio                         | `.cache/transformersjs/` |
| **WeSpeaker**                   | Tells speakers apart in audio             | `.cache/transformersjs/` |
| **Tesseract (English)**         | Reads text in images and scanned pages    | `.cache/tessdata/`       |

Instead of Gemma, chat can use any model from an OpenAI-compatible or Anthropic API. Embeddings
can come from an OpenAI-compatible API too.

## What an embedding is

An embedding is a list of numbers that captures what a piece of text means. Texts about the same
thing get similar numbers, even when they use different words. That's what lets Semantic search
find "applying a tourniquet" when you search "stop the bleeding".

## How embeddings are used

- **Semantic search** compares your search's embedding with every chunk's.
- **Autotag** compares your tag names with a document's embeddings to pick tags that fit.
- **Switching embedding model** re-embeds everything in the background. Embeddings from
  different models can't be compared, so Semantic search only finds what's been redone so far.
- **Local-only documents** are only embedded by a local embedding model.
- **CSV files** aren't embedded. They're found by keyword search.

Installs that already have documents keep their embedding model; EmbeddingGemma 2 is only the
default for new installs, and switching is your choice in Settings.

The code is in `src/lib/server/embeddings/` and `src/lib/server/rag/embedding.ts`.

## Adding a model

- **Embedding model (GGUF):** add one entry to `LOCAL_EMBEDDING_MODELS` in
  `src/lib/constants/embedding.ts` with its repo, file, prefixes and, if the GGUF declares a
  window too large to allocate, a `contextSize`. It then appears in Settings.
- **Cross-encoder:** add one entry to `CROSS_ENCODER_MODELS` in `src/lib/constants/retrieval.ts`
  and a `CrossEncoder` class for it in `src/lib/server/rag/search/cross-encoders/registry.ts`.
  Type checking fails until both exist. It then appears under **Hybrid ranking**.

Return to [docs](README.md).
