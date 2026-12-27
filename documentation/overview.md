# ledger-assist

Status on 2026-12-27: example code, 94 tests pass offline with a fake model. One small local model (Qwen3-4B, not DeepSeek) was measured on the 20 easy synthetic invoices: 3 of 20 exact postings without examples, 10 of 20 with five. No training run yet. Not deployed.

```mermaid
flowchart LR
    A[Invoice or client message] --> B[Redact] --> C[Model] --> D[Checks] --> E[Person reviews] --> F[Export approved rows]
    F --> G[Optional hosted LoRA]
```

See [README](../README.md) for setup, limits and commands.

Next:

- Run `eval` with the model you plan to use and compare it with the README table.
- Check a host's data terms before any real client document.
- Fill the repository link into the article.
