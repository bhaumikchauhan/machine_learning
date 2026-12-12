# RAG over my ML notes: plan

Ask questions about this repo's notes and get answers grounded in them. Started 2026-12-09 on branch `rag`, after DeepLearning.AI's "Retrieval Augmented Generation (RAG)" course. Decisions and why: [feature_notes.md](feature_notes.md).

Habits carried over from the prompting course: an evaluation set first, a keep rule written before comparisons, changes judged on dev, the test set used once.

| # | Step | Who | Prediction | Result |
|---|---|---|---|---|
| 1 | Branch, folder, venv | Claude | – | ✅ `rag/`, Python 3.11 |
| 2 | The answering model | User decides | – | ✅ Haiku 5.5 |
| 3 | The corpus | User decides | – | ✅ concepts, problem notes, plans: about 85,000 words |
| 4 | The evaluation set: questions, the note section each one is answered from, answerable and unanswerable; a dev / test split | User | | ⏸ Shelved 2026-12-12: prompts for single, number, two written and plumbing-tested; near_miss in progress; outside_knowledge, false_premise not started. Moved to a public dataset that comes with questions (see feature_notes) |
| 5 | The metrics: retrieval (does the right section come back: recall@k, MRR) and answers (correct, grounded, declined when it should) | User decides | | |
| 6 | Baselines: no retrieval (the model's memory only); the whole corpus in the prompt, cached | User | | |
| 7 | The keep rule, before any retrieval change is compared | User | – | |
| 8 | Chunking | User decides | | |
| 9 | Keyword search (BM25) | | | |
| 10 | Semantic search (an embedding model) | | | |
| 11 | Optional: hybrid search, reranking | | | |
| 12 | The test set, once; write-up | | | |
