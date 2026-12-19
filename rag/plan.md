# RAG over my ML notes: plan

Ask questions about this repo's notes and get answers grounded in them. Started 2026-12-09 on branch `rag`, after DeepLearning.AI's "Retrieval Augmented Generation (RAG)" course. Decisions and why: [feature_notes.md](feature_notes.md).

Habits carried over from the prompting course: an evaluation set first, a keep rule written before comparisons, changes judged on dev, the test set used once.

| # | Step | Who | Prediction | Result |
|---|---|---|---|---|
| 1 | Branch, folder, venv | Claude | – | ✅ `rag/`, Python 3.11 |
| 2 | The answering model | User decides | – | ✅ Haiku 5.5 |
| 3 | The corpus | User decides | – | ✅ concepts, problem notes, plans: about 85,000 words (replaced by the dataset in 4b) |
| 4 | The evaluation set: questions, the note section each one is answered from, answerable and unanswerable; a dev / test split | User | | ⏸ Shelved 2026-12-12: prompts for single, number, two written and plumbing-tested; near_miss in progress; outside_knowledge, false_premise not started. Moved to a public dataset that comes with questions (see feature_notes) |
| 4b | The dataset instead: [enelpol/rag-mini-bioasq](https://huggingface.co/datasets/enelpol/rag-mini-bioasq) (CC BY 2.5), in `data/` (gitignored). 40,181 PubMed passages (median 204 words); 4,012 train questions (used as dev) and 707 test (unopened until step 12); each with an answer and its right passage ids (median 6, up to 157); all answerable | User decides | – | ✅ 2026-12-12 |
| 5 | The metrics: retrieval (does the right section come back: recall@k, MRR) and answers (correct, grounded, declined when it should) | User decides | | ✅ 2026-12-13: retrieval **MRR@10** on every dev question (decision 6); answers judged correct / partly / wrong / declined by an LLM judge (Claude Code, `claude -p`) against the reference answer, on 100 stratified dev questions, yes/no scored apart (decisions 7, 9, 12, 13) |
| 6 | Baselines: no retrieval (the model's memory only: the floor); the right passages from `relevant_passage_ids` (perfect retrieval: the ceiling). The whole corpus (~8.4M words, ~11M tokens) doesn't fit | User | Ceiling: hardly any partly, wrong or declined | ✅ 2026-12-14, 100 dev questions. Open questions (87): floor 46 correct, ceiling 71 (+25); yes/no (13): 7 → 11, always-Yes 10. Judge noise ~2.2 verdicts in 100 between two runs (current judge prompt). Final (98 questions after decision 28, answer prompt v2): floor 54 correct, ceiling 83 |
| 7 | The keep rule, before any retrieval change is compared | User | – | ✅ 2026-12-14, changed 2026-12-15 (decision 26): on 10 folds stratified by number of right passages (`folds.csv`), the 3,912 evaluated dev questions: closes at least 10% of the remaining gap to 1.0 **and** wins at least 9 of 10 folds (first version: +5% relative, a number without a reason) |
| 8 | Chunking | User decides | | ✅ 2026-12-14: none; the abstracts are short (median 204 words, 91% ≤ 300). Revisit for embedding models' input limit |
| 9 | Keyword search (BM25) | | 21+ highest, 1 lowest | ✅ 2026-12-15: MRR@10 0.841 on the 3,912 evaluated questions (0.820 on all 4,012; 100 left out whose right passages are only author lists, decision 19); top 10: 95%, first: 78%; bins 1 / 2–5 / 6–20 / 21+: 0.76 / 0.79 / 0.88 / 0.95. On the final 3,903 (decision 28): **0.843** |
| 10 | Semantic search (an embedding model) | | | ✅ 2026-12-15: MedCPT 0.783, rejected (BM25 0.841); finds 113 questions BM25 misses. On the final 3,903: 0.785 |
| 11 | Optional: hybrid search, reranking | | | ✅ 2026-12-15: RRF hybrid (BM25 + MedCPT, k = 60, 100 deep) kept: 0.864, 14.4% of the gap, 9 of 10 folds. Cross-encoder reranking of its top 50: 0.883 but 8 of 10 folds, rejected. On the final 3,903: hybrid **0.866** (14.6% of the gap, 9 of 10), reranker 0.885 (8 of 10): same decisions. **Final retriever: the hybrid.** Answer check with its top 10 (98 questions, prompt v2): 75 correct, between floor 54 and ceiling 83 (decision 27) |
| 12 | The test set, once; write-up | | MRR@10 hybrid 0.83, BM25 0.81; 71% correct | ✅ 2026-12-16 (decision 31), 686 test questions: hybrid **0.876** (0.856–0.896), BM25 0.860; **77.6%** correct (74.3–80.5%). All above the expectation and in line with dev (0.866, 0.843, 76.5%): the dev choices carry over |

## To do (from 2026-12-16), discuss before changing anything

The ceiling (Haiku with the right passages) got 82 of 100 correct; with enough information in the passages it should be near 100. Its 18 misses: about 13 from the answer prompt, 5 from the data (decision 27).

| # | Item | Found in | Status |
|---|---|---|---|
| 1 | **Answer prompt, completeness:** 12 "partly" at the ceiling, nearly all long multi-point references (lists, summaries over 30 words); the 20–30-word guidance wins over "include everything" | ceiling verdicts by reference length | ✅ done 2026-12-16 (decision 30): answers got longer (44 → 95 words on the 12) but the verdicts didn't move: the cause was the references (229), not length |
| 2 | **Answer prompt, over-literal declines:** question 250 (ceiling) declined because the passage called CD99 "a marker", not "widely used"; 2941 (hybrid) declined "in a clinical sense" though its rank-1 passage says PGT121 is explored for HIV-1. Cause: "if passages are given but are **not enough** to provide an answer … do not use memory" makes it all or nothing. Agreed direction (not yet applied): if the passages contain nothing relevant, decline without memory; if they hold partial information, answer from it | ceiling and hybrid declines | ✅ done 2026-12-16 (decision 30): 2941 fixed, 250 still declined |
| 2b | **Incomplete labels:** in 250 the hybrid answered correctly from passages the dataset doesn't mark as right ("MIC2 (CD99) … positive in 61 of 63 Ewing's sarcomas"), so MRR counts such passages as misses: every retriever's MRR is slightly pessimistic. How common? | hybrid declines | dropped 2026-12-16: it would only show how pessimistic MRR is, about equally for every retriever, so no decision depends on it |
| 3 | **A second kind of empty passage:** question 3049's only right passage is a list of collaborator names, which the "Author information" check (decision 19) doesn't catch. How many such passages and questions? | ceiling declines | ✅ done 2026-12-16 (decision 28): 75 name-list passages, 9 more questions left out (3,903 evaluated; 98 of the 100); every keep-rule decision unchanged |
| 4 | **References that don't answer the question:** 3399 (reference about verbal cognition, question about X-inactivation), 1100 (asks for examples, reference about evolutionary origin), 1918 (reference "insulin sensitising", passages describe blocking glucagon). How common, and what to do with them? | ceiling wrong and declined | ✅ done 2026-12-16 (decision 29): left in and noted; MRR never uses references, and in the answer check they lower every run alike |
| 5 | **After any answer-prompt change:** re-run the floor, ceiling and hybrid answers (the answers change, not only the verdicts) and re-judge; the judge's noise check stays valid only if the judge prompt is unchanged | – | ✅ done 2026-12-16: floor, ceiling and hybrid re-run with prompt v2; +1, +1, −1 correct, within noise; v2 kept |
| 6 | **The test set (step 12), once:** what to score (MRR@10 of the hybrid on the 707; an answer check on a test sample?), and the expected result written first | – | ✅ done 2026-12-16 (decision 31): MRR@10 of the hybrid and BM25, answer check on all 686; results in step 12 |
| 7 | The other points to discuss | user | ✅ done 2026-12-16: nothing left; problem closed |

## Vector databases (from 2026-12-17, branch `vector-db`)

The last item of roadmap phase 2. Our MedCPT search was exact: every question scored against all 42,323 saved piece vectors (`output/medcpt_pieces.npy`, 768 numbers each, dot product). A vector database builds an index ahead of time and compares each question with only part of them: faster, but approximate (it can miss a true neighbour). Nothing is re-embedded; the measure stays the dot product.

**Measured against exact search, on the 3,903 dev questions** (the test set stays used once):
1. **Recall@100:** the share of the exact top 100 passages the index also returns (how much it keeps).
2. **MRR@10** of MedCPT alone and of the hybrid built from the index's list (whether the misses hurt).
3. **Time per question** (what the index is for), and the time to build it.

| # | Step | Who | Prediction | Result |
|---|---|---|---|---|
| V1 | FAISS installed; an exact index (`IndexFlatIP`) reproduces the saved MedCPT top 100 (same sets) | Claude | – | ✅ 2026-12-18: faiss-cpu 1.16.1; same set for 4,009 of 4,012, the 3 others differ only at rank 100 by rounding ties; 0.09 ms per question (exact, CPU). The exact FAISS lists are the reference for recall@100 |
| V2 | The rule for choosing an index setting (how much recall or MRR may be given up for speed), written before any result | User | – | ✅ 2026-12-19 (decision 32): pass if the hybrid's MRR@10 with the index's lists ≥ exact's − 0.0005 (about 4 rank-1 → 2 slips in 3,903); the fastest passing setting wins; none passes → exact stays |
| V3 | **Graph index (HNSW)**, FAISS `IndexHNSWFlat` (inner product, 32 links per vector, the default). Every search asks for 300 pieces (the most a question needs for 100 distinct passages is 275), so the candidate list `efSearch` starts at 300: swept 300, 400, 600, 1,000, 2,000. For each: recall@100 against the exact FAISS lists, MRR@10 of MedCPT alone and of the hybrid (the index's top 100 fused with BM25's by RRF, as in decision 23), time per question; build time once. Choose by decision 32 | User (the sweep and the MRR loop), Claude (index code) | | |
| V4 | **Cluster index (IVF)**, FAISS `IndexIVFFlat` (inner product): k-means groups the pieces into 256 clusters (about √42,323 ≈ 206, rounded up to a power of 2) before any search; a question is searched only in its `nprobe` nearest clusters, swept 1, 2, 4, 8, 16, 32, 64. Same measures and the same rule | User (the sweep), Claude (index code) | | |
| V5 | **pgvector**: Postgres with the pgvector extension in Docker; the pieces in a table with a `vector(768)` column; an HNSW index on inner product (`vector_ip_ops`, pgvector's defaults: 16 links, build list 64); a search is `ORDER BY embedding <#> query LIMIT 300`; `hnsw.ef_search` swept as in V3 (pgvector allows up to 1,000). Same measures and rule, so FAISS and a real database are compared on the same questions | Claude (Docker and loading), User (the sweep) | | |
| V6 | Write-up: results in feature_notes, ANN concepts in concepts.md, the roadmap's vector-database item, study_resources.md for phase 2 (the phase ends here), then close and merge | Claude | – | |
