# RAG over my ML notes: decisions

Each decision and why. Steps and results: [plan.md](plan.md).

## 1. The answering model: Haiku 5.5 (2026-12-09)

Options: Haiku 5.5 through the API, or Qwen4 35B-A3B run locally (30 tokens/s on this PC).

Chosen: **Haiku**. The evaluation will run many times while retrieval is tuned. Haiku answers in a few seconds, calls run in parallel, and 50 questions × 3 runs cost cents. The local model would take 30–90 s per answer, one at a time: hours per evaluation. The prompting course's helpers (`ask`, `evaluate`, caching) are ready for Haiku. Retrieval is the subject here, and it's the same whichever model writes the answer. Qwen4 stays an optional comparison at the end.

## 2. The corpus: concepts, problem notes, plans (2026-12-09)

Included (about 85,000 words, roughly 115k tokens):
- **Concepts:** concepts.md.
- **Problem notes:** titanic, house-prices, give-me-some-credit, credit-card-clustering, digit-recognizer and disaster-tweets `feature_notes.md`; gpt-from-scratch `learning_notes.md`.
- **Plans:** prompting/plan_prompting.md, gpt-from-scratch/plan.md, disaster-tweets/plan.md, disaster-tweets/plan_transformer.md, credit-api/azure_deployment_plan.md, roadmap.md.

Left out:
- **Setup text** (READMEs, CLAUDE.md, skills, study_resources.md): instructions and links, not knowledge.
- **prompting/document.md:** a frozen copy of concepts.md's lessons (prompting lesson 8). Two near-identical chunks would split retrieval between them.

Consequence: the whole corpus fits in Haiku's context window, so "everything in the prompt, cached" is a real baseline. Retrieval has to beat it on cost, speed or accuracy.

## 3. The evaluation set: drafted by Haiku, rewritten by me (2026-12-10)

Options: I write the questions (slow, my own words), Haiku drafts them from sections (fast, but it reuses each section's wording, which favours keyword search), or Claude Code writes them in the chat (no API cost, but it would then know the test questions).

Chosen: **Haiku drafts, I rewrite each question** (rephrase, synonyms), so the wording is how I'd really ask and BM25 gets no built-in advantage. Spec: 60 questions; 45 answerable (30 from one section, 10 combining two sections from different notes, 5 asking for a number) and 15 unanswerable (near miss, outside knowledge, false premise). Each row: question, expected answer, right section (`notes.py` id: file > heading path), kind.

**Spread across files: a floor, then proportional.** About 2 answerable questions per file (14 files, 28 questions), the rest in proportion to each file's words. Proportional alone would let the big files (house-prices 48 sections, gpt learning_notes 43) decide most of the score, so it would measure the app on a few files; equal numbers per file would over-weight thin files (disaster-tweets/plan.md, 1,310 words, against concepts.md, 20,000). The floor checks every file, and bigger files still count more, as they would in real use.

**Minimum section length: 100 words** for a section to get a question: enough content for a specific question. 218 of 270 sections qualify, at least 5 in every file; the 52 shorter ones (3,170 words) stay in the corpus and still compete in search.

**Two-section pairs from concepts.md's tags.** Each concepts.md entry ends with a problem tag (*HP: …*, *DT: …*), a written link from a concept to the problem where it came up. A pair is the concepts.md section holding a tagged entry plus the section of that problem's notes where it came up, found by reading. Not by embedding similarity: pairs chosen because a model puts them close would favour vector search, as copied wording favours BM25, and the closest pairs are often near-duplicates that don't need both sides. 10 pairs, spread across tags; one concepts.md section may appear in more than one pair (decided 2026-12-10: the big ones hold many tagged entries, so different partners give different questions; the cost is that the pairs cluster on 4 concepts sections), but no section is shared between a pair and another kind; RL and HF are skipped (not in the corpus), and API mostly points to credit-api/README.md, also not in the corpus.

**Number questions from sections that state a result** (159 of 218 have a 0.xxx score or a percentage): 5 of the 35 sections picked with the floor-then-proportional spread, chosen among those that contain one; the other 30 get single-section questions.

**A question can have several right sections.** Numbers and decisions are repeated (Titanic's Kaggle score is in its feature_notes, the roadmap and concepts.md). After drafting, every section holding the number together with a word from the fact (e.g. the segment name) becomes a candidate, and each candidate is read before it is added. No string rule is exact: in the plumbing test, "25%" alone matched 13 sections, the full quote 1, the segment name 6 (one without the share), and name + "25%" 5, one of them a different 25%; while rewriting, any other section that also answers the question is added. Retrieval counts as a hit if it returns any of them.

**Closed-book check (added 2026-12-11).** Each answerable draft is also sent to Haiku without any section, and a judge compares that answer with the expected one. A question answered correctly from memory tests memory, not retrieval, so it's rewritten to need the notes or dropped. Why: the plumbing test's first draft broke the common-knowledge rule despite the prompt ("Which project taught me GPT from scratch, and what dataset?" — Karpathy's video and Tiny Shakespeare are well known); generators follow such rules only partly. The unanswerable kinds are skipped: outside-knowledge questions are meant to be answerable from memory.

Rules: every rewrite is done before any search runs on the questions (rewriting after seeing misses would tune the set to the method), and after each rewrite the answer and the right section are checked again.

## 4. Shelved: the evaluation set over my notes (2026-12-12)

Writing the drafting prompts turned into a prompting exercise, not RAG practice: each kind needed several rounds (a `two` question answerable from one section; a near-miss answer claiming what "the notes only list" from one section, when 35 sections report leftovers). The work is kept in `01_questions.ipynb` (single, number, two done and plumbing-tested; step 5a checks quotes word for word). RAG continues on a public dataset that comes with questions, answers and the right passages; the notes corpus can come back later as a second test.

## 5. The dataset: rag-mini-bioasq, the enelpol copy (2026-12-12)

Chosen over BEIR SciFact (no written answers) and rag-mini-wikipedia (no right-passage ids): it has questions, answers and right passages, so both retrieval and answers can be scored. The enelpol copy has the empty passages removed and a fixed split; train (4,012) is the dev set, test (707) stays unopened until the end.

## 6. Retrieval metric: MRR@10 (2026-12-12)

Most questions have several right passages (median 6, up to 157), and one is often enough: the Secukinumab question has 27, and at least 7 say the whole answer on their own. Recall@k would punish questions with many right passages (5/157 at best for k = 5), so the main metric is **MRR@10**: 1 / rank of the first right passage in the top 10, 0 if none.

**k = 10:** 20 passages (~4,000 words) is too many when a few can answer and some returned passages will be irrelevant; cost is not the concern. Many questions at 0 would point to a problem with the retriever or the passages.

## 7. Answer judge: Qwen4 35B-A3B on my PC, temperature 0 (2026-12-12)

The expected answers are sentences (median 24 words), so word overlap can't score them ("It targets IL-17A" is right but shares almost no words). An LLM judges whether the answer says the same as the expected one. Chosen over Haiku (might favour its own phrasing) and Sonnet/Opus (cost): free, a different model family; about 100 verdicts in 10 minutes is enough, the rest run overnight.

**Temperature 0:** any T above 0 can still pick a less likely token where the judge writes the verdict, so the same answer could be "correct" in one run and "wrong" in the next, and that flip would look like an effect of the retriever in a paired comparison.

**Thinking on**, to be safe: the `reason` field (written before the verdict) already makes it reason, but thinking may still improve accuracy, at the cost of time. Estimate: 300–800 thinking tokens at ~30 tok/s is 10–27 s a verdict, so 100 take 17–45 minutes. Measured on a few verdicts first; if it is far over the 10-minute budget, the judge changes (Haiku, checked once against Opus), not the thinking or the number of questions.

## 8. Baselines: the floor and the ceiling (2026-12-12)

The whole corpus in the prompt (planned for the notes) doesn't fit: 40,181 × ~210 words ≈ 8.4M words, about 11M tokens, ~11 times a 1M context. More retrieved passages (k = 300) can't replace it: they still come from a retriever, so a miss can't be told apart from a weak answer. The ceiling instead: Haiku gets each question's **right passages** (`relevant_passage_ids`; median 6, at most 157, about 33,000 words), i.e. perfect retrieval. The floor: no passages, Haiku's memory only. A retriever is judged by where it lands between them.

## 9. The first 100 dev questions: stratified by number of right passages (2026-12-13)

The 100 should stand for the 4,012: a mix in the same proportions. Not picked for least overlap between right passages: 1,214 questions share a right passage with another, and they have more right passages (median 9, against 5), so avoiding overlap would favour questions that are harder to hit in the top 10 and pull MRR down. Stratified by number of right passages (the count that drives MRR), with a fixed seed; the 100 ids are saved in `data/` so every run uses the same list.

## 10. One answer prompt with two cases (2026-12-13)

A prompt that says "answer from the passages, else say they don't have it" would make the floor (no passages) decline every question and score 0, measuring the instruction instead of Haiku's memory. One system prompt for every run, so only the passages differ between floor, ceiling and retrievers: no passages given, answer from memory; passages given, answer only from them, and if they don't contain the answer, say "The passages don't have information about …" (not memory, which would hide a weak retriever's misses).

**Changed 2026-12-13: the judge is Claude Code (`claude -p`), not Qwen.** One call per verdict, each a fresh session (no verdict sees another), run from an empty folder so this repo's CLAUDE.md and project memory aren't loaded. Reason: a stronger judge, faster than Qwen's ~23 s per verdict (measured on a toy judgement: 656 tokens, mostly thinking), and covered by the Claude Code plan. The cost: no temperature setting, so verdicts can change between runs. That noise is measured instead of being zero by design: the same answers judged twice in separate sessions, and the share of changed verdicts compared with the differences to be detected.

**Field order:** the schema keeps reason before verdict, though Opus may write the verdict first (`--json-schema` doesn't enforce order). For this judge it doesn't matter, since it thinks before answering; the order stays for any other model used as judge later.

## 11. Haiku answers, Claude Code judges (confirmed for BioASQ, 2026-12-13)

Claude Code (Opus) as the answering model was considered: no per-question bill, but about 20,000 calls for five full runs would hit the plan's usage limits. The deciding reason: Opus knows far more biomedicine, which raises the floor (memory only) towards the ceiling (right passages) and leaves retrievers little room to show a difference in the answer scores; it would also grade its own writing. Haiku stays (about $6 for floor, ceiling and three retrievers on all 4,012 dev questions; the right passages average 1,910 words per question, close to k = 10 at ~2,100).

## 12. Yes/no questions scored separately (2026-12-13)

706 dev questions (18%) have an expected answer starting with "Yes" or "No", and 531 of them (75%) are "Yes": always saying "Yes" gets 3 in 4 right without knowing anything. Not rebalanced by adding "No" questions (that would break decision 9: the 100 stand for the 4,012). Instead the verdicts are reported in two groups, yes/no (13 of the 100, 10 "Yes") and the rest (87), with always-"Yes" as a reference line and the number of times Haiku said "Yes".

## 13. The judge's verdicts, and completeness over length (2026-12-13)

Correctness is judged against the reference answer only; whether an answer came from the passages (grounding) is a separate question the judge can't see. **Correct:** says what the reference says; extra claims the reference doesn't mention are ignored (they can't be checked), unless they contradict it. **Partly:** right as far as it goes, but missing parts of the reference (e.g. some items of a list). **Wrong:** contradicts the reference or misses its point. **Declined:** "I don't have enough knowledge…" or "The passages do not contain information about…".

10% of reference answers are 79+ words (summaries, lists), longer than the 20–30-word guidance. Fixed in the answer prompt, not the judge: the answer has to be complete, and the judge can't call an incomplete answer correct because the model was asked to be short.

**Judge setup, 2026-12-14:** `claude -p` runs without `ANTHROPIC_API_KEY` in its environment (with it, print mode billed the API: the floor's 100 verdicts cost about $1.50 in credits) and with `--safe-mode` (no CLAUDE.md, memory, skills or hooks: the global CLAUDE.md's mentoring instructions have no place in a judge; 2,668 input tokens against 4,298). The earlier floor verdicts were judged without safe mode, so they aren't reused: the noise check runs 6 fresh passes over the fixed floor answers, all under the current setup.

**Judge noise, measured 2026-12-14** (6 passes over the fixed floor answers, each verdict a fresh `--safe-mode` session, 3 minutes a pass): 96 of 100 questions got the same verdict in all 6 passes; 6 of 600 verdicts (1.0%) differ from their question's most common verdict. Declined never moved (21 in every pass). The 4 unstable questions: 3 between partly and correct, 1 between partly and wrong. Between two single runs, about 1.4 verdicts in 100 are expected to differ from the judge alone (the sum over the 4 questions of the chance two passes disagree). Prediction before the run: declined and correct stable, flips mostly partly/wrong; correct moved too.

## 14. Floor and ceiling on the 100 (2026-12-14)

| | Yes/no (13): correct / partly / wrong / declined | Other (87) |
|---|---|---|
| Always "Yes" | 10 / – / 3 / – | – |
| Floor (memory only) | 7 / 2 / 0 / 4 | 44 / 18 / 8 / 17 |
| Ceiling (right passages) | 13 / 0 / 0 / 0 | 71 / 9 / 2 / 5 |

On the open questions the right passages add 27 correct answers, far above the judge's noise (about 1.4 verdicts in 100). No question correct in the floor got worse in the ceiling; 15 of the floor's 17 declines became correct. The ceiling still declined 5 questions despite having the right passages, 4 of them questions with a single right passage. Prediction (ceiling): hardly any partly, wrong or declined; 16 of 87 weren't correct.

**Judge noise with the current prompt, 2026-12-14** (after the "not reported" rule; 6 fresh passes): 94 of 100 questions unanimous; 10 of 600 verdicts (1.7%) flip; declined never moved (21 in every pass). Expected difference between two single runs: about 2.2 verdicts in 100 (sum over the 6 unstable questions of the chance two passes disagree). The 6 non-rule moves in the 5b re-judging (3 on the floor, 3 on the ceiling) fit that; two of them (1100, 2055) are among the unstable questions. The first check (old prompt, `judge_noise_v1.csv`) gave 1.0% and about 1.4 in 100.

**Floor and ceiling, re-judged with the current prompt:** other questions (87) 46 → 71 correct (+25); yes/no (13) 7 → 11 correct (2 partly). Question 107 moved from declined to correct, as the rule intended.

## 15. The keep rule rests on MRR@10, over all 4,012 dev questions (2026-12-14)

BM25, TF-IDF and embedding retrievers return the same ranking on every run, so MRR@10 has no run-to-run noise, unlike the judge (about 2.2 verdicts in 100). MRR needs no Haiku and no judge, so it costs nothing and is computed on all 4,012 dev questions (the test file stays unopened). The answer verdicts on the 100 are a check that better retrieval also gives better answers.

## 16. The keep rule (2026-12-14, written before any retriever's MRR was seen)

10 folds over the 4,012 dev questions, stratified by number of right passages (bins 1, 2–5, 6–20, 21+; seed 42; saved in `folds.csv`), so a few lucky questions can't carry a change. A change is kept only if its mean MRR@10 is at least 5% higher than the current retriever's (relative: 0.40 → 0.42) **and** it wins at least 9 of the 10 folds. The first retriever (BM25) becomes the current one. The answer verdicts on the 100 are reported, not part of the rule.

## 17. No chunking, for now (2026-12-14)

The passages are PubMed abstracts, already short: median 204 words, 91% at most 300, 2.7% over 380, 0.8% over 500, 46 over 1,000. Each passage stays one unit; MRR is scored on passage ids, which chunking would complicate. To revisit at semantic search: embedding models have an input limit (often 256 or 512 tokens), and text past it is cut off without an error.

## 18. BM25, simple tokenization: the current retriever (2026-12-15)

Mean MRR@10 **0.820** over the 4,012 dev questions; a right passage in the top 10 for 93.0%, first for 75.6%. By number of right passages: 1 → 0.671, 2–5 → 0.785, 6–20 → 0.881, 21+ → 0.950 (prediction: 21+ highest, 1 lowest, by chance of a right one landing in the top 10: right). Folds 0.795–0.842. Under the keep rule the next retriever needs a mean of at least 0.861 and 9 of 10 folds.

## 19. Questions whose right passages are only author lists are left out (2026-12-15)

731 passages (1.8% of the corpus) hold only the authors' affiliations ("Author information: (1) Department of …"), no abstract text. For 100 dev questions every right passage is such a list, so no retriever that matches on content can find them, and Haiku couldn't answer from them either (the one such question among the 100 was declined at the ceiling). Found while reading BM25's misses, but the reason for leaving them out is the data, not the score: they would score 0 for every retriever, so they can't separate retrievers and only lower every mean. The evaluation set is now **3,912 dev questions**; `folds.csv` (made from all 4,012) is unchanged, and the 100 are simply not scored. The author-list passages stay in the corpus. The keep rule itself is unchanged.

**BM25 (simple) on the 3,912:** MRR@10 **0.841**; top 10: 95.3%, first: 77.6%; bins 1 / 2–5 / 6–20 / 21+: 0.758 / 0.788 / 0.881 / 0.950; folds 0.820–0.857. The next retriever needs at least 0.883 and 9 of 10 folds.

## 20. BM25 with hyphen-preserving tokens: rejected (2026-12-15)

Simple tokens plus every run of hyphen-joined parts with and without hyphens ("anti-IL-17A" → also "il-17a", "il17a", …). Mean MRR@10 0.841 → 0.836 (−0.6%), 3 of 10 folds won: rejected under the keep rule (needs +5% and 9 folds). Every bin went down a little (21+: 0.950 → 0.939). BM25 in worker processes (`bm25_search.py`): 1.5 minutes for the 4,012 questions.

## 21. Semantic search model: MedCPT (2026-12-15)

NCBI's MedCPT, a query encoder and an article encoder trained on 255M query–article pairs from PubMed's search logs: the same task as this benchmark (find PubMed abstracts for a question). Chosen over NeuML's pubmedbert-base-embeddings (one general embedding model). Public domain; ~110M parameters each; torch 2.15 (CUDA 13.2) and transformers 5.23 added to the venv.

**Input limits, in MedCPT's own tokens** (biomedical words split into pieces: "secukinumab" → sec, ##uki, ##n, ##umab; 1.34 tokens per word): passages median 277, 90% at most 422, **1,623 (4.0%) over the article encoder's 512**; questions median 13, max 44, none over the query encoder's 64.

**Long passages are split, not cut (2026-12-15):** cutting the 1,623 passages over 512 tokens would drop their ends (often results and conclusions), which can't be verified as unneeded. Such passages are split into pieces of at most 512 tokens with a 20% overlap (about 100 tokens), so a sentence on a boundary is whole in at least one piece; each piece is embedded and the passage gets the highest similarity among its pieces. The other 96% stay one piece.

## 22. MedCPT alone: rejected (2026-12-15)

Mean MRR@10 0.841 (BM25) → **0.783** (−6.9%), 0 of 10 folds won: rejected. Right passage in the top 10: 94.1% (BM25 95.3%); first: 69.7% (BM25 77.6%). Lower in every bin (1: 0.758 → 0.646; 21+: 0.950 → 0.881). Embedding the 40,181 passages (42,323 pieces) took 4.1 minutes on the GPU. Fits the reasoning before the run: BioASQ questions name specific terms that appear word for word in the right passages, where exact matching is strong.

**But the two miss different questions:** MedCPT finds 113 that BM25 misses (BM25 finds 163 that MedCPT misses; 69 both miss), and ranks the right passage higher on 517 questions (BM25 on 848). Taking the better of the two for each question would give 0.909, above the 0.883 the keep rule needs: an upper bound for combining them (plan step 11), not a result.

## 23. Hybrid: RRF with its defaults, 100 deep (2026-12-15)

BM25 and MedCPT fused by reciprocal rank fusion: each passage gets 1 / (60 + rank) from each list, summed; the top 10 by the sum. RRF over relative score fusion because it uses ranks only, so BM25's unbounded scores and MedCPT's dot products need no rescaling, and with its defaults (k = 60, equal weights) nothing is tuned on the evaluation questions: tuning k or a weight on the same 3,912 questions the keep rule judges would favour the winner by luck. Each retriever ranks 100 deep, since a right passage at rank 15 in one list can't rise if only the top 10 is fused.

## 24. Hybrid (RRF, defaults, 100 deep): rejected (2026-12-15)

Mean MRR@10 0.841 → **0.864** (+2.7%), 9 of 10 folds won: passes the fold condition, fails the +5% gain, so rejected; BM25 (simple) stays the current retriever. Higher in every bin (1: 0.758 → 0.783; 2–5: 0.788 → 0.825); right passage in the top 10 96.9% (BM25 95.3%), first 80.0% (77.6%). Prediction before the run: no, equal weights can't tell which retriever to trust per question: right. The gain is consistent across folds but smaller than the rule asks; the threshold stays as written (changing it now would be decided by this result).

## 25. Reranking: the RRF hybrid's top 50, with MedCPT's cross-encoder (2026-12-15)

The cross-encoder reads question and passage together (one score per pair), so it only re-sorts a shortlist. Shortlist: the RRF hybrid's top 50 (chosen by the user): it holds a right passage for 99.2% of questions, against 98.2% for BM25's top 50 (top 10: 96.9% and 95.3%). Pairs are `[CLS] question [SEP] passage [SEP]` within 512 tokens: passages split into 445-token pieces with a 20% overlap, a passage scoring as its best piece. No tuning.

**Result (2026-12-15): rejected by a hair.** Mean MRR@10 0.840999 → **0.882955**, a gain of **+4.989%** against the +5% needed (0.883049); 10 of 10 folds won. Short by 0.000093 in mean MRR, i.e. 0.36 reciprocal-rank points summed over 3,912 questions (one question moving from rank 2 to rank 1 adds 0.5). The printout rounded the gain to "+5.0%" next to REJECT; it now shows two decimals. Up in bins 1 (0.758 → 0.846), 2–5 and 6–20, down in 21+ (0.950 → 0.929); right passage in the top 10 98.1%, first 82.2%. 21.7 minutes on the GPU (estimated 10 from a 40-question test). BM25 (simple) stays the current retriever under the rule as written.

## 26. The keep rule changed: 10% of the remaining gap (2026-12-15, after seeing results)

The first rule's gain bar (+5% relative, decision 16) was a number given without a reason. Reason for the change, independent of the scores: a relative gain gets harder near the top of the scale (at 0.85, +5% asks three times what closing 10% of the gap asks), so the bar is now a share of the remaining gap to a perfect 1.0: **new mean ≥ current + 0.10 × (1 − current)**, plus at least 9 of 10 folds won (unchanged). 10% is the figure written in concepts.md ("Setting the minimum gain") before the reranker had run, not chosen from the scores (anything up to about 26% would have let the reranker through). Like the judge fix (decision 7), the change is re-applied to every comparison in order. Made after two results (hybrid +2.7%, reranker +4.989%), so the dev numbers are partly shaped by it; the test set (plan step 12) is the honest check.

**Re-applied in order:**

| Change | Against | Mean MRR@10 | Gap closed | Folds won | Decision |
|---|---|---|---|---|---|
| BM25, hyphen tokens | BM25 0.841 | 0.836 | −3.4% | 3 | reject |
| MedCPT | BM25 0.841 | 0.783 | −36.5% | 0 | reject |
| RRF hybrid | BM25 0.841 | 0.864 | 14.4% | 9 | **keep** |
| Rerank hybrid's top 50 | hybrid 0.864 | 0.883 | 14.0% | **8** (lost folds 1 and 2) | reject |

The **RRF hybrid is now the current retriever** (0.864). The reranker clears the gap bar against the hybrid but wins only 8 of 10 folds: under the new rule it fails on consistency instead of size.

## 27. The answer check with the current retriever (2026-12-16)

Same 100 questions, answer prompt and judge; Haiku given the RRF hybrid's top 10 (`output/hybrid_answers.csv`, 3.6 minutes, $0.065):

| | Other (87): correct / partly / wrong / declined | Yes/no (13) |
|---|---|---|
| Floor (memory only) | 46 / 17 / 7 / 17 | 7 / 2 / 0 / 4 |
| **Hybrid top 10** | **67 / 15 / 1 / 4** | 9 / 3 / 0 / 1 |
| Ceiling (right passages) | 71 / 10 / 2 / 4 | 11 / 2 / 0 / 0 |

On the open questions the hybrid recovers 21 of the 25 correct answers between floor and ceiling (84%); the remaining 4 are about twice the judge's noise between two runs (~2.2 in 100). Prediction: closer to the ceiling, since about 97% of questions get a right passage in the top 10: right.

**The ceiling's own misses come from the answer step, not retrieval:** with a reference of at most 15 words the ceiling is correct for 30 of 31; the 12 "partly" verdicts are nearly all long multi-point references (lists, summaries over 30 words), where Haiku's 20–30-word guidance wins over completeness. A better answer prompt, not a better retriever, would raise the ceiling.

## 28. Decision 19 extended to name-list passages (2026-12-16)

A second kind of empty passage: lists of names with no text, "Collaborators: Huissoon A, Furnell A, …" (67) and author lists like "Hillier LW(1), Graves TA, …" (8). Found through question 3049, whose only right passage is one. Detected in `data_checks.py`: more than half of the comma-separated items look like "Surname AB" and there is no run of ordinary prose (two name-list passages that also held an abstract or a reference list are not counted). With the 731 author-information passages: 806 empty passages. 9 more questions have only empty right passages (none found in the top 10 by BM25 or the hybrid), so the same reason applies: **3,903 evaluated dev questions** (109 left out), and 98 of the 100 in the answer check (3049 and 4603 left out). `folds.csv` and the passages are unchanged.

**Recomputed from the saved rankings; every keep-rule decision is unchanged:** BM25 0.843 (top 10 95.6%, first 77.7%); hyphen 0.838, reject; MedCPT 0.785, reject; **RRF hybrid 0.866, 14.6% of the gap, 9 of 10 folds: keep (current)**; reranker 0.885 against the hybrid, 14.2% of the gap but 8 of 10 folds: reject.

**Answer check on the 98** (other questions now 85): floor 46 / 17 / 6 / 16 (correct / partly / wrong / declined), hybrid 67 / 15 / 1 / 2, ceiling 71 / 10 / 2 / 2; yes/no (13) unchanged: 7, 9, 11 correct.

## 29. References that don't answer their question: left in, noted (2026-12-16)

Three of the 98 answer-check questions have a reference that doesn't answer the question: 3399 (asks whether CXorf21 escapes X-inactivation; the reference is about verbal cognition), 1100 (asks for examples of transporters; the reference is about the pumps' evolutionary origin), 1918 (the reference says "insulin sensitising"; the right passages describe metformin blocking glucagon). Left in: MRR never uses the reference answers, so no retriever comparison is affected; in the answer check no run can match such a reference, so they lower the floor, hybrid and ceiling alike and cancel in the comparisons between runs. Leaving them out would rest on a judgement about each reference, unlike the empty passages (decision 28), which are detected mechanically. They are part of the ceiling's misses: of its 16 on the 98, about 3 from references, 13 from the answer prompt.

## 30. Answer prompt v2: length by question type, decline only when nothing is relevant (2026-12-16)

Changes (to-do items 1 and 2): answers short (about 2 sentences) only when the question asks for a number, name, result or yes/no, otherwise completeness over length; partial information in the passages is used, and the decline phrase only when they hold nothing relevant. Revised from the misses on the same 98 questions, so any gain is partly fitted to them. First-prompt results kept in `output/answer_prompt_v1/`.

| On the 98 | Floor v1 → v2 | Ceiling v1 → v2 |
|---|---|---|
| Correct | 53 → 54 | 82 → 83 |
| Partly | 19 → 15 | 12 → 12 |
| Wrong | 6 → 5 | 2 → 1 |
| Declined | 20 → 24 | 2 → 2 |

- **Ceiling: prediction (partly → correct) didn't hold.** Only 2 of the 12 "partly" became correct (2 others became partly); +1 is within the judge's noise. The length rule worked (on those 12, answers went from a median of 44 to 95 words), but length wasn't the cause.
- **Question 229 shows the cause:** the reference is a pasted abstract fragment that names VGLUT1, which appears in one of the 18 right passages only as a protein a cochlea study measured; Haiku listed the EAAT1–5 family from a passage saying "five glutamate transporters, EAAT1-5, are present in the human brain", arguably better than the reference, and was judged partly as the judge's rule says (the reference is the truth). The judge rule stays: a lenient judge would bring its own knowledge back; such verdicts are reference noise, like decision 29, and cancel between runs.
- **250 still declined** ("do not contain information about a biomarker widely used …" while naming CD99): the new decline rule didn't change Haiku's reading of "widely used".
- **Floor:** roughly unchanged; 6 correct → declined and 4 declined → correct, Haiku's own run-to-run variation (declines also moved by 5 when the floor was re-run with an unchanged prompt).

**Hybrid top 10, v1 → v2 (98):** correct 76 → 75, partly 18 → 18, wrong 1 → 2, declined 3 → 3; 4 questions moved. 2941 (the over-literal decline, "not … in a clinical sense") is now correct; 3323 still declined (a real retrieval miss: no right passage in the top 10). Answers longer (median 40 → 58 words).

**Overall:** floor +1, ceiling +1, hybrid −1 correct, all within the judge's noise (~2 in 100 between two runs). Prompt v2 fixed one of the two over-literal declines (2941, not 250) and made answers longer, without a measurable change in the verdicts.

**Kept: prompt v2** (user's choice; the answer check has no keep rule). Same accuracy within noise, fixes one over-literal decline (2941), and answers list and summary questions more completely, which a reader of this system would want even where the references can't reward it.

## 31. The test set (plan step 12): what is scored, and the expected results (written 2026-12-16, before the test set is run)

Decided before any test result: the test file's 707 questions, less the 21 whose right passages are all empty (decision 28), so **686**. Scored once: (1) **MRR@10 of the RRF hybrid** (the final retriever) and of **BM25** (the first retriever, as a reference for whether the hybrid's dev gain holds); (2) an **answer check on all 686**: Haiku answers from the hybrid's top 10 with answer prompt v2, judged by Claude Code with the current judge prompt (all rather than a sample of 100: ±1.6 points instead of ±4.2 on the share correct). No floor or ceiling on the test (nothing is chosen there). Cost: about $0.47 of Haiku, plus about 686 judge calls of plan usage.

**Expected (the user's prediction):** MRR@10 hybrid **0.83**, BM25 **0.81** (dev: 0.866 and 0.843, after six comparisons and a rule change); share of correct answers **71%** (dev hybrid: 75 of 98).

**Result (2026-12-16, `04_test.ipynb`, scored once):**

| | Test (95% interval) | Expected | Dev |
|---|---|---|---|
| MRR@10, RRF hybrid | **0.876** (0.856–0.896) | 0.83 | 0.866 |
| MRR@10, BM25 | **0.860** (0.838–0.882) | 0.81 | 0.843 |
| Answers correct | **77.6%** (74.3–80.5%) | 71% | 76.5% (75 of 98) |

- Top 10 found a right passage for 96.9% of questions (hybrid) and 94.3% (BM25); first place 82.2% and 81.2%.
- Answer check, 686 judged, 0 failed: other 404 correct / 91 partly / 14 wrong / 31 declined of 540 (74.8%); yes/no 128 / 5 / 5 / 8 of 146 (87.7%).
- **Reading:** every result beat the expectation, with no interval reaching it, and matches dev. So the choices made on dev **weren't fitted to dev**: they carry over to new questions. Whether they were the *best* choices comes from the dev comparisons under the keep rule, not from the test; the one comparison the test repeats agrees (hybrid over BM25 by 0.016, dev 0.023).
- **Cost:** Haiku $0.47 for the 686 answers (API). The judge on the plan: per call about 2,636 cache-read tokens (Claude Code's prompt, the judge prompt, the schema; identical every call), ~924 cache-write (the question and answers, written to the 1-hour cache and never read back), 278 output (52 thinking); $0.0135 notional at Opus 5.5 prices, 55% of it the cache write. One batch of 100 = $1.36 notional ≈ 11% of a 5-hour session (measured once). The first 400 rows have no token counts (tracking added after them).

## 32. The rule for choosing an index setting (vector databases, step V2; written 2026-12-19, before any approximate index was run)

**The rule (the user's):** a setting **passes** if the hybrid's MRR@10 on the 3,903 dev questions, with MedCPT's top 100 taken from the index, is at least the hybrid's MRR@10 with the exact lists **minus 0.0005**. Of the settings that pass, the **fastest** is chosen. If none passes, exact search stays.

**Why:** the limit is on the hybrid's MRR@10 because that is what reaches the answering model (its top 10); recall@100 against exact search is recorded to see where the losses happen, not to decide. The tolerance is small (about 4 questions in 3,903 whose right passage slips from rank 1 to rank 2) because exact search is already fast here (0.09 ms per question on the CPU, V1), so speed buys little, and the answers have to be precise. MRR has no run-to-run noise, so no folds or repeats are needed.

## 33. HNSW rejected: exact search stays (vector databases, step V3; 2026-12-20)

FAISS `IndexHNSWFlat` (32 links per piece, build list 40; built in 2.4 s, 4 layers), candidate list swept 300, 400, 600, 1,000, 2,000, every search asking for 300 pieces. On the 3,903 dev questions, against exact search (`IndexFlatIP`):

| efSearch | Recall@100 | ms per question | MRR@10 MedCPT | MRR@10 hybrid | Hybrid worse / better | Passes (≥ 0.8654) |
|---|---|---|---|---|---|---|
| exact | 1.0000 | 0.14 | 0.7848 | 0.8659 | – | ✅ |
| 300 | 0.9809 | 0.45 | 0.7818 | 0.8643 | 10 / 3 | ❌ |
| 400 | 0.9876 | 0.56 | 0.7826 | 0.8650 | 6 / 3 | ❌ |
| 600 | 0.9935 | 0.75 | 0.7831 | 0.8649 | 5 / 0 | ❌ |
| 1,000 | 0.9973 | 1.10 | 0.7838 | 0.8652 | 3 / 0 | ❌ |
| 2,000 | 0.9994 | 1.77 | 0.7846 | 0.8659 | 0 / 0 | ✅ |

**Decision (rule of decision 32):** only 2,000 passes, and it is 13 times slower than exact, so exact search stays. The user's prediction (the list of 300 fails) was right.

**Why slower with fewer comparisons:** HNSW computed 4,608 (list 300) to 16,885 (list 2,000) distances per question against exact's 42,323, yet took 3 to 13 times as long. Exact search is one matrix multiplication over all questions: vectors read in order, each loaded piece reused across many questions, vectorised by BLAS. HNSW handles one question at a time, jumping to scattered vectors and updating its lists between jumps, so the CPU mostly waits for memory. An index pays off only when the comparisons it skips outweigh that overhead: exact search grows with N, HNSW roughly with log N, so at millions of vectors HNSW wins; at 42,323 it doesn't.

**Misses go both ways:** at 300, 10 questions got a worse hybrid MRR and 3 a better one (a missed passage that had ranked above the right one moves it up), so a net change can hide swaps.

## 34. IVF rejected: exact search stays (vector databases, step V4; 2026-12-20)

FAISS `IndexIVFFlat`: k-means on the pieces into 256 clusters (built in 0.4 s; pieces per cluster median 157, from 3 to 507), the number of clusters searched (`nprobe`) swept 1 to 64. On the 3,903 dev questions, against exact search (0.11 ms per question in this run):

| nprobe | Recall@100 | ms per question | MRR@10 MedCPT | MRR@10 hybrid | Hybrid worse / better | Passes (≥ 0.8654) |
|---|---|---|---|---|---|---|
| 1 | 0.352 | 0.02 | 0.544 | 0.697 | 1,087 / 191 | ❌ |
| 2 | 0.489 | 0.03 | 0.631 | 0.749 | 770 / 186 | ❌ |
| 4 | 0.616 | 0.05 | 0.691 | 0.788 | 520 / 139 | ❌ |
| 8 | 0.730 | 0.12 | 0.730 | 0.825 | 297 / 118 | ❌ |
| 16 | 0.832 | 0.20 | 0.758 | 0.849 | 157 / 88 | ❌ |
| 32 | 0.911 | 0.40 | 0.773 | 0.860 | 70 / 53 | ❌ |
| 64 | 0.965 | 0.80 | 0.781 | 0.864 | 23 / 24 | ❌ |

**Decision (rule of decision 32):** no setting passes; the only ones faster than exact (nprobe ≤ 4) lose 0.08 to 0.17 of hybrid MRR. Exact search stays. The user's prediction (no setting both passes and beats exact) was right.

**Why it misses so much:** a question's 100 nearest pieces are spread over several clusters; k-means borders don't follow any one question's neighbourhood, so the nearest cluster alone holds about a third of them (recall 0.35), and with few clusters searched many questions get fewer than 100 passages at all. Recall nears 1 only when a large share of the clusters is scanned, and by then (64 of 256) it is 8 times slower than exact search. HNSW (decision 33) lost much less at the same recall cost in time.

## 35. pgvector: the index beats the database's own exact search, but exact FAISS stays (vector databases, step V5; 2026-12-21)

Postgres 17 with pgvector 1.0.0 in Docker (`pgvector/compose.yml`, local only, no password). Table `pieces` (`row`, `passage_id`, `embedding vector(768)`), 42,323 rows loaded by binary COPY in 0.7 s; HNSW index on inner product with pgvector's defaults (16 links, build list 64) built in 17.1 s. One query per question (`ORDER BY embedding <#> question LIMIT 300`); Postgres's exact search is the same query with index scans off (a full scan and sort). Its results matched FAISS's exact lists for 4,010 of 4,012 questions (2 rank-100 rounding ties; hybrid unchanged on every question). On the 3,903 dev questions:

| ef_search | Recall@100 | ms per question | MRR@10 MedCPT | MRR@10 hybrid | Hybrid worse / better | Passes (≥ 0.8654) |
|---|---|---|---|---|---|---|
| FAISS exact | 1.0000 | 0.09 | 0.7848 | 0.8659 | – | ✅ |
| Postgres exact | 1.0000 | 89.1 | 0.7848 | 0.8659 | 0 / 0 | ✅ |
| 300 | 0.9747 | 6.4 | 0.7802 | 0.8639 | 17 / 6 | ❌ |
| 400 | 0.9831 | 7.4 | 0.7813 | 0.8643 | 15 / 4 | ❌ |
| 600 | 0.9908 | 9.4 | 0.7827 | 0.8652 | 6 / 1 | ❌ |
| 1,000 | 0.9962 | 12.9 | 0.7839 | 0.8653 | 4 / 0 | ❌ |

**The user's prediction was right, for the right reason:** inside Postgres the index is 7 to 14 times faster than Postgres's own exact search, because there exact search is also one question at a time (every row read, then sorted, with no batched multiplication), so skipping most rows wins; in FAISS, exact search was a batched matrix multiplication and the index lost (decision 33).

**Decision (rule of decision 32):** no setting passes (best 0.8653 at 1,000, pgvector's maximum), and every one is slower than FAISS's exact search, so exact FAISS search stays. With half FAISS's links (16 vs 32), pgvector's graph kept less at the same list size (recall 0.975 vs 0.981 at 300).

**What the database adds** is not speed here but storage: the vectors and their passage ids in one table that survives restarts, takes inserts and deletes, and any client can query, with filters on other columns in the same SQL.
