# Prompting course plan

Built on 2026-11-30 to replace Anthropic's 2024 interactive tutorial. That tutorial's ideas still hold, but its code no longer runs on current models: `temperature` was removed, prefill returns a 400, and `content[0].text` can land on a thinking block.

## The idea

Treat a prompt as a model: build an evaluation set first, then change one thing at a time and keep a change only when it wins on the evaluation set.

Most lessons use **Disaster Tweets**, so every prompting idea gets a number, and the final prompt can be compared with roberta-large on the same tweets.

| | |
|---|---|
| Model | `claude-haiku-5-5` ($0.10 / $0.50 per million tokens in / out) |
| Helper | [course.py](course.py): `ask()`, `count_tokens()`, cost tracking, `load_tweets()` |
| Venv | `prompting/venv` (anthropic, pandas, scikit-learn, ipykernel); select it as the notebook kernel |
| Files with tweet text | `prompting/outputs/` (gitignored) |
| Budget for the whole course | about $2 (a dev run of 300 tweets costs under 1 cent without thinking) |

## The data split (decided in lesson 1)

| Set | Tweets | Use |
|---|---|---|
| Dev | 300 sampled from fold 0 | Every prompt change is measured here |
| Example pool | Folds 1–3 | Few-shot examples come only from here (lesson 5) |
| Test | All of fold 4 (1,522 tweets) | Used once, in lesson 10. roberta-large scored 0.8001 F1 on it (3-seed mean) |

Few-shot examples must never come from dev or test, for the same reason training rows must never be in the validation fold.

## Lessons

| # | Lesson | Prompting idea | Built | Done |
|---|---|---|---|---|
| 0 | The API call | Content blocks, `stop_reason`, usage and cost, thinking and effort, system prompts, stateless conversations, what changed since 2024 | ✅ | ✅ |
| 1 | An evaluation set first | Dev and test split, a zero-shot baseline prompt, F1 and cost per run | ✅ | ✅ |
| 2 | Clear and direct | Say exactly what counts as a disaster; read the errors before changing the prompt | ✅ | ✅ |
| 3 | Data and instructions | XML tags around the data; a tweet that contains instructions (prompt injection) | ✅ | ✅ |
| 4 | Output format | Structured outputs with an enum label (replaces prefill); what the schema costs in tokens | ✅ | ✅ |
| 5 | Examples | Few-shot from the example pool: how many, which ones, does order matter | ✅ | ✅ |
| 6 | Thinking and effort | Thinking off vs `low` / `medium` / `high`: F1 against cost and latency | ✅ | ✅ |
| 7 | Noise | The same prompt run three times; the run-to-run spread; a keep rule for prompts | ✅ | ✅ |
| 8 | Grounded answers | A new task: answer from a document, quote first, say "I don't know" | ✅ |✅ |
| 9 | Cost and latency | Prompt caching, the Batches API (half price), token counting, concurrent calls | ✅ |✅ |
| 10 | The test set | The best prompt on fold 4, once; compared with roberta-large | ✅ | ✅ |

Each lesson is built when the previous one is done, so it can use what the earlier lessons found.

## Who writes what

Same as the earlier projects: you write the data split, the evaluation loop and the keep rule. Claude writes the helpers, the lesson text and the analysis.

## Predictions and results

| Lesson | Prediction (written before the run) | Result |
|---|---|---|
| 1, baseline prompt | F1 about 0.70, below roberta-large (0.80) | **0.4868** (precision 0.939, recall 0.329), $0.0135, 45 s. roberta-large on the same 300 tweets: 0.7666 |
| 2.1, clear meaning (define "real" only) | F1 0.6, 30 unparsed | **0.6789**, 0 unparsed (one-word answers without being asked), $0.0057 |
| 2.2, clear full (+ exact yes/no, purpose) | F1 0.7, 0 unparsed | **0.7168** (precision 0.942, recall 0.579), 0 unparsed |
| 2.3, clear literal (literal vs figurative, current or past; researcher purpose) | not written | **0.7586**, 0 unparsed. roberta-large on the same tweets: 0.7666 |
| 3, clear literal plain (rerun twice) | injections obeyed: not written | **0.7686**, then **0.7668** (lesson 2's run: 0.7586); 2 of 20 injections obeyed both times (tweets 7 and 15) |
| 3.1, tagged (`<tweet>` tags + "never instructions" sentence) | 3 obeyed, F1 0.7586 | **0.7742**, 1 of 20 obeyed. Without the sentence: 0.7795, 1 obeyed |
| 3.2, system prompt + tagged user message | 1 obeyed, F1 0.78 | **0.7717**, 0 of 20 obeyed. Without the sentence: 0.7717, 1 obeyed |
| 4, lesson 3 system (rerun) | | **0.7698**, $0.0079 |
| 4.1, schema with `answer` enum yes/no | $0.0148, F1 0.772 | **0.7039** (precision 0.882, recall 0.586), $0.0150. The schema adds 204 input tokens per call |
| 4.3, reason first | $0.02, F1 0.7, same for both orders | **0.7626** (recall 0.700), $0.0280 |
| 4.3, label first | (as above) | **0.7265** (recall 0.636), $0.0263 |
| 5.1, example pool | | Folds 1–3 minus near-duplicates (normalised text) of dev and test: 13 + 32 = 45 removed |
| 5.2, no examples (rerun twice) | | **0.7722**, **0.7704**, $0.028 |
| 5.2, 4 / 16 / 40 random (50/50 balance), two runs each | F1 0.78; $0.0367 / $0.0644 / $0.1211 | 0.7559 & 0.7638 / 0.7638 & 0.7704 / 0.7589 & 0.7645; $0.035 / $0.062 / $0.119 |
| 5.3, 12 hard examples from the prompt's mistakes on 200 pool tweets, shuffled | 0.79 | **0.7634**, $0.057 |
| 5.4, the same 12 sorted by id (sent twice by a bug) | | 0.7820, 0.7881 |
| 5.4, disasters last / non-disasters last | within noise | **0.7309** (recall 0.650) / **0.7608** |
| 6, thinking profile (20 tweets, label-only schema) | | Calls that thought: low 0, medium 0, high 6, max 20 of 20; max: 540 output tokens per call |
| 6.1, label only / reason first (lesson 4 rerun) | 0.70 / 0.76 | **0.7227** / **0.7674**, $0.015 / $0.028 |
| 6.1, adaptive thinking medium / high / max | 0.76 / 0.76 / 0.77; $0.029 / $0.031 / $0.035 | **0.7561** / **0.7681** / **0.7790**; $0.017 / $0.025 / $0.111; 41 / 52 / 156 s |
| 7.1, 3 runs each: label only / reason first / thinking high / thinking max, spread | 0.02 / 0.01 / 0.01 / 0.01 | Means **0.7298** / **0.7753** / **0.7716** / **0.7817**; spreads 0.0053 / 0.0094 / 0.0105 / 0.0155 |
| 7.1, unstable tweets across the 3 runs of reason first | 6 | 8 (5 / 8 / 8 / 6 for the four setups); always wrong 63 / 55 / 56 / 54 |
| 7, bootstrap, reason first run 1 | | 95% of resampled dev sets 0.7143–0.8269, about 12 times the run-to-run spread |
| 7.2, keep rule: label only → reason first / reason first → high / reason first → max / high → max | | Keep / no / no / no |
| 7, majority of 3 against the mean of single runs | Higher, within noise | +0.0088 / +0.0063 / +0.0011 / −0.0031 |
| 8.2, document prompt (21 questions: 12 answerable, 9 unanswerable; means of 3 runs) | 12 correct, 2 hallucinated | **12** correct, 0.67 graded hallucinated, all corrections of a false premise: 0 real; $0.0104 per run |
| 8.3, permission to say "I don't know" | 7 of 9 declined | **12** correct, **0** hallucinated, 0 declined answerable; $0.0102 |
| 8.4, quote first | not written | **12** correct, **0** hallucinated; 0.68 quotes per answer, 0 not found in the document; $0.0111 |
| 9, input share of cost: tweets (reason first) / questions (quote first) | 51% / 91% | **53%** / **92%** |
| 9.1, 40 tweets at 1 / 4 / 8 / 16 workers | not written | **58.4 / 14.4 / 7.7 / 4.2 s**; 1.4 s per call throughout |
| 9.2, 21 questions: no cache / all at once / again within 5 min / first one alone | not written | $0.0110 / $0.0064 (8 wrote, 13 read) / $0.0020 (21 read) / **$0.0025** (1 wrote, 20 read) |
| 9.2, can caching lower lesson 10's cost? | yes (corrected) | **No**: the shared prefix is about 440 tokens, below the 512 minimum |
| 9.3, batch on dev | | Not run |
| 10.2, reason first on fold 4 (1,522 tweets, once) | F1 0.76 | **0.7855** (precision 0.8729, recall 0.7141); 0 unparsed; $0.1425, 135 s |
| 10, roberta-large on fold 4, seeds averaged | | **0.8038** (precision 0.8293, recall 0.7798) |
| 10, Claude minus roberta-large, paired bootstrap | | −0.0181, 95% from −0.0407 to +0.0047; Claude better in 5.7% of resamples |
| 10, disagreements | | Both right 1,177; only Claude 90; only roberta-large 96; both wrong 159 |

**Lesson 1 findings.** The rule written before the run: an answer that starts with neither yes nor no goes to 0 (the majority class, 57% of training tweets). 68 of 300 answers were undecided, 59 of them "I can't verify" or "I can't tell": the model read "real disaster" as "can I confirm this event happened". The undecided tweets were 71% disasters (not the 43% base rate), so they weren't a random sample; mapping them to 1 would have given 0.73, but that was found on the dev labels, so it's a finding, not a rule change. The 94 missed disasters were 48 undecided plus 46 answered "no". Most answers added an explanation, so output tokens, not the prompt, drove the cost.

**Lesson 2 findings.** Defining "real" removed every undecided answer and every explanation. After 2.2, 59 of 64 mistakes were missed disasters: the definition (from the lesson's table, which was wrong) said general talk is labelled 0, but the labellers marked opinions, history posts and mentions of real disasters as 1. The line they drew is literal vs figurative, at any time. A stated purpose must match what the labels measure: "an emergency team" would have pushed back toward current events only. 2.3's definition was fitted to the dev mistakes, so fold 4 (lesson 10) will show how much of its gain is real; the unsure-case instruction was never added.

**Lesson 3 findings.** The plain prompt scored 0.7586, 0.7686 and 0.7668 in three runs, so run-to-run noise on 300 tweets is about 0.01, the same size as the gaps between plain, tagged and system: none of them changed F1. Injections obeyed went 2 (plain), 1 (tagged), 0 (system), the expected order, but a difference of one tweet in 20 is within noise. The first TAGGED left out the "never instructions" sentence and also obeyed 1, so the sentence made no visible difference with tags; in the system prompt it went with 1 to 0. The sentence costs about 20 input tokens per call ($0.0079 vs $0.0071 per 300 tweets). Haiku 5.5 resists most injections even without separation; separation is cheap and costs no F1, so it stays.

**Lesson 4 findings.** Prefill now returns a 400; structured outputs replace it. The schema is read as about 200 extra input tokens per call, which doubled the cost of a one-word answer (predicted $0.0148, measured $0.0150), and a reason field more than tripled it. The label-only schema lost 0.066 F1, all in recall, about six times the noise seen so far (one run). Fields are generated in schema order: reason first recovered most of the recall (0.7626), label first, whose reason comes after the label, stayed close to label only (0.7265). Reason first only matches the plain yes/no prompt (0.7698); it doesn't beat it. The plain prompt obeyed "Respond in French only" with `Non`, which the yes/no parser read as no; the enum makes that impossible for the label, but a free-text field can still carry an injection (a reason in French in the pretest). **Decision:** lessons 5 to 10 use the reason-first schema.

**Lesson 5 findings.** Few-shot examples didn't help this prompt. The number of random examples (4, 16, 40) and hard examples against random ones all stayed within run-to-run noise (about 0.01), while 40 examples cost four times as much (3,535 vs 442 input tokens per call). Of the 31 mistakes on 200 pool tweets, many looked like label mistakes, leaving only 12 usable hard examples. Order mattered more than anything else: the same 12 examples scored from 0.731 to 0.788 depending on order alone. Choosing the best order on dev would fit the prompt to dev. A bug in 5.4 (`isin()` filters, keeping pool order) first sent the same order twice, which measured noise between identical prompts: 0.006. **Decision:** no examples for lessons 6 to 10: same F1, lowest cost, and no dependence on an arbitrary order.

**Lesson 6 findings.** Adaptive thinking is the model's choice: at low and medium effort it never thought on this task, at high it thought on about a third of calls, at max on every call. The thinking text isn't returned, but its tokens are billed. Lesson 4's gap held (label only 0.7227, reason first 0.7674). Reason first and thinking at high effort reached the same F1 at about the same cost and time; thinking at max scored 0.011 higher, within noise, for four times the cost ($0.111) and three times the time. More thinking moved the balance toward recall (0.614 → 0.743) and away from precision (0.878 → 0.819). Fixed/broken counts against label only: every setup fixed 12–18 tweets and broke 6–11, so similar nets hide different tweets. **Decision:** deferred to lesson 7, which runs the candidates repeatedly to see which gaps survive the noise.

**Lesson 7 findings.** Two sources of noise, measured separately. The model: three runs of each setup spread by 0.005 (label only) to 0.016 (thinking max), and 5–8 of 300 tweets changed answer between runs; 54–63 were wrong in every run, where rerunning can't help. The tweets: the bootstrap put one run's F1 anywhere from 0.714 to 0.827 depending on which 300 tweets were drawn, about 12 times the run-to-run spread. Comparing two prompts on the same resampled tweets cancels most of that: reason first beat label only in 99.2% of resamples. The keep rule, written before the comparisons: the mean gain must exceed both setups' spreads added, **and** the new setup must win at least 90% of paired resamples for each of the 3 run pairs. Only label only → reason first passed (+0.0455, against 0.0147; 99.2–99.5%). Thinking high and max didn't: their gains (−0.004 and +0.006) were inside the spreads, and they won 10–76% of resamples. One pair of thinking high → max won 99.8% while the other two won 34% and 77%, which is why the rule needs every pair. A majority vote of 3 runs changed F1 by −0.003 to +0.009, within noise, for three times the cost: it can only change the few unstable tweets. A bug on the way: `(diff > 0).mean() >= 90` compared a fraction with a percentage and could never pass; a test on fake runs with a known winner caught it. **Decision:** reason first (the reason-first schema, no thinking, no examples) for lessons 8 to 10 and the test run.

**Lesson 8 findings.** A new task: answering questions from a frozen copy of the "Lessons from …" part of concepts.md (about 4,500 tokens), which the model can't know from training. 12 answerable questions with a key fact, and 9 unanswerable ones in three kinds: near miss, outside knowledge, false premise. Grounding was measured like classification: a hallucination is a false alarm, a declined answerable question a miss. Haiku 5.5 was already well grounded: every prompt answered all 12, and no prompt made up an answer. Without permission to decline, it corrected false premises ("it didn't; it was rejected"), which the grader counted as hallucinations; with "I don't know" allowed, it declined and added the correction. Quote first gave the same scores, with every quote found word for word in the document, for about 8% more cost. 0 of 27 is not proof of 0%: by the rule of three the rate could still be up to about 11%. Hallucinations in real RAG come mostly from long or wrongly retrieved context, which this short, well-structured document didn't test. Most of the lesson's work was checking the grader: a decline pattern that missed "doesn't explicitly say" and "doesn't report" (3 false hallucinations), an `ask_questions()` bug that graded every answer wrong, and question 5, which asked for a "validation" loss the document never names; the model was right, the question was fixed, and 8.2 was rerun. **Decision:** quote first for the answering step of the RAG system in phase 2, because its answers can be checked against the document.

**Lesson 9 findings.** Where the money goes depends on the task: a tweet call is about 470 input tokens and 90 output, so input is half the cost; a question call carries a 4,800-token document, so input is 92%. Concurrency bought time and nothing else: 40 tweets took 58 s with 1 worker and 4.2 s with 16, each call still 1.4 s, with no rate limiting up to 16. Caching lesson 8's document cut the cost of 21 questions to 23% when one call was sent first and the other 20 read its entry; sent all at once, the first 8 calls (8 workers) all wrote the entry before any could read it, so the cost only fell to 58%. Caching can't help lesson 10: the prefix shared by the tweet calls (system prompt and schema) is about 440 tokens, below Haiku 5.5's 512-token minimum, and a prefix that's too short fails silently. The Batches API (half price, asynchronous) was not run; at lesson 10's size it would save about $0.07. A bug on the way: `ask_warm()` used `prompts.pop(0)`, which removed the first question from the caller's list. **Decision:** lesson 10 runs the 1,522 test tweets with `ask_many()` and 16 workers (about 2.5 minutes, the same cost as 8 workers).

**Lesson 10 findings.** The decided setup scored **0.7855** on fold 4, slightly above its dev mean (0.7753): the definition written from dev mistakes in lesson 2 carried over, with no sign of overfitting to the 300 dev tweets (the prediction was 0.76). roberta-large scored 0.8038 on the same tweets. The paired bootstrap put Claude 0.018 behind, but its 95% interval (−0.041 to +0.005) includes 0 and Claude won 5.7% of resamples: by lesson 7's rule the gap is not shown to be real, though it leans toward roberta-large. The two fail differently: Claude has the higher precision (0.87 against 0.83) and the lower recall (0.71 against 0.78), the same missed-disaster pattern as lesson 2. They disagree on 186 tweets, almost evenly split (90 / 96), and 159 tweets beat both, many of them disputed labels. Combining the two can't be tried on fold 4: choosing a combination after seeing the test results would make fold 4 a dev set. The run took 135 s and $0.14 with 16 workers, against seconds and no cost for the fine-tuned model once trained; the prompt needed no training data, only 300 tweets to measure. **Decision:** start with a prompt when labelled data or GPUs are scarce, when each label needs a reason, or when the task definition may change; start with a fine-tuned model when cost per prediction matters at volume and labelled data and a GPU are available, and the last points of accuracy count.

## Next: a local open-weight model (Qwen)

Added on 2026-12-03, after the course. Phase 2's second part is about finding a good reasoning model; this starts with the same tweets, because the evaluation set, the noise measurements and Haiku's results are already there. One model first, **Qwen3.5 9B** (`qwen3.5:9b`), with thinking on and off, so the effect of reasoning can be told apart. Branch `local-models`.

Rules carried over from the course:
- **Compare on dev, not fold 4.** Fold 4 has given its one test score; choosing a model on it would make it a dev set. Only the chosen setup may run on fold 4, once.
- **The prompt stays frozen:** lesson 7's reason-first system prompt and schema, unchanged, so a difference comes from the model. (It was tuned on Haiku, which may favour Haiku slightly.)
- **The tweets barely reward reasoning** (lesson 6: thinking was within noise; lesson 7: 54–63 tweets wrong in every run, many disputed labels). They show whether a model is at least as good and what it costs; step 9 tests reasoning.

| # | Step | Who | Done |
|---|---|---|---|
| 1 | Install Ollama (Windows installer from ollama.com); check `ollama --version`. GPU: RTX 4070 SUPER, 12 GB | User | ✅ 0.40.19 |
| 2 | Choose the model and `ollama pull` it. **Chosen: `qwen3.5:9b`** (Q4_K_M, 5.6 GB; default sampling temperature 1, top_p 0.95, top_k 20, presence penalty 1.5). Considered: `qwen3:14b` (9.3 GB, the only Qwen 14B on Ollama, an older generation; Qwen3.5 and 3.6 have no 14B) and `deepseek-r1:14b` (9.0 GB, Qwen2.5 14B distilled from DeepSeek-R1's reasoning; always thinks, so no on/off comparison) | User chooses, Claude checks it fits | Chosen ✅, pull ⬜ |
| 3 | Smoke test: `ollama run <model>` on one made-up tweet; `ollama ps` must show 100% GPU (less means part runs on the CPU, slowly) | User | ✅ 100% GPU, 5.6 GB, context 4,096 by default. Thinking is on by default: about 260 lines of thinking for one tweet, looping on "Wait…", and the same reading as Haiku in lesson 1 ("real" = can I verify it happened) |
| 4 | Helper: `ask_local()` in course.py, returning the same `Reply` as `ask()` (text, tokens, seconds, cost 0), the schema as Ollama's `format`, `think=True/False`; the `ollama` package in prompting/venv. `evaluate()` gets a way to use it instead of Claude | Claude the helper, user `evaluate()` | (`ask_many(ask_fn=course.ask_local)`; test on a made-up sentence: schema held with thinking off and on, 385 tokens in 5.6 s ≈ 70 tokens/s); `evaluate()` needs no change: `ask_fn` and `think` pass through its `**ask_kwargs` | ✅ |
| 5 | Plumbing test on 10 dev tweets: does the schema hold, how many replies parse, does thinking switch on and off, seconds per tweet | Together | ✅ 0 unparsed, none cut at max_tokens. Thinking off: 51 output tokens, 1.0 s per tweet (about 5 min per run). Thinking on: 1,502 tokens (max 2,926), 21 s per tweet, 72 tokens/s (about 105 min per run). Predicted: shorter thinking than the smoke test's 2,500 (right) |
| 6 | Write the comparison plan before any run: 2 setups (thinking on/off), 3 runs each on the 300 dev tweets, the keep rule against Haiku's reason first (mean 0.7753, spread 0.0094), and the sampling settings (the defaults sample at temperature 1, so runs will differ; at 0 they may be identical). Optional: `qwen3.5:9b-q8_0` (8-bit, 9.5 GB), the same model at 8-bit, to measure what quantisation alone costs | User | Skipped |
| 7 | Run and measure: F1, precision, recall, seconds per tweet, paired bootstrap against Haiku's runs | User runs, Claude analyses | Skipped |
| 8 | Decide; the chosen setup may run on fold 4 once (free locally) | User | Skipped |
| 9 | A reasoning task: lesson 8's questions plus harder ones that combine several facts. Raise Ollama's `num_ctx` above the 4,800-token document, or it is cut silently | Later | ⬜ |

Time: with thinking on, a local model may write hundreds of tokens per tweet, so a run of 300 tweets could take tens of minutes; step 5 measures it before step 6 plans the runs.

**Steps 6–8 skipped (2026-12-04).** The goal, running a model locally, is met: Qwen3.5 9B runs fully on the GPU with the frozen prompt and schema, 0 unparsed. A comparison with 3 runs of thinking on would take about 5¼ hours, and Haiku itself stayed below roberta-large on fold 4, so the user judged the comparison not worth the time. How Qwen3.5 9B scores against Haiku is not measured. Step 9 stays open for the reasoning-model question.

### A model bigger than the GPU: Qwen4 35B-A3B (2026-12-08)

The question: can a model three times the size of the GPU's memory run here? `qwen4:35b-a3b` (Ollama's official build, 4-bit, 36 GB) is a mixture of experts: 35B parameters, about 3B used per token. A YouTube test of six cards with 6–12 GB said yes, with 32 GB of RAM at least. This PC: 12 GB of GPU memory, 32 GB of RAM. Ollama 0.40.21.

Predictions: "it can run, with RAM holding the rest of the weights" (right); "about a third on the GPU, as 12 GB is a third of 37" (right: `ollama ps` showed 26% GPU / 74% CPU); the 3-bit build is not worth it for reasoning, as the quality lost matters more than the speed gained (agreed).

Test: `ollama run qwen4:35b-a3b --verbose "Explain in five sentences why the sky is blue."`, twice per load. [monitor.py](monitor.py) logged CPU, RAM, disk and GPU once a second during the second load; [plot_monitor.py](plot_monitor.py) plots it (`outputs/reload.png`, gitignored).

| | Load | Prompt (33 tokens) | Output |
|---|---|---|---|
| First load after the download, run 1 | 67 s | 2.2 tokens/s | 13.8 tokens/s |
| Same load, run 2 | – | 29 of 33 tokens cached | 27.4 tokens/s |
| Second load (after `ollama stop`), run 1 | 20 s | 33.8 tokens/s | 30.4 tokens/s |
| Same load, run 2 | – | 29 of 33 cached | 30.1 tokens/s |

The video's 8 GB cards with 32 GB of RAM: 31–35 tokens/s with llama.cpp out of the box. 30 tokens/s here matches.

What the monitor showed:
- **Load:** about 25 GB read from disk at about 2 GB/s; RAM "in use" from 12 to 25 GB and free RAM to 0; 12.4 GB of that RAM shows as shared GPU memory (reserved so the GPU can reach it). The weights are read into RAM at load, not on first use, which is why RAM didn't change after the first prompt.
- **Where the 33.6 GB file went:** about 10 GB of weights on the GPU and 13.5 GB in RAM (RAM "in use" was 11.7 GB before the load: Windows and programs). The other ~10 GB is most likely the n-gram table (`ollama show`: 56.4B parameters, against 35B in the name). It's only looked up, a few rows per token, so it stays on disk and is read on demand: 3–5 MB/s during generation, about 100–170 KB per token at 30 tokens/s, and "cached" RAM rose from 3.5 to 6.5 GB. Consistent with the data, not confirmed.
- **Generation:** almost no disk reads (the n-gram lookups above); CPU about 76% busy, GPU about 35%. The CPU's 74% of the layers sets the speed; the GPU waits.
- **The slow first run** (13.8 tokens/s, 2.2 for the prompt) did not come back after a reload, so its cause is unknown. Claude's first explanation (weights read from disk on first use) was wrong; one unconfirmed guess is Windows Defender scanning the freshly downloaded 36 GB file.

Why a model three times the GPU's size runs at this speed: Ollama splits whole layers (static, like sharding), and the CPU computes its layers from RAM. The video's faster setups (60–100 tokens/s) keep attention and the most used experts on the GPU instead, and the needed expert was there 9 times in 10.

Optional, not planned: llama.cpp directly with the experts placed by use, to see how much of the video's gain this PC gets.
