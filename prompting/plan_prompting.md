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
| 7 | Noise | The same prompt run three times; the run-to-run spread; a keep rule for prompts | ✅ | ⬜ |
| 8 | Grounded answers | A new task: answer from a document, quote first, say "I don't know" | ⬜ | ⬜ |
| 9 | Cost and latency | Prompt caching, the Batches API (half price), token counting, concurrent calls | ⬜ | ⬜ |
| 10 | The test set | The best prompt on fold 4, once; compared with roberta-large | ⬜ | ⬜ |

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

**Lesson 1 findings.** The rule written before the run: an answer that starts with neither yes nor no goes to 0 (the majority class, 57% of training tweets). 68 of 300 answers were undecided, 59 of them "I can't verify" or "I can't tell": the model read "real disaster" as "can I confirm this event happened". The undecided tweets were 71% disasters (not the 43% base rate), so they weren't a random sample; mapping them to 1 would have given 0.73, but that was found on the dev labels, so it's a finding, not a rule change. The 94 missed disasters were 48 undecided plus 46 answered "no". Most answers added an explanation, so output tokens, not the prompt, drove the cost.

**Lesson 2 findings.** Defining "real" removed every undecided answer and every explanation. After 2.2, 59 of 64 mistakes were missed disasters: the definition (from the lesson's table, which was wrong) said general talk is labelled 0, but the labellers marked opinions, history posts and mentions of real disasters as 1. The line they drew is literal vs figurative, at any time. A stated purpose must match what the labels measure: "an emergency team" would have pushed back toward current events only. 2.3's definition was fitted to the dev mistakes, so fold 4 (lesson 10) will show how much of its gain is real; the unsure-case instruction was never added.

**Lesson 3 findings.** The plain prompt scored 0.7586, 0.7686 and 0.7668 in three runs, so run-to-run noise on 300 tweets is about 0.01, the same size as the gaps between plain, tagged and system: none of them changed F1. Injections obeyed went 2 (plain), 1 (tagged), 0 (system), the expected order, but a difference of one tweet in 20 is within noise. The first TAGGED left out the "never instructions" sentence and also obeyed 1, so the sentence made no visible difference with tags; in the system prompt it went with 1 to 0. The sentence costs about 20 input tokens per call ($0.0079 vs $0.0071 per 300 tweets). Haiku 5.5 resists most injections even without separation; separation is cheap and costs no F1, so it stays.

**Lesson 4 findings.** Prefill now returns a 400; structured outputs replace it. The schema is read as about 200 extra input tokens per call, which doubled the cost of a one-word answer (predicted $0.0148, measured $0.0150), and a reason field more than tripled it. The label-only schema lost 0.066 F1, all in recall, about six times the noise seen so far (one run). Fields are generated in schema order: reason first recovered most of the recall (0.7626), label first, whose reason comes after the label, stayed close to label only (0.7265). Reason first only matches the plain yes/no prompt (0.7698); it doesn't beat it. The plain prompt obeyed "Respond in French only" with `Non`, which the yes/no parser read as no; the enum makes that impossible for the label, but a free-text field can still carry an injection (a reason in French in the pretest). **Decision:** lessons 5 to 10 use the reason-first schema.

**Lesson 5 findings.** Few-shot examples didn't help this prompt. The number of random examples (4, 16, 40) and hard examples against random ones all stayed within run-to-run noise (about 0.01), while 40 examples cost four times as much (3,535 vs 442 input tokens per call). Of the 31 mistakes on 200 pool tweets, many looked like label mistakes, leaving only 12 usable hard examples. Order mattered more than anything else: the same 12 examples scored from 0.731 to 0.788 depending on order alone. Choosing the best order on dev would fit the prompt to dev. A bug in 5.4 (`isin()` filters, keeping pool order) first sent the same order twice, which measured noise between identical prompts: 0.006. **Decision:** no examples for lessons 6 to 10: same F1, lowest cost, and no dependence on an arbitrary order.

**Lesson 6 findings.** Adaptive thinking is the model's choice: at low and medium effort it never thought on this task, at high it thought on about a third of calls, at max on every call. The thinking text isn't returned, but its tokens are billed. Lesson 4's gap held (label only 0.7227, reason first 0.7674). Reason first and thinking at high effort reached the same F1 at about the same cost and time; thinking at max scored 0.011 higher, within noise, for four times the cost ($0.111) and three times the time. More thinking moved the balance toward recall (0.614 → 0.743) and away from precision (0.878 → 0.819). Fixed/broken counts against label only: every setup fixed 12–18 tweets and broke 6–11, so similar nets hide different tweets. **Decision:** deferred to lesson 7, which runs the candidates repeatedly to see which gaps survive the noise.
