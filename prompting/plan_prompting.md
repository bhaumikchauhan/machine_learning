# Prompting course plan

Built on 2026-11-30 to replace Anthropic's 2024 interactive tutorial. That tutorial's ideas still hold, but its code no longer runs on current models: `temperature` was removed, prefill returns a 400, and `content[0].text` can land on a thinking block.

## The idea

Treat a prompt as a model: build an evaluation set first, then change one thing at a time and keep a change only when it wins on the evaluation set.

Most lessons use **Disaster Tweets**, so every prompting idea gets a number, and the final prompt can be compared with roberta-large on the same tweets.

| | |
|---|---|
| Model | `claude-haiku-5-5` ($0.10 / $0.50 per million tokens in / out) |
| Helper | [course.py](course.py): `ask()`, cost tracking, `load_tweets()` |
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
| 2 | Clear and direct | Say exactly what counts as a disaster; read the errors before changing the prompt | ⬜ | ⬜ |
| 3 | Data and instructions | XML tags around the data; a tweet that contains instructions (prompt injection) | ⬜ | ⬜ |
| 4 | Output format | Structured outputs with an enum label (replaces prefill); what the schema costs in tokens | ⬜ | ⬜ |
| 5 | Examples | Few-shot from the example pool: how many, which ones, does order matter | ⬜ | ⬜ |
| 6 | Thinking and effort | Thinking off vs `low` / `medium` / `high`: F1 against cost and latency | ⬜ | ⬜ |
| 7 | Noise | The same prompt run three times; the run-to-run spread; a keep rule for prompts | ⬜ | ⬜ |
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

**Lesson 1 findings.** The rule written before the run: an answer that starts with neither yes nor no goes to 0 (the majority class, 57% of training tweets). 68 of 300 answers were undecided, 59 of them "I can't verify" or "I can't tell": the model read "real disaster" as "can I confirm this event happened". The undecided tweets were 71% disasters (not the 43% base rate), so they weren't a random sample; mapping them to 1 would have given 0.73, but that was found on the dev labels, so it's a finding, not a rule change. The 94 missed disasters were 48 undecided plus 46 answered "no". Most answers added an explanation, so output tokens, not the prompt, drove the cost.
