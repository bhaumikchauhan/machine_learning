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
