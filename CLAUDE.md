# ML practice repo

Kaggle problems and courses on the way to an ML engineer job. Public repo.

## Where things go
- [roadmap.md](roadmap.md): the phases, in order, with status markers; update them as work finishes.
- Each problem has its own folder and branch, a `plan.md` (steps, predictions, results) and a `feature_notes.md` (each decision and why). From-scratch builds keep a `learning_notes.md` instead: decisions, gaps in the source material, my questions, my wrong answers.
- [concepts.md](concepts.md): every new concept, in a few lines with the problem's tag, updated in the same commit as the notes. A "Lessons from …" section goes at the top when a problem ends.
- [study_resources.md](study_resources.md): updated when a phase ends.
- [README.md](README.md): one row per finished problem.

## Never commit (the repo is public)
- Kaggle data (`kaggle/` is gitignored) or any competition text (e.g. tweets), including notebook outputs that show it: clear them first.
- Keys and tokens: Anthropic (`ANTHROPIC_API_KEY` env var; check for "sk-ant" before committing notebooks), Kaggle (`~/.kaggle`), Databricks (`~/.databrickscfg`), Hugging Face (`hf auth login`). Code reads them from there; never paste one into chat, code or a notebook.
- Copyrighted material: books, course downloads (gitignored).

## Evaluation rules
- A keep rule is written before the result is seen; changes are judged fold by fold (paired) on saved folds; any later rule change is written down with a reason that doesn't refer to the result.
- The held-out test set is scored once, at the end. Kaggle submissions only at milestones, with the expected score written first, and only after my explicit yes.
- Noise is measured (seeds, runs) before deciding how many are needed.
