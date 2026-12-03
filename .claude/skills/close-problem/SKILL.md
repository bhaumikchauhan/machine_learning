---
name: close-problem
description: Close a finished problem, course or roadmap phase in this repo - lessons in concepts.md, README row, roadmap markers, study resources, merge to main. Use when I say a problem, course or phase is done or finished.
---

# Closing a problem

1. **Final check of the notes.** plan.md has every result next to its prediction; feature_notes.md (or learning_notes.md) has every decision and why. Fill any gap from the chat.
2. **"Lessons from <problem>" at the top of [concepts.md](../../../concepts.md)**, above the older ones: a "Final result:" line (model, CV score, Kaggle or test score, the baselines), then 5-8 numbered lessons, each a bold one-line claim plus the evidence with numbers. Add the problem's tag to the "Where:" legend. Check every concept that came up has an entry in the topic sections.
3. **[README.md](../../../README.md):** one row in the problems table.
4. **[roadmap.md](../../../roadmap.md):** update the status markers.
5. **If this ends a roadmap phase:** add a numbered section to [study_resources.md](../../../study_resources.md) with every resource used in the phase, then ask me whether any are missing.
6. **Before committing:** no keys ("sk-ant", tokens), no competition data or text in tracked files or notebook outputs, no copyrighted material. `git grep` for them.
7. **Commit and push the branch, then offer the merge.** On my yes: `git switch main; git pull --ff-only; git merge --ff-only <branch>; git push`.
8. **Ask what's next** on the roadmap.
