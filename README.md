# Machine learning

Kaggle problems, one folder per problem. Each folder is its own [uv](https://docs.astral.sh/uv/) project.

[concepts.md](concepts.md) collects the ML concepts that came up across the problems. [roadmap.md](roadmap.md) is the plan towards an ML engineer job: what is done and what comes next. [study_resources.md](study_resources.md) lists the courses, videos and documentation studied along the way.

| Problem | Model | Kaggle score |
|---|---|---|
| [Titanic](titanic/) | Logistic regression, 14 features including group fate on a shared ticket | 0.78708 |
| [Disaster Tweets](disaster-tweets/) | `roberta-large` fine-tuned (lr 1e-5, warm-up 6%, 3 epochs), the 5 fold models × 3 seeds averaged; TF-IDF + logistic regression baseline 0.79374 | 0.84860 (F1) |
