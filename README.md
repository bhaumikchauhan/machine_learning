# Machine learning

Kaggle problems, one folder per problem. Each folder is its own [uv](https://docs.astral.sh/uv/) project.

[concepts.md](concepts.md) collects the ML concepts that came up across the problems. [roadmap.md](roadmap.md) is the plan towards an ML engineer job: what is done and what comes next. [study_resources.md](study_resources.md) lists the courses, videos and documentation studied along the way.

| Problem | Model | Kaggle score |
|---|---|---|
| [Titanic](titanic/) | Logistic regression, 14 features including group fate on a shared ticket | 0.78708 (accuracy) |
| [House Prices](house-prices/) | Ridge on the log sale price, engineered features added in groups by CV | 0.12412 (RMSE of the log price, lower is better) |
| [Give Me Some Credit](give-me-some-credit/) | Gradient boosting (`HistGradientBoostingClassifier`) on the 10 raw columns | 0.86670 (AUC, private) |
| [Credit card clustering](credit-card-clustering/) | k-means, k = 6, on all 17 columns (amounts logged, all scaled): six named customer segments; Ward and DBSCAN compared | — (unsupervised, no score) |
| [Digit Recognizer](digit-recognizer/) | CNN: two conv blocks (32 and 64 filters, 3 × 3, max pooling), then 3,136 → 128 → 10; best of 30 epochs | 0.98960 (accuracy) |
| [Disaster Tweets](disaster-tweets/) | `roberta-large` fine-tuned (lr 1e-5, warm-up 6%, 3 epochs), the 5 fold models × 3 seeds averaged; TF-IDF + logistic regression baseline 0.79374 | 0.84860 (F1) |
| [RAG over BioASQ](rag/) | Hybrid retrieval (BM25 + MedCPT fused with RRF) over 40,181 PubMed abstracts; its top 10 answered by `claude-haiku-5-5`, answers judged by Claude Code against the reference | — (not Kaggle; test set: MRR@10 0.876, 77.6% of answers correct) |
| [Store Sales](store-sales/) | One global LightGBM on lags of 16+ days, promotions and holiday flags, on log1p(sales); Holt-Winters and SARIMA compared on single series | — (invitation-only; CV RMSLE 0.458 over 8 16-day windows, best baseline 0.506) |
