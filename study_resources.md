# Study resources

The courses, videos and documentation behind the work in this repository, in the order they were used. Only what has already been studied is listed; the plan ahead is in [roadmap.md](roadmap.md).

## 1. Foundations

**Machine Learning Specialization** by Andrew Ng (DeepLearning.AI and Stanford), on Coursera: https://www.coursera.org/specializations/machine-learning-introduction

It has three courses:

1. Supervised Machine Learning: Regression and Classification
2. Advanced Learning Algorithms
3. Unsupervised Learning, Recommenders, Reinforcement Learning

## 2. Practice on Kaggle

| Problem | Link | Notes in this repo |
|---|---|---|
| Titanic | https://www.kaggle.com/competitions/titanic | [titanic/](titanic/feature_notes.md) |
| House Prices | https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques | [house-prices/](house-prices/feature_notes.md) |
| Give Me Some Credit | https://www.kaggle.com/competitions/GiveMeSomeCredit | [give-me-some-credit/](give-me-some-credit/feature_notes.md) |
| Credit Card Dataset for Clustering | https://www.kaggle.com/datasets/arjunbhasin2013/ccdata | [credit-card-clustering/](credit-card-clustering/feature_notes.md) |
| Digit Recognizer | https://www.kaggle.com/competitions/digit-recognizer | [digit-recognizer/](digit-recognizer/feature_notes.md) |

## 3. Hierarchical clustering

| Resource | Source | Link |
|---|---|---|
| StatQuest: Hierarchical Clustering (one video) | YouTube, StatQuest with Josh Starmer | https://www.youtube.com/watch?v=7xHsRkOdVwo |
| Hierarchical Clustering (playlist; it starts with Mahesh Huddar's "Agglomerative Hierarchical Clustering Algorithm"). It explained the topic more clearly than the StatQuest video. | YouTube | https://www.youtube.com/watch?v=i6XIu-H2gOc&list=PLpmY-bsmBBXpgHSx0yJD0o6oUOjqEHB1m |

## 4. Convolutional neural networks

| Resource | Source | Link |
|---|---|---|
| Convolutional Neural Network (playlist; the first 7 videos) | YouTube, Learn With Jay | https://www.youtube.com/watch?v=E5Z7FQp7AQQ&list=PLuhqtP7jdD8CD6rOWy20INGM44kULvrHu |

## 5. Transformers and LLMs

The resources for Phase 2 (GPT from scratch + HuggingFace), in the order studied.

| Resource | Source | Link |
|---|---|---|
| Neural networks series: the chapters on GPT and attention | YouTube, 3Blue1Brown | https://www.youtube.com/watch?v=wjZofJX0v4M |
| The Illustrated Transformer | Blog, Jay Alammar | https://jalammar.github.io/illustrated-transformer |
| Stanford CME295 Transformers & LLMs, Lecture 1 – Transformer (Autumn 2025) | YouTube, Stanford | https://www.youtube.com/watch?v=Ub3GoFaUcds |
| Let's build GPT: from scratch, in code, spelled out (~2 hours) | YouTube, Andrej Karpathy | https://www.youtube.com/watch?v=kCc8FmEb1nY |
| Word Embedding and Word2Vec, Clearly Explained!!! | YouTube, StatQuest with Josh Starmer | https://www.youtube.com/watch?v=viZrOnJclY0 |
| Word Embedding in PyTorch + Lightning | YouTube, StatQuest with Josh Starmer | https://www.youtube.com/watch?v=Qf06XDYXCXI |
| HuggingFace LLM Course, chapters 1–3 | huggingface.co/learn | https://huggingface.co/learn/llm-course |

Build notes in [gpt-from-scratch/](gpt-from-scratch/learning_notes.md). Concepts in [concepts.md](concepts.md) under "Language models and Transformers".

## 6. Building and deploying a model

The credit risk API ([credit-api/](credit-api/README.md)) serves the Give Me Some Credit model. It covers the API, tests, Docker, prediction logging, MLflow, CI and a cloud deployment.

**Course:** FastAPI Foundations by Reindert-Jan Ekker, on Pluralsight (https://www.pluralsight.com). A condensed version of the course project is in [fast-api/](fast-api/README.md).

**Topics, studied through videos and the official documentation:**

| Topic | Official documentation |
|---|---|
| FastAPI | https://fastapi.tiangolo.com |
| pytest | https://docs.pytest.org |
| Docker | https://docs.docker.com |
| MLflow: experiment tracking, model registry, aliases | https://mlflow.org/docs/latest |
| Databricks Free Edition (managed MLflow, Unity Catalog) | https://docs.databricks.com |
| GitHub Actions: workflows, secrets, environments, OIDC | https://docs.github.com/en/actions |
| Azure Container Registry and Azure Container Apps | https://learn.microsoft.com/azure/container-apps |

## 7. LLM applications: prompting, RAG and vector search

The rest of Phase 2: prompting an LLM, retrieval-augmented generation and vector search, in the order studied. Notes in [prompting/](prompting/plan_prompting.md) and [rag/](rag/plan.md); concepts in [concepts.md](concepts.md) under "Prompting a language model" and "Retrieval and RAG".

| Resource | Source | Link |
|---|---|---|
| Prompt Engineering Interactive Tutorial (started; replaced by our own course in `prompting/` because its 2024 code no longer runs on current models) | GitHub, Anthropic | https://github.com/anthropics/prompt-eng-interactive-tutorial |
| Claude API documentation: messages, structured outputs, prompt caching, token counting | Anthropic | https://platform.claude.com/docs |
| Retrieval Augmented Generation (RAG), 5 modules with labs (Zain Hasan) | Coursera, DeepLearning.AI | https://www.coursera.org/learn/retrieval-augmented-generation-rag |
| rag-mini-bioasq, the dataset (CC BY 2.5) | Hugging Face, enelpol | https://huggingface.co/datasets/enelpol/rag-mini-bioasq |
| rank_bm25, BM25 in Python | GitHub | https://github.com/dorianbrown/rank_bm25 |
| MedCPT: query, article and cross-encoder models for biomedical retrieval | GitHub, NCBI | https://github.com/ncbi/MedCPT |
| FAISS: exact, HNSW and IVF indexes | GitHub wiki, Meta | https://github.com/facebookresearch/faiss/wiki |
| pgvector: vector search in Postgres | GitHub | https://github.com/pgvector/pgvector |
| How HNSW builds and searches its graph, drawn step by step on 400 points in 2-D (levels, insertion, the candidate list), plus FAISS recall and speed sweeps | This repo | [rag/hnsw_algo/](rag/hnsw_algo/03_hnsw_images.py) (figures in `figs/`) |

## 8. Time series

Phase 3: forecasting, studied before and during Store Sales. Notes in [store-sales/](store-sales/plan.md); concepts in [concepts.md](concepts.md) under "Time series" and in the concept notebooks.

| Resource | Source | Link |
|---|---|---|
| Complete Time Series Analysis Course for Data Analysts and Data Scientists (playlist): decomposition, STL, stationarity, ADF/KPSS/KS tests, making a series stationary, white noise and random walks, AR/MA/ARIMA/SARIMA; the 9 concept notebooks follow its chapters | YouTube | https://www.youtube.com/playlist?list=PLunlGNVWDAaadOxGTeoPK5SAc4sOx7Ss2 |
| Time Series Talk (playlist; it starts with "Why Are Time Series Special?") | YouTube | https://www.youtube.com/watch?v=ZoJ2OctrFLA&list=PLvcbYUQ5t0UHOLnBzl46_Q6QKtFgfMGc3 |
| Concept notebooks, one per chapter of that course, with data built to show each idea and the course notes checked and corrected | This repo | [store-sales/time series concepts/](store-sales/time%20series%20concepts/) |
| Store Sales – Time Series Forecasting, the competition and its data | Kaggle | https://www.kaggle.com/competitions/store-sales-time-series-forecasting |
| LightGBM: parameters and the scikit-learn API | LightGBM documentation | https://lightgbm.readthedocs.io/en/stable/Parameters.html |
| statsmodels: `ExponentialSmoothing` (Holt-Winters), `SARIMAX`, `STL`, `adfuller`, `kpss`, `plot_acf`/`plot_pacf` | statsmodels documentation | https://www.statsmodels.org/stable/tsa.html |

