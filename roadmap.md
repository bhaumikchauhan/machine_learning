# ML engineer roadmap

The plan from here to an ML engineer job. It starts from 13 years of Java/C# backend work, which counts most in deployment and the capstone. Agreed 2026-11-06, written down 2026-11-09.

Status: ✅ done · 🟡 in progress · ⬜ to do

## Done so far

| Area | Problem | Model and result | What it taught |
|---|---|---|---|
| Supervised, classification | [Titanic](titanic/feature_notes.md) | Logistic regression, 14 features including group fate on a shared ticket; Kaggle 0.78708 | Feature engineering one column at a time, cross-validation, a keep rule, leakage from a target-based feature |
| Supervised, regression | [House Prices](house-prices/feature_notes.md) | Ridge; CV RMSE 0.1118, Kaggle 0.12412 | The leftover check, feature engineering depends on the model, trusting CV over the leaderboard, blending |
| Supervised, imbalanced classification | [Give Me Some Credit](give-me-some-credit/feature_notes.md) | Gradient boosting on the raw columns; CV AUC 0.865, Kaggle private 0.86670 | Choosing the score (AUC, not accuracy), impossible values, boosting learns shapes on its own |
| Unsupervised | [Credit card clustering](credit-card-clustering/feature_notes.md) | k-means, k = 6, six named segments; checked with PCA, Ward and DBSCAN | Stating the goal without a target, scaling defines "similar", choosing k, profiles as the real check |
| Deep learning basics | [Digit Recognizer](digit-recognizer/feature_notes.md) | PyTorch CNN; 98.84% held-out over 5 seeds, Kaggle 0.98960 | Training loops, seeding and determinism, the noise of a difference, augmentation, error analysis |

The habits behind them, written up in [concepts.md](concepts.md):

- **Validation:** cross-validation or a held-out set chosen before looking, the test set scored once, a prediction written down before each Kaggle submission.
- **Keep rules:** written before running, sized from the noise, never moved after seeing the result.
- **Error analysis:** look at the leftovers and the mistakes before guessing a fix.
- **scikit-learn Pipelines:** fills, encodings and scaling fitted inside each fold, so nothing leaks.
- **PyTorch:** networks, the training loop, early stopping, GPU training.

## What's left

### Phase 1: Deployment ✅

**Goal:** serve one model end to end, the way a production team would: the Give Me Some Credit boosting model (chosen 2026-11-09).

| Step | What | Status |
|---|---|---|
| FastAPI | Endpoints, schemas, dependencies, tests. Studied with a condensed course project in [fast-api/](fast-api/README.md). | ✅ |
| Model endpoint | Load the model once at startup; a `predict` endpoint with validated input and output schemas. Done in [credit-api/](credit-api/README.md) for the Give Me Some Credit model. | ✅ |
| pytest | Tests for the endpoint, the schemas and the preprocessing; 15 tests in credit-api, on a stand-in model: they test the API's code, and whether a model is good enough is decided at promotion. | ✅ |
| Docker | An image for the API with pinned dependencies; it runs the same on any machine. Dockerfile in credit-api. | ✅ |
| Prediction logging | Log each request, prediction and latency. This is the raw material for monitoring later. A `predictionlog` table in credit-api, kept in a Docker volume. | ✅ |
| MLflow | Track the training runs (parameters, scores, files) and register the model; the API loads a registered version. `train_and_log()` and `promote()` in give-me-some-credit; `credit-api/fetch_champion.py` downloads the champion into the image before it's built. The registry is MLflow on Databricks Free Edition (`workspace.default.credit_risk`), reachable from CI. | ✅ |
| CI with GitHub Actions | Every push runs the tests and builds the image. [.github/workflows/credit-api.yml](.github/workflows/credit-api.yml): a test job, then a build job that fetches the champion from Databricks (token as a GitHub secret) and runs `docker build`. | ✅ |
| Cloud | Deploy the container to one cloud and call it over HTTPS. Live on Azure Container Apps (centralindia), image in Azure Container Registry, pulled with a managed identity. A push to a release branch (`R_yy_mm_dd_hh_mm_ss`) tests, builds and deploys it, signing in to Azure with OIDC; see [credit-api/azure_deployment_plan.md](credit-api/azure_deployment_plan.md). | ✅ |

Refresher courses (Pluralsight): FastAPI Foundations (done), Python: Testing Strategies, Docker Foundations, Introduction to MLOps.

**Done when** a public URL returns predictions from a registered model, and a push to GitHub tests and rebuilds it. Done 2026-11-14: https://credit-api.lemonocean-12436fd6.centralindia.azurecontainerapps.io, first release `R_26_11_14_12_38_36`.
the /docs give the API
https://credit-api.lemonocean-12436fd6.centralindia.azurecontainerapps.io

### Phase 2: Transformers and LLMs ✅

**Study first** (the transformer is new; the order goes from intuition to code to the library):

| # | Resource | What it gives |
|---|---|---|
| 1 | 3Blue1Brown, "Neural networks" series, the chapters on GPT and attention (YouTube) | The intuition: embeddings, attention, what a transformer layer does |
| 2 | Jay Alammar, "The Illustrated Transformer" (blog) | The architecture drawn step by step |
| 3 | Andrej Karpathy, "Let's build GPT: from scratch, in code, spelled out" (YouTube, about 2 hours) | A small transformer written in PyTorch, building on the Digit Recognizer training loops |
| 3a | StatQuest, "Word Embedding and Word2Vec, Clearly Explained!!!" (YouTube) | Word embeddings and how Word2Vec learns them — watched alongside Karpathy |
| 3b | StatQuest, "Word Embedding in PyTorch + Lightning" (YouTube) | Implementing word embeddings in PyTorch — watched alongside Karpathy |
| 4 | Hugging Face LLM Course, chapters 1 to 3 (free, huggingface.co/learn) | Tokenizers, pretrained models, and fine-tuning with the `transformers` library: exactly part 1 |
| Later | The rest of the Hugging Face course, and DeepLearning.AI's short courses on RAG | Part 2 |
| Optional | *Natural Language Processing with Transformers* (Tunstall, von Werra, Wolf; O'Reilly) or *Hands-On Large Language Models* (Alammar, Grootendorst; O'Reilly) | A book to go deeper |


**Part 1, a transformer classifier:** Kaggle "Natural Language Processing with Disaster Tweets".

- A baseline first: TF-IDF and logistic regression.
- Then a pretrained transformer (for example DistilBERT) fine-tuned with Hugging Face.
- Concepts: tokens, embeddings, attention, fine-tuning against training from scratch.
- Deploying it stretches phase 1: a bigger model, CPU or GPU, latency, batching requests.
- **Leftovers folded in here:**
  - **Learning curves:** would more tweets help the TF-IDF model?
  - **Stacking:** a learned combination of TF-IDF and the transformer.

**Part 2, an LLM application:**

- **Prompting** and calling an LLM API; cost and latency. Resources (added 2026-11-28), in order:
  1. Andrej Karpathy, "Intro to Large Language Models" (YouTube, 1 hour): what an LLM does when prompted (pretraining, then fine-tuning into an assistant).
  2. Anthropic, "Prompt Engineering Interactive Tutorial" (GitHub `anthropics/prompt-eng-interactive-tutorial`, 9 notebook chapters with exercises): clear instructions, roles, XML tags to separate data, few-shot examples, step-by-step thinking, avoiding made-up answers. **Replaced on 2026-11-30** by our own course in `prompting/` ([plan](prompting/plan_prompting.md)): the tutorial's 2024 code no longer runs on current models (no `temperature`, no prefill), and the course measures every idea on Disaster Tweets.
  3. Anthropic `courses` repo (GitHub `anthropics/courses`): "API fundamentals" and "Real world prompting"; its "Prompt evaluations" course leads into RAG evaluation.
  4. DeepLearning.AI, "ChatGPT Prompt Engineering for Developers" (Andrew Ng, Isa Fulford; free, about 1.5 hours): the same ideas from a second angle, on OpenAI's API.
  5. Lilian Weng, "Prompt Engineering" (lilianweng.github.io): the research behind few-shot, chain-of-thought and self-consistency.
  6. Anthropic docs, "Prompt caching", "Token counting", "Message Batches": the cost and latency part.
  7. Anthropic, "Building effective agents" (blog, Dec 2024): when one prompt is enough, and when chains, routing or agents are needed.
- **RAG** (retrieval-augmented generation): split documents into chunks, embed them, find the closest chunks to a question, and give them to the LLM as context. Prompting lesson 8 (grounded answers) covers the generation half; these cover retrieval. Resources (added 2026-12-02), in order:
  1. DeepLearning.AI, "Retrieval Augmented Generation (RAG)" (Zain Hasan, Coursera; 5 modules with labs): the whole pipeline, from chunking, embeddings, keyword/semantic/hybrid search and reranking to vector databases, evaluation, and cost and latency in production. ✅ Finished 2026-12-09. Resources 2–6 are optional from here: used only when the RAG project needs one.
  2. Anthropic cookbook, the RAG guide notebook, and the "Contextual Retrieval" blog post (Sept 2024): RAG on the Claude API, measuring retrieval (recall@k, MRR) at each step.
  3. DeepLearning.AI, "Building and Evaluating Advanced RAG" (LlamaIndex, TruEra; about 1 hour): the RAG triad (context relevance, groundedness, answer relevance).
  4. DeepLearning.AI, "Vector Databases: from Embeddings to Applications" (Weaviate; about 1 hour): how HNSW and approximate nearest-neighbour search work.
  5. Chip Huyen, *AI Engineering* (O'Reilly, 2025), chapter 6: why RAG works and when it fails, from the engineering side.
  6. Hugging Face cookbook, "RAG Evaluation" notebook: a test set of questions built by an LLM, and answers judged by an LLM, with open-source models.

  **The RAG project ✅ 2026-12-16** ([plan](rag/plan.md)): rag-mini-bioasq (40,181 PubMed abstracts). BM25, MedCPT, an RRF hybrid (kept) and a cross-encoder reranker (rejected), compared on MRR@10 over 10 folds; answers by Haiku 5.5 judged by Claude Code. Test: MRR@10 0.876, 77.6% of answers correct. Search was exact (a dot product over all passages), so no vector database was needed.
- **Vector databases:** they store the embeddings and find the nearest neighbours fast, using approximate indexes such as HNSW. Learn with FAISS, then build with pgvector (Postgres). Qdrant, Chroma and Pinecone are worth knowing by name. The distance ideas are the same as in clustering. ✅ 2026-12-21 ([plan](rag/plan.md), section "Vector databases"): on the RAG project's 42,323 MedCPT vectors, FAISS HNSW and IVF and pgvector's HNSW (Postgres in Docker) compared with exact search on recall@100, the hybrid's MRR@10 and time; none passed the pre-written rule, and at this size exact FAISS search was also the fastest. Qdrant, Chroma and Pinecone not tried.
- **Evaluation:** a test set of questions; check whether the right chunks were retrieved and whether the answers are faithful to them. ✅ 2026-12-16 in the RAG project: MRR@10 for retrieval, an LLM judge against reference answers with its noise measured, floor and ceiling baselines.
- **Run a good reasoning model locally:** use llama.cpp or Ollama to run an open-source reasoning model (e.g. DeepSeek-R1 or QwQ) on the local machine; observe the chain-of-thought output and compare quality vs a closed API model. ✅ 2026-12-08 ([plan](prompting/plan_prompting.md), "Next: a local open-weight model"): Qwen3.5 9B fully on the GPU (72 tokens/s, schema held on the tweets; the comparison with Haiku skipped as not worth 5¼ hours), and Qwen4 35B-A3B, three times the GPU's memory, at 30 tokens/s with Ollama's layer split. Used as a study helper on lecture transcripts.

### Phase 3: Time series ✅

Moved after transformers on 2026-11-14 (phase 2 doesn't depend on it). It still comes before the capstone and interview prep: forecasting is common in ML jobs and in system design questions.

**Problem:** Kaggle "Store Sales – Time Series Forecasting".

- **Validation over time:** train on the past, validate on the future, with expanding windows. Shuffled folds would leak the future into training.
- **Baselines first:** last value, the same day last week, a moving average.
- **Features:** lags, rolling means, day of week and month, holidays, promotions; each must use only data available at prediction time.
- **Models:** gradient boosting on lag features (the usual winner); a short look at classical methods (ARIMA, exponential smoothing).

**Done** 2027-01-01 in [store-sales/](store-sales/plan.md): one global LightGBM on lags of 16+ days, CV RMSLE 0.458 over 8 windows against 0.506 for the best baseline (same weekday over 4 weeks). Holt-Winters and SARIMA beat it on single series (GROCERY I 0.130 and 0.129 vs 0.166): fitted up to the day before the window, they see the last 15 days LightGBM's lags skip. Studied first: a time-series course and 9 concept notebooks in `store-sales/time series concepts/`. No Kaggle score: the competition is invitation-only.

### Phase 4: Agentic AI ⬜

Added 2026-12-04 as phase 6; moved before the capstone on 2027-01-01, because the capstone is to contain AI agents. An agent is an LLM in a loop: it picks a tool (read a file, run the tests), sees the result, and picks the next step until the task is done. A multi-agent system is several such loops, each with its own role, instructions and tools, handing work to each other.

**Study first** (chosen 2027-01-01: I know a little of each topic, so I study before the exercises):

| # | Resource | What it gives |
|---|---|---|
| 1 | Anthropic, "Building effective agents" (engineering blog, Dec 2024; https://www.anthropic.com/engineering/building-effective-agents) | Workflows against agents, and the patterns: prompt chaining, routing, parallelization, orchestrator-workers, evaluator-optimizer |
| 2 | DeepLearning.AI, "Agentic AI" (Andrew Ng, intermediate, about 10 hours, 5 modules; https://www.deeplearning.ai/courses/agentic-ai) | The main course: reflection, tool use, planning, multi-agent workflows, and evals and error analysis (a whole module), each pattern built in plain Python first. Thin on MCP (one video); no guardrails, human checkpoints or Claude Agent SDK, which items 3 and 4 cover. Replaced the Hugging Face "AI Agents Course", which covers the same ground with less on evaluation |
| 3 | DeepLearning.AI, "MCP: Build Rich-Context AI Apps with Anthropic" (short course) | The Model Context Protocol: giving an agent tools and data through one standard interface |
| 4 | Claude Agent SDK docs (Anthropic) | The agent loop, tools, subagents and permissions; used for the exercises and the capstone's agents |
| 5 | Claude Managed Agents: "Scaling Managed Agents: Decoupling the brain from the hands" (Anthropic, Apr 2026; https://www.anthropic.com/research/managed-agents) and the docs overview (https://platform.claude.com/docs/en/managed-agents/overview) | How a production agent is split into parts (the event log, the loop, the sandbox), crash recovery, credentials kept out of the sandbox; and when to use Anthropic's hosted loop instead of writing one against the Messages API. Read after the SDK docs, for the capstone |
| Optional | DeepLearning.AI, "AI Agents in LangGraph" or "Multi AI Agent Systems with crewAI" | Another framework's way of wiring agents together |

**Concepts:** tool use, the agent loop, orchestration and handoffs, shared files against messages between agents, human checkpoints, guardrails (a sandbox, permissions, limits on steps and cost), evaluating agents (task success over several runs, since runs differ).

**Exercises** (small, each on its own; the large project is the capstone's agent part):
- **A tool-using agent** with the Claude Agent SDK: a few tools (read a file, run a query, call an API), the loop, a limit on steps and cost.
- **An MCP server** exposing one of this repo's models or datasets as tools, used from Claude Code.
- **An evaluation set written first** for one of them: a few tasks, scored as task success over several runs, since runs differ.

**Done when** both exercises run and the evaluation is written up with its success rate and cost.

**Parked idea (not planned): a spec-to-demo agent team.** Kept from the first version of this phase, in case it's wanted later. In: a business spec in plain words (for example, "a small library wants members to reserve books online"). Out: a running app, its tests and a demo video.

| Agent | Takes | Produces |
|---|---|---|
| Analyst | The business spec | The technical spec: user stories, acceptance criteria, data model, API endpoints, and open questions for me |
| Developer | The technical spec | The app (the phase 1 stack: FastAPI, a small UI, Docker) |
| Tester | The technical spec and the running app | Tests built from the acceptance criteria (pytest for the API, Playwright for the UI); failures go back to the developer |
| Demo maker | The running app and the acceptance criteria | A scripted walkthrough recorded with Playwright, narration by text-to-speech, joined with ffmpeg |
| Orchestrator | Everything above | Runs the steps in order, stops for my approval of the technical spec, retries the develop-and-test loop up to a limit |

Habits carried over:
- **The tester sees the spec, not the code.** Tests written from the code check what the code does, not what the spec asks: the agent version of leakage.
- **An evaluation set written before building:** a few business specs; the score is the share of acceptance criteria that pass, over several runs per spec. One spec stays unseen until the end, like a test set.
- **Cost and time per spec logged**, as in the prompting course.
- **Generated code runs in a container**, never with my keys or files in reach.

*Its done-when:* the unseen business spec goes in and a working app, passing tests and a demo video come out, with only my approval of the technical spec in between; the success rate and cost on the evaluation set are written up.

### Phase 5: Capstone ⬜

One end-to-end project on data I pick. It's the centrepiece of the portfolio. Since 2027-01-01 it contains AI agents (phase 4) built around the model, on top of the ML pipeline.

- **Data pipeline:** ingest the data and validate it, repeatably.
- **Training:** tracked in MLflow, with the validation habits above.
- **Deployment:** the phase 1 setup (API, Docker, CI, cloud).
- **Monitoring:** data drift and prediction drift, using the prediction logs.
- **Retraining:** scheduled or triggered by drift; a new version goes to the registry and replaces the old one only if it scores better.
- **Agents around the model:** for example an agent that answers questions using the model as a tool, or one that watches drift and proposes a retrain for my approval. With phase 4's habits: an evaluation set written first, human checkpoints, a sandbox, limits on steps and cost.
- **Write-up:** the problem, the decisions, the results and the lessons.
- Could use phase 2 (search or recommendations with embeddings) if the data suits it.

### Phase 6: Interview prep ⬜

- **ML system design:** a framework (requirements, data, features, model, serving, monitoring) practised on common cases: recommendations, fraud detection, search ranking, demand forecasting.
- **Statistics and ML theory:** the bias-variance trade-off, regularization, metrics and when each fits, A/B tests and significance, how each model family works.
- **SQL:** joins, aggregations, window functions, query-writing exercises.
- **Python coding:** data-structure problems (easy and medium), pandas.
- **Telling the story:** each portfolio project in two minutes; backend experience framed as production ML strength.
- **RLHF (Reinforcement Learning from Human Feedback):** how frontier models are aligned after SFT — humans rank pairs of outputs instead of writing full demonstrations, a reward model is trained on those rankings, and the LLM is fine-tuned with RL to maximise the reward. Covers: why SFT alone doesn't scale (annotation cost), the reward model, PPO and alternatives (DPO), and the trade-offs.

## Alongside the phases

| Track | What | When |
|---|---|---|
| Leftovers | **Stacking** (House Prices blended by hand); **thresholds and calibration** (Give Me Some Credit: turning a probability into a decision, and probabilities you can trust); **learning curves** (would more data help?). Optional: the rest of House Prices' columns; dropout and voting augmented CNNs in Digit Recognizer. | Stacking and learning curves in phase 2; thresholds and calibration in phase 5 (capstone) |
| SQL | Regular practice. It comes back in time series features, pgvector and the capstone's data pipeline. | Throughout |
| Cloud ML platform | The registry is on Databricks (managed MLflow 3, Unity Catalog), the container goes to Azure. Azure ML's MLflow follows MLflow 2 (no aliases), so it lost the registry. Know AWS SageMaker and GCP Vertex AI by name. | From phase 1's cloud step, more in phase 5 (capstone) |
| Portfolio | This GitHub repo: a README per project, the notes and lessons, a live demo link from phase 1, the capstone write-up, the Kaggle profile. | Updated as each phase finishes |

## Noise and luck in model comparisons (added 2026-11-28)

Arose in the Disaster Tweets transformer, step 5a: is a fold's loss of −0.011 seed luck or real? A difference between two runs carries both runs' luck, √2 × the seed sd. Fits phase 6's statistics; useful whenever two models are compared.

**1. The basics: why a difference has √2 × the luck**
- Khan Academy, "Combining random variables" (variance of sums and differences): why Var(A − B) = Var(A) + Var(B).
- StatQuest, "Standard Deviation vs Standard Error": why the mean of 3 seeds has √3 less luck.
- *Seeing Theory* (Brown University), "Frequentist inference": interactive, the noise shrinking with more samples.

**2. Comparing models fairly with CV**
- Sebastian Raschka, *Model Evaluation, Model Selection, and Algorithm Selection in Machine Learning* (arXiv 1811.12808), part IV. Start here.
- scikit-learn example, "Statistical comparison of models using grid search": fold-by-fold comparison, corrected t-test, Bayesian version.
- Dietterich (1998), "Approximate Statistical Tests for Comparing Supervised Classification Learning Algorithms": why the plain t-test on CV folds finds too many differences; 5×2 CV.

**3. Seed luck in fine-tuning**
- Dodge et al. (2020), "Fine-Tuning Pretrained Language Models: Weight Initializations, Data Orders, and Early Stopping" (arXiv 2002.06305): BERT over hundreds of seeds.
- Mosbach et al. (2021), "On the Stability of Fine-tuning BERT" (ICLR 2021): why runs collapse, what makes fine-tuning stable.
- Reimers & Gurevych (2017), "Reporting Score Distributions Makes a Difference" (arXiv 1707.09861): one seed can reverse which model looks better.
- Bouthillier et al. (2021), "Accounting for Variance in Machine Learning Benchmarks" (MLSys 2021): every source of noise in a benchmark, and how many runs are needed.
- Picard (2021), "torch.manual_seed(3407) is all you need": the best and worst of 10,000 seeds.

**Practice on the Disaster Tweets numbers** (about 20 lines of numpy):
1. Draw 100,000 pairs of runs with seed sd 0.0018; the sd of their difference should come out near 0.0025.
2. A change with a true gain of +0.008 per fold: how often does it win all 5 folds at seed sd 0.003, and at 0.006? (Step 2 of the transformer plan: about 89% and 38%.)
3. A change with no real gain: how often does it pass the keep rule by luck? (About 1 in 32 for 5 of 5 wins, less with the 0.008 bar.)

## Finding names in documents (discussion, 2026-12-11)

Not a project: a discussion to come back to. The problem: 10,000 articles and a list of names; is each name in each article? Names appear as nicknames, full names, first or last name only, with typos, and with titles (Dr., Sir).

**The approaches:**
- **BM25 alone** misses typos and nicknames. Its precision isn't guaranteed either: a bare "Kumar" matches every Kumar.
- **Lucene** is the library under Elasticsearch, OpenSearch and Solr, and its default scoring is BM25. What it adds here are text tools: fuzzy queries (edit distance 1–2) for typos, phonetic filters for sound-alikes, synonym lists for nicknames, and analysers that strip titles.
- **Embeddings with a cross-encoder** are overkill, and worse: names carry little meaning, so "John Smith" and "John Brown" sit close together.
- **NER + fuzzy matching**, the usual approach. This is a matching problem (yes or no per name and article), not a ranking one:
  1. NER finds the PERSON mentions.
  2. Normalise them: strip titles, lowercase, expand nicknames.
  3. Fuzzy-match against the list (Jaro-Winkler, edit distance, with a threshold).
  4. Link short mentions to full ones in the same article ("Kumar" after "Ravi Kumar").

  NER's recall caps the whole system's recall.
- **An LLM with a schema** (persons, locations, …) also works, but it may "fix" a typo and hides where the name was.

**How an NER model works:** token classification. Text is labelled per token in the BIO scheme (B-PER, I-PER, O), and the standard dataset is CoNLL-2003.
- **The model:** a transformer fine-tuned with one small linear layer applied to **every** token's vector. Disaster Tweets used only the first token's vector (`<s>`) for one label per tweet. In Hugging Face this is `AutoModelForTokenClassification`, for example `dslim/bert-base-NER`.
- **Optional CRF on top:** learned scores for moving from one label to the next (O → I-PER scores low), with the best whole sequence picked by Viterbi. Start without it, and add it only if invalid sequences show up in the errors.

**To learn it:** Hugging Face LLM Course, chapter 7 ("Token classification"); spaCy's NER (`en_core_web_sm`, `en_core_web_trf`); RapidFuzz for fuzzy string matching.
