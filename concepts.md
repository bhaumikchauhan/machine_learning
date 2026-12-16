# ML concepts

Concepts that came up while working on the problems in this repo, each in a few lines: what it is, and where it came up. Mostly the ones that were new, or that I had wrong at first. The per-problem `feature_notes.md` files record the decisions column by column; this file collects the ideas behind them.

Where: **T** = [Titanic](titanic/feature_notes.md), **HP** = [House Prices](house-prices/feature_notes.md), **GMSC** = Give Me Some Credit (`give-me-some-credit/`), **CC** = [credit card clustering](credit-card-clustering/feature_notes.md), **DR** = [Digit Recognizer](digit-recognizer/feature_notes.md), **API** = [credit risk API](credit-api/README.md), **GPT** = [GPT from scratch](gpt-from-scratch/learning_notes.md) (Karpathy's "Let's build GPT", built by hand on Tiny Shakespeare), **HF** = [Hugging Face demo](hugging-face-demo/main.py) (the Hugging Face course, chapter 3: `bert-base-uncased` fine-tuned on MRPC, 3,668 sentence pairs, "do the two sentences mean the same?"), **DT** = [Disaster Tweets](disaster-tweets/feature_notes.md) (7,613 tweets, disaster or not, scored by F1), **PR** = [prompting course](prompting/plan_prompting.md) (`claude-haiku-5-5` prompted to label Disaster Tweets: 300 dev tweets from fold 0, fold 4 as the test set; lesson 8 answers questions from a frozen copy of this file's "Lessons from …" part), **LM** = local models ([plan_prompting.md](prompting/plan_prompting.md), "Next: a local open-weight model": Qwen3.5 9B and Qwen4 35B-A3B through Ollama on an RTX 4070 SUPER, 12 GB, and 32 GB of RAM), **RAGC** = questions while taking DeepLearning.AI's RAG course, **RAG** = [RAG over BioASQ](rag/feature_notes.md) (rag-mini-bioasq: 40,181 PubMed abstracts, 4,012 dev questions with their right passages; Haiku answers, Claude Code judges, retrievers compared on MRR@10 over 10 folds), **RL** = reinforcement learning course videos (Mars rover: states 1–6, rewards 100, 0, 0, 0, 0, 40, states 1 and 6 terminal; no code in this repo).

## Lessons from RAG over BioASQ

Final result: an RRF hybrid of BM25 (simple tokens) and MedCPT (each 100 deep, k = 60), its top 10 given to `claude-haiku-5-5` with a prompt to answer only from the passages, answers judged by Claude Code (Opus 5.5) against the reference. Dev (3,903 questions): MRR@10 0.866 (BM25 0.843, MedCPT 0.785). Test, scored once (686): MRR@10 0.876 (BM25 0.860); 77.6% of answers correct (95% 74.3–80.5%). On 98 dev questions: floor (memory only) 54 correct, hybrid 75, ceiling (the right passages) 83.
1. **Start from a dataset with labels when retrieval is the subject.** Building questions over my own notes turned into a prompting project (instructions, quote checks, near misses) before any retrieval ran; rag-mini-bioasq came with 4,012 questions, answers and right passages, and retrieval was compared the same day.
2. **Keyword search was hard to beat on exact terms.** Questions name drugs and genes word for word, so BM25 (0.843) beat MedCPT (0.785), a dense model trained on PubMed searches. Generating extra tokens from hyphenated terms lost (0.838): it counted one term several times.
3. **Two retrievers help when they miss different questions.** MedCPT found 113 questions BM25 missed; RRF with its defaults, nothing tuned, reached 0.866 (14.6% of the remaining gap, better on 9 of 10 folds), against an upper bound of 0.909 for a perfect pick per question.
4. **A minimum gain needs a reason that doesn't refer to the result.** "+5% relative" was a number without one; the reranker missed it at +4.99%. It was replaced by "close 10% of the remaining gap to 1.0" (a gain is harder near the top), reasoned on its own and re-applied to every decision in order; the reranker still failed, on folds (8 of 10).
5. **Retrieval carries most of the answer quality; the ceiling shows what's left.** The hybrid closed 72% of the floor-to-ceiling gap (54 → 75 of 83). The ceiling's own misses were mostly the references (pasted abstracts, references that don't answer the question), not the model: a prompt for more complete answers doubled their length and moved nothing.
6. **Read the data before tuning.** 806 passages were author lists or name lists, and for 109 dev questions every right passage was one: no retriever could find them. They were left out, with the reason written down; every keep-rule decision stayed the same.
7. **Measure the judge's noise on fixed answers.** Six passes over the same 100 answers: 94 unanimous, about 2.2 verdicts in 100 differ between two runs, so the answer prompt's ±1 changes were noise. After a judge-prompt change, every saved run was re-judged.
8. **The test confirms carry-over, not the choices.** Test 0.876 and 77.6% against dev 0.866 and 76.5%; the expectation (0.83, 71%) allowed for a drop that didn't come. That the choices were good comes from the paired dev comparisons. Cost was in the token kinds: in a judge call the 2,636 shared tokens read from the cache were 4% of the cost, the 924 written to it and never read back 55%; 100 calls ≈ 11% of a 5-hour plan session.

## Lessons from the prompting course

Final result: `claude-haiku-5-5` with a system prompt defining a real disaster (literal, current or past, for a researcher), the tweet in `<tweet>` tags, a reason-first JSON schema, no examples, no thinking. Dev F1 0.7753 (mean of 3 runs); test, fold 4 sent once, 0.7855 for $0.14 and 135 s. roberta-large scored 0.8038 on the same tweets: Claude 0.018 behind, within noise (95% interval −0.041 to +0.005).
1. **A prompt is a model.** It was built like one: an evaluation set first, one change at a time, a keep rule written before the comparisons, a test set used once. The test scored above dev, so the definition written from dev mistakes carried over.
2. **Define the task in the labels' terms.** "Is this about a real disaster?" left 68 of 300 answers undecided ("I can't verify this"): the model read "real" as "confirmed". Defining it as literal vs figurative, at any time, with a purpose that matches what the labels measure, took F1 from 0.49 to 0.76.
3. **The field generated first is the one the rest is generated after.** A label-only schema lost 0.066 F1, all in recall; a reason before the label recovered it, a reason after it didn't.
4. **Most tricks were within noise here.** Few-shot examples (4 to 40, random or hard), thinking at high or max effort and a majority vote of 3 runs all moved F1 by less than the run-to-run spread, for 2 to 4 times the cost. The order of the same 12 examples alone moved F1 from 0.731 to 0.788: an arbitrary choice dev would have fitted.
5. **Two sources of noise, and the larger is the data.** The same prompt run 3 times spread by about 0.01; which 300 tweets were drawn moved one run's F1 from 0.714 to 0.827. Comparing two prompts on the same resampled tweets cancels most of the second.
6. **Check the grader before blaming the model.** Every hallucination first reported in grounded answering was the grader's: declines it didn't recognise, corrections of a false premise, a question asking for a fact the document didn't state. Haiku 5.5 made up 0 answers in 27 unanswerable questions per prompt.
7. **Cost depends on the shape of the call.** Concurrency bought time, not money (40 tweets: 58 s with 1 worker, 4 s with 16). Caching cut a 4,800-token document's questions to 23% of the cost, but the tweet prompt (about 440 tokens) was too short to cache at all.
8. **Prompt or fine-tune.** The prompt needed no training data, only 300 tweets to measure, and gives a reason for each label; the fine-tuned model is free per prediction and slightly ahead. Start with a prompt when labelled data or a GPU are scarce or the definition may change; fine-tune when volume, cost per prediction and the last points of accuracy matter.

## Lessons from Disaster Tweets

Final result: `roberta-large` fine-tuned with the RoBERTa paper's recipe (lr 1e-5, warm-up 6%, 3 epochs), the 5 fold models × 3 seeds averaged: grouped CV F1 0.8082, Kaggle 0.84860. BERT-base 0.7981 (Kaggle 0.84033), TF-IDF + logistic regression 0.7476 (Kaggle 0.79374).
1. **Pretrained beats counted words, mostly through recall.** BERT-base gained +0.050 F1 over TF-IDF on every fold: it missed 699 disasters instead of 983, while its false alarms barely moved (562 → 626). Seven TF-IDF changes (word pairs, C, keyword, cleaning, characters, cut-off) gained at most +0.007.
2. **Measure the seed noise properly before deciding how many seeds.** 3 runs on one fold gave an sd of 0.0018, so 1 seed looked enough; 45 runs later the pooled sd was 0.0056. On 1 seed, BERT's unlucky seed 42 made twitter-roberta and the keyword look +0.004 better; on 3 seeds they were +0.0014 and +0.0028.
3. **Size helped; tweets in pretraining and extra inputs didn't.** twitter-roberta-base (+0.0014), the keyword in the text (+0.0028) and a blend with TF-IDF (+0.0013) were all rejected; roberta-large passed (+0.0101, all 5 folds), and Kaggle agreed (+0.0083).
4. **A larger model comes with its own recipe: fix it from the paper, before the run.** roberta-large at lr 1e-5 with warm-up trained cleanly in all 15 runs; trying several recipes on the same folds would have been tuning on them.
5. **Kaggle sat about +0.04 above grouped CV for all three models.** Grouped folds keep near-identical tweets together, test doesn't; the offset was the same for every model, so CV still ranked them correctly.
6. **An overconfident model dominates a plain average.** BERT put 77% of tweets below 0.05 or above 0.95, so a 50/50 blend with TF-IDF changed only about 1.5% of predictions: more precision, less recall, no F1.
7. **Some mistakes are the labels.** BERT's most confident false alarms were mostly metaphors and news-style tweets whose labels are disputed, and conflicting duplicates force errors on any model; no model change fixes those.

## Lessons from GPT from scratch

Final result: a character-level GPT, 6 blocks of 6 attention heads, 384 wide, 256 characters of context, dropout 0.2: 10,788,929 parameters, validation loss 1.4994 after 5,000 steps (best 1.4856 at step 4,500; Karpathy 1.48), 13 min 42 s on an RTX 4070 SUPER. The bigram baseline was 2.54.
1. **More weights help only with new information.** `lm_head` (5a) and a position table (5b) added weights and gained nothing, because the prediction still depended on the current character alone. 4 heads of 8 instead of 1 of 32 (6a) added no weights and gained 0.14: structure, not size.
2. **Deeper needs residuals.** 3 blocks without them did worse than 1 (2.38 against 2.23), and learned slowly from the start. With `x = x + layer(x)` the same 3 blocks reached 2.09.
3. **Regularisation is for models big enough to memorise.** Dropout at 42,369 parameters halved the gap but made validation worse (2.06 → 2.13). At 10.8 million parameters the gap still grew to 0.45 with it.
4. **Test what the model must guarantee, and test the test.** The no-peeking test (change only the last character, the other positions' logits must not move) checks the mask directly; removing the mask made it fail, so it guards something. Dropout then broke it for a reason unrelated to the mask, until `model.eval()`.
5. **Watch validation, not the last step.** Validation was flat from step 3,000 while training kept falling: the last 2,000 steps were memorising, and the final weights are worse than the best ones.
6. **Build it to understand it.** Predicting before each run, and getting it wrong (deeper is better, position helps alone, dropout always helps), showed what each piece really does.

## Lessons from Digit Recognizer

Final result: a CNN (two conv blocks, 32 and 64 filters of 3 × 3, max pooling, then 3,136 → 128 → 10), best of 30 epochs on an early-stopping set: 98.84% held-out over 5 seeds, Kaggle 0.98960. Logistic regression 91.31%, dense network 96.55%.
1. **Neighbourhoods matter for images.** A template per digit (logistic) and a dense layer see each pixel separately; filters see local shape, so the CNN cut the dense network's mistakes by more than half (290 → about 100).
2. **One run is one draw.** Network results vary with starting weights and batch order: seed before building the network, make cuDNN deterministic, and compare 5-seed averages.
3. **Size the keep rule from the noise of a difference.** Only images where two models disagree move the difference: sd ≈ √(disagreements) ÷ n. Near 99% that gave +0.3 instead of +0.5; check the disagreement count in each comparison.
4. **Don't move the rule after the result.** Early stopping (+0.38 vs +0.5), voting (+0.23) and augmentation (+0.27) were all probably real and all not kept. A procedure can change for reasons independent of a result (early stopping became the default because a fixed epoch count doesn't carry over to new networks).
5. **Choose on the early-stopping set, judge once on the held-out set.** Epochs, the voting method and the error analysis all used the early-stopping images, so the held-out 8,400 stayed for final decisions.
6. **Look at the mistakes before predicting a fix.** Many of the CNN's mistakes look like the predicted digit to a person too: no model fixes a label that disagrees with the drawing.

## Lessons from credit card clustering

Final result: k-means, k = 6, on all 17 columns (amounts logged, all scaled, MINIMUM_PAYMENTS blank = 0, `n_init=10`). Six named segments: only cash borrowers 25%, frequent instalment buyers 20%, high usage buyers 16%, moderate users 16%, cash and credit users 14%, inactive 10%.
1. **Without a target, state the goal first.** The dataset had no problem statement, so "segments for a marketing strategy" was ours, and it set how the clusters were judged: the elbow, no cluster under 1%, and every cluster getting its own name and action.
2. **The preprocessing defines "similar".** Distances follow the biggest numbers, so scaling is required; a log changes gaps from dollars to ratios. No score says which is right, so the choice is made on purpose and applied to every amount column alike.
3. **Inertia can't pick k.** It always falls. The elbow narrowed k to 6–8 softly; the profiles decided: 7 and 8 only added a tenure cluster and splits that mixed buying with cash.
4. **Profiles, in original units and medians, are the real check.** They caught a misread column (cash advance is borrowing cash, not paying in advance) and showed which splits are actionable.
5. **Test the choices that could matter, and keep the simple one when they don't.** The KNN fill moved 3.3% of customers and left the segments alike; one bad start moved 1,793, so `n_init=10`.
6. **ColumnTransformer entries run side by side, Pipeline steps in order:** fill → log → scale on one column is a Pipeline inside one entry.
7. **A second method shows which segments are solid.** Ward put 25% of customers elsewhere (predicted 5%); the distinct segments agreed (82–89% stayed), the in-between ones didn't (53–61%). A border flag from the k-means distances (nearest within 10% of the second nearest) marked 15% of customers, whom Ward moved 3× as often; most of Ward's moves still came from its different method.
8. **DBSCAN found no gaps, at any setting.** One cluster at eps 2.5 (from the k-distance curve), and no eps from 1.0 to 3.5 gave two big clusters without half the customers as noise. So the segments are useful cuts through a continuum. When a setting can't be scored, check whether the conclusion depends on it, with the overturning rule written first.

## Lessons from Give Me Some Credit

Final model: gradient boosting on the raw columns. CV AUC 0.865; Kaggle private 0.86670 (logistic regression: 0.853 CV, 0.85386 Kaggle).
1. **Pick the score for the problem.** With 6.7% defaulters, accuracy rewards "always no" (93.3%). AUC judges only the ranking; precision, recall and the cut-off come later, as a business choice.
2. **Find the impossible values first.** Codes stored as numbers (96/98 late counts, $1 incomes), a ratio that is really dollars when income is missing, utilization of 50,708. Each became a 0/1 flag plus a fixed fill, checked against the default rate.
3. **Read the setting the search picks.** C at the edge of every grid showed that AUC goes flat under a strong penalty (only the order matters), and that this frozen model couldn't use new columns.
4. **Check what the model already knows before adding a column.** Open credit lines looked strong alone, but the model already ranked those borrowers as risky; real estate loans were missed, but the tiny C blocked them.
5. **Shapes decide the model.** U shapes and steps that level off defeat one straight line per column. Boosting learned them on its own and won without any feature engineering: the opposite of House Prices, where the effects were near-straight.
6. **CV held again:** Kaggle moved by the same amount as CV (+0.012).

## Lessons from House Prices

Final model: Ridge. CV went from 0.1453 to 0.1118; Kaggle 0.12412 (rank 1,215).
1. **Decide before running.** Write the prediction and the keep rule (gain ≥ 0.1 ×100 and ≥ 80% of folds) first, compare each candidate with the version in place on the same 50 folds, and keep the simpler version on a tie. A test chosen after looking at the results is weak.
2. **The leftover guides the columns.** A group's average leftover shows what a column could fix; the spread is what it can't fix. Many of the gains came from cleaning columns (fills, merges, flags), not from adding more.
3. **Feature engineering depends on the model.** Logs, flags and merged groups took Ridge from 0.145 to 0.112, but gave boosting almost nothing (raw 0.1240, engineered 0.1234). Trees find their own thresholds.
4. **Match the model to the shape of the data.** The main effects (size, quality, age) are close to straight lines that add up, so Ridge beat boosting. A blend with a small boosting weight helped a little (0.1100 at 0.3, chosen after the fact).
5. **Some error can't be removed.** The worst 1% of houses carried 26% of the squared error, mostly unusual sales that no column can explain: a feature ceiling.
6. **Trust CV over the leaderboard.** Kaggle stayed about 0.012 above CV for both submissions, so CV ranked the changes correctly. The scores of 0 on the leaderboard are leaks.

## The leftover

**What it is.** The part of a house's price that the current model gets wrong: log(actual price) − log(predicted price), ×100 ≈ % above (+) or below (−) the prediction. The prediction comes from a model trained *without* that house (out-of-fold, as in a CV fold), so the model can't have memorized it.
- **One house** (HP, Id 494, brick face exterior): predicted $144,546, sold $155,000. Leftover = log(155,000) − log(144,546) = 0.07, so **+7**: sold about 7% above the prediction.
- **A group** (all 50 brick face houses): each house has its own leftover (+9, +17, −82, −4, +4, 0, +12, +24, …). The group's **average** is +7: on average brick face houses sell about 7% above the prediction. The **±** is how much that average could move with a different 50 houses: 2 × spread ÷ √n = 2 × 15.7 ÷ √50 ≈ ±4.
- **Average about 0:** the model already prices the group right. **Clearly away from 0** (beyond its ±): the model keeps mispricing the group in one direction, and a column for it can fix that.

**Why the average, even though single houses can be badly wrong.** A 0/1 column for a group has one weight, so it moves every house in the group by the same amount. It can't fix the −82 house without moving the +17 house too. Two houses in one group, leftovers +50 and −50:

| Shift the column applies | House A | House B | Total squared error |
|---|---|---|---|
| 0 | +50 | −50 | 2,500 + 2,500 = **5,000** |
| +10 | +40 | −60 | 1,600 + 3,600 = 5,200 |
| −10 | +60 | −40 | 3,600 + 1,600 = 5,200 |

Any shift makes one house better and the other worse by more; the best shift is the group's average. So the **average** says what a column *for that group* can fix. The spread *inside* the group needs a *different* column: one that differs between the houses of the group. Finding those is what the leftover ranking does (`plot_leftover_ranking`, `plots/leftover_ranking.png`).

**The pool example.** At $100 per sq ft, three houses without a pool (1,000–1,500 sq ft) sell for about their prediction (leftover ≈ $0); three with a pool (2,000–3,000 sq ft) sell for about $8k above it. Raw, pool houses cost $135k more, but that's mostly size: in a model that already has size, a pool column's weight is about $8k. A column's value is judged by what's left after the others, not by its raw pattern. *HP: ExterQual, OverallQual, MSSubClass, every column since.*

## Encoding

**Labels stored as numbers.** A column of numbers can still be categories: MSSubClass 20, 60, 120 are dwelling types, and 60 isn't "three times" 20. Using it as a number (scaled or not) forces one straight line through the codes. Treat it as a category. *HP: MSSubClass.*

**One-hot encoding.** One 0/1 column per category, so each category gets its own weight. Coding categories as 0, 1, 2 instead invents an order and equal distances. *T: Embarked, Pclass. HP: MSZoning.*

**Reference category.** With one-hot, one value can be left without a column: its rows have all columns at 0, so they get no weight from this column, and each other weight means "difference from the reference". Usually the most common value. For a near-constant column, a single 0/1 column for the rare value keeps the weight away from everyone else. `OneHotEncoder(drop=...)`. *HP: Street, Alley, LotShape, LandContour, LotConfig.*

**Ordered categories.** A single 0, 1, 2, 3 column with one weight forces *equal steps* between neighbouring values. Use it only when the effect really moves in equal steps; having an order isn't enough. *HP: LotShape (steps +$43k, +$32k, −$6k).*

**Merging rare categories.** A weight learned from very few rows mostly learns those rows. Merge a rare value with its most similar neighbour, after checking they really are similar. *HP: IR2 + IR3, FR2 + FR3, Mod + Sev slope.*

**Target encoding.** Replace each category with the mean of the label for that category (one column instead of many). Because it's built from the label, it leaks unless done carefully (next three entries). `TargetEncoder` in scikit-learn does both fixes. It suits many unordered categories; it gives one weight on the *raw* group means, so the steps between groups keep their raw shape, which can be the wrong shape once other columns are in (GarageCars: raw steps biggest at 2 → 3 cars, because of quality; after quality, biggest at 0 → 1). *HP: MSSubClass, GarageCars.*

**Leakage inside the training data.** If a row's own label is part of its feature value, the model learns that the column holds part of the answer, gives it too much weight, and that weight fails on test rows, whose labels are in no mean. Worst for small groups: in a group of 4, a row's own price is 25% of its value. *HP: MSSubClass. T: group fate.*

**Leave-one-out doesn't fix it; it flips it.** Leaving only the row's own label out gives (group total − own label) / (n − 1): inside a group, the cheapest row gets the highest value. The leak is reversed, not removed, and a tree can recover each label exactly. Fix: **out-of-fold** values, computed for each part of the training data from the other parts only. *HP: MSSubClass.*

**Blending (smoothing) small groups.** value = (n × group mean + m × overall mean) / (n + m). Small groups lean on the overall mean, large groups keep their own. A category never seen in training (n = 0) gets the overall mean, not 0. Leakage and unreliable small groups are separate problems with separate fixes. *HP: MSSubClass, code 150.*

**TF-IDF (text as columns).** One column per word in the training vocabulary; a tweet's value in a column is TF × IDF: how often the word appears in it (term frequency) times how rare the word is across all tweets (inverse document frequency), so "the" counts for little and "derailment" for a lot. Each row is then scaled to length 1. Word order is lost ("bag of words"): it sees *which* words, not their meaning in context, so "my mixtape is fire" and "the forest is on fire" share their key word. The vocabulary and the IDF are learned from data, so the vectorizer goes in the Pipeline and is refitted inside each fold. *DT: about 20,000 columns for 7,613 tweets; with logistic regression, validation F1 0.748 against 0.60 for "always disaster".*
- **n-grams:** `ngram_range=(1, 2)` adds every pair of adjacent words as a column ("on fire" apart from "is fire"): a little word order back. A tweet of *n* words fills *n* words, *n* − 1 pairs, *n* − 2 triples. Each longer n-gram is rarer, so most new columns appear in one tweet only.
- **`min_df`, `sublinear_tf`:** `min_df=2` drops columns found in fewer than 2 training tweets. `sublinear_tf=True` replaces a word's count in a tweet by 1 + log(count) (3 → 2.1), so repeats count for less; it only matters where words repeat.

**Adding columns can make a model worse.** The model could give the new columns a weight of 0 and be back where it was, but training doesn't know which columns will hold on new rows: a rare column that happens to fit a few training rows gets a weight, and those weights misfire on new rows (train up, validation down). With TF-IDF there's a second cost: each row is scaled to length 1, so more entries per row means smaller values for the useful words, whose weights must then grow against the penalty. *DT: word pairs, 21,637 → 90,133 columns (80% in one tweet), train F1 0.859 → 0.878, validation 0.748 → 0.728, false alarms up.*

## Missing values

**"Missing" can mean "none".** Some columns use NA for "the house has none" (no alley, no pool, no garage). pandas reads the text "NA" as a missing value by default, so it looks unknown. Replace it with an explicit value such as "None". *HP: Alley.*

**Missing can carry information, or not.** Check whether rows with a missing value differ from the rest: a missing Cabin went with lower class, a missing LotFrontage didn't go with a different price. If it carries information, a 0/1 "missing" flag can capture it. *T: Cabin, Age. HP: LotFrontage.*

**Flag plus a fixed fill.** With a 0/1 flag in a linear model, the fill value for the flagged rows barely matters: they all get the same income part, the flag's weight learns the rest, and only the sum counts (fill $5,000: −0.5 + 0.8; fill 0: 0 + 0.3; both +0.3). A fixed number needs no fitting, so nothing to do out of fold; a median does. Codes stored as impossible numbers (96/98 as a count, $1 as an income) are treated the same way. *GMSC: LateCountsCoded, IncomeNotReported, UtilizationInvalid.*

**Capping for a straight line.** A linear model gives a column one slope. Values far out where the effect stops rising stretch that line and bend the weight for the ordinary rows, so cap where the effect stops. A number is a position on the line, not a group. *GMSC: utilization capped at 2, not 10.*

**Filling from related columns.** Fill a missing value from columns that predict it: age from title, frontage from lot size and lot shape, zone from neighbourhood. Check the relationship holds for the rows being filled (cul-de-sac lots are narrower for their size). *T: Age. HP: MSZoning, LotFrontage.*

**Leaking labels vs leaking features.** A fill computed from features only (mean age per title) can use all rows, even test rows: no label is involved. A value computed from the label (survival rate, mean price) must use training rows only. *T: fill before the split.*

**Options for missing values in trees.** Fill + flag, sentinel value (−1), or leave NaN (scikit-learn trees can route missing values at each split). A single fill value creates a spike that a tree can split around. *T: Age for trees.*

## Transforming and scaling

**Log transform.** For a lopsided (skewed) column, log turns equal *ratios* into equal steps (5k → 10k is the same step as 50k → 100k). It spreads out the bulk of the data and stops a few huge values from driving a straight-line fit. It changes the shape; scaling doesn't. *HP: LotArea.*

**Log of the target.** A model minimizes squared error on whatever y it's given. On raw prices, a $50k miss counts the same on a $100k and a $500k house, so expensive houses dominate the fit; on log prices, errors are relative (a 10% miss counts the same everywhere). Fitting log(y) also matches a metric scored on log prices, turns multiplicative effects (quality adds a %, not a fixed $) into additive ones a linear model can learn, reduces skew, and can never predict a negative price. Predict, then exp() back for the submission. *HP: SalePrice.*

**Scaling.** Changes a column's units, never its shape. Standardization (`StandardScaler`): (x − mean) / sd, the usual choice for linear models. Min-max (`MinMaxScaler`): to 0–1, sensitive to one extreme value. "Normalization" can mean either; scikit-learn's `Normalizer` is different again (each *row* to length 1). Order: transform, then scale. *HP: LotArea.*

**Why scale.** A penalty (Ridge, Lasso) charges every weight's size equally. A column in thousands needs a tiny weight and a 0/1 column a big one for the same effect, so the penalty would hit them unequally. Plain least squares, with no penalty, gives the same predictions with or without scaling: change the units and the best weight changes to match (weight 10 per sq ft = weight 10,000 per thousand sq ft). *HP: LotArea.*

**ColumnTransformer runs side by side, Pipeline runs in order.** A ColumnTransformer entry is (name, step, columns): every entry gets the *original* columns and the outputs are placed next to each other. A Pipeline step is (name, step): each step gets the previous step's output. So "fill, then log, then scale" for one column is a Pipeline inside one ColumnTransformer entry, and each column belongs to exactly one entry. Separate entries for fill, log and scale on the same column give three copies, two of them still blank. Columns not named in any entry are dropped. *CC: KMeans "Input X contains NaN"; then 25 columns instead of 17. GMSC: flags dropped until a passthrough entry was added.*

## Statistics

**Uncertainty of a rate.** An observed rate p from n rows varies around the true rate by about ±2 × √(p(1 − p) / n) (95% of samples). Halving it takes 4 times the rows. It fails for tiny n or p = 0 or 1 (3 of 3 gives ±0); then compute directly: 3 of 3 survivors is still 12.5% likely at a true rate of 50%. *T: min_samples_leaf.*

**Uncertainty of a mean.** *When to use it:* whenever a decision rests on a group's mean or on the gap between two groups' means: whether a category is reliable enough for its own weight, whether two categories can be merged, whether a gap is real or chance. *What it tells:* if the gap between two groups is smaller than their uncertainty, the data can't tell them apart, so a separate weight would mostly learn noise; merge them (or don't trust the gap). If the gap is several times the uncertainty, it's probably real (though it can still come from other causes). Severe vs moderate slope: gap $8k, Sev uncertainty ±$48k, so merged. Small groups have large uncertainty, which is why they're the ones to merge or blend. *Not to confuse:* the uncertainty is not how far the group is from the overall mean (that's the gap being tested). It's how much the group's *own* mean would move with a different sample of its houses: BrDale is $77k below the overall mean, but its 16 townhouses are so alike ($83k–$125k) that any 16 would average within about ±$7k of $104k. *How:* ±2 × sd / √n, where sd is the spread of single rows around the mean. Averaging n independent rows divides the variance by n, so the sd of the mean (the *standard error*) is sd / √n; the mean of a sample is roughly normally distributed, so about 95% of samples land within 2 standard errors of the true mean. Severe slope: sd $86.7k, n = 13 → $86.7k / 3.61 = $24k → ±$48k. Rough for small n (the 2 should be about 2.2 at n = 13, and the sd itself is uncertain). The rate formula is the same idea: a rate is the mean of 0/1 values, whose sd is √(p(1 − p)). Code 20 (536 houses): ±$6.8k. Code 40 (4 houses): ±$76k. Six gravel-road houses: about ±$50k. *HP: MSSubClass, Street, LandSlope.*

**Other causes (confounding).** A gap between groups may come from what the group members have in common, not from the column itself: irregular lots sell for more because they're newer and bigger, cabins went with 1st class. Another column may already carry it. *T: Cabin, Ticket. HP: Street, LotShape, LandContour, LotConfig.*

**Checking what other columns explain.** "The other columns will handle it" can be checked: fit a simple model without the column (quality, size, age), and look at the mean leftover error (residual) per group. If a group's leftover is still clearly away from 0 (beyond its uncertainty), the other columns don't explain its gap and it needs its own weight. Leftover = actual − what the other columns predict; a group's average leftover is roughly what its own weight would still have to learn. Veenker sold for about 10% more than NAmes after quality, size, age and lot size were counted. Houses near parks looked $33–53k dearer, but their leftover was about 0: they're just bigger and better. Careful when a group sits entirely inside a group of the other column (every duplex is MSSubClass 90): subtracting the MSSubClass group average makes its leftover 0 by construction, which is not evidence. The real test is the part that varies *within* the other column's groups (inside vs end townhouses within the same PUD code). *HP: Neighborhood, Condition1/2, BldgType.* The shape of a column's effect can change too: OverallQual's raw steps were even (+21–35% per level), but the steps left in the model were small and uneven (+22% at the bottom, +7% in the middle, +11–14% at the top), so one-hot beat a single number column. *HP: OverallQual number vs one-hot.* **Simple example:** at $100 per sq ft, three houses without a pool (1,000–1,500 sq ft) sell for about their prediction (leftover ≈ $0), and three with a pool (2,000–3,000 sq ft) sell for about $8k above it. Raw, pool houses cost $135k more, but that's mostly size; in a model that already has size, the pool's weight is about $8k.

**Same evidence, same decision.** Two groups whose gaps are about the same size relative to their uncertainty should be treated the same way, both merged or both kept. Reasons like "it's the same kind of thing as X" or "I'd expect an effect" are expectations, not evidence. Feedr (−0.04 from Norm) and PosN (+0.03), both within their uncertainty. *HP: Condition1/2.*

**Compare like with like.** "98% of big lots are RL" (any neighbourhood) and "78% of IDOTRR is RM" (any lot) answer different questions, and neither describes a big lot in IDOTRR. Look for rows that match *both* conditions. *HP: MSZoning fill.*

**A single feature can have a big effect.** Living area or overall quality can move prices by hundreds of thousands. What makes a gap unreliable is few rows or other causes, not the size of the gap. *HP: Street.*

## Linear models

**One weight per column, shared by everyone.** A linear model adds weight × value for each column, with the same weight for every row. If an effect differs between groups, it needs its own column (an interaction), or the weight learned from one group is applied to another. *T: is_male_adult, group fate for women and boys only.*

**Additive on the log-odds scale.** Logistic regression adds weights in log-odds, so without interactions the class effect is the same for men and women. *T: Pclass interaction.*

**Polynomial features (not tried).** A squared column lets a linear model bend while staying linear in its weights: risk = w₁ × lines + w₂ × lines² + b is a U when w₁ < 0 and w₂ > 0. `PolynomialFeatures` adds them (also products x × y, which are interactions). Catches: x² of a skewed column explodes, so cap or scale first; the curve keeps rising past the data (extrapolation); and many new columns need regularization. Flags, caps and bins are the hand-made alternative; trees learn the shape without any of this. *GMSC: open credit lines and real estate loans were U-shaped; we used flags and caps, then boosting.*

**Dates and ages in a linear model.** "Today − year" is the year flipped and shifted: same predictions, only the weight's sign changes. Age at sale (YrSold − YearBuilt) does differ, but a single age weight can't express a market trend: a later sale makes the house "older", which lowers its price. A market effect needs its own column (YrSold), and should be checked first: Ames prices were flat 2006–2010 (yearly leftovers within ±0.02), not +5% a year. *HP: YearBuilt, YrSold.*

**Least squares and outliers.** Minimizing *squared* error lets one far-off row pull the line: an error of $463k squared outweighs hundreds of ordinary rows, and a row at the far end of the x-axis tilts the line most. Two houses of 1,460 moved the price-per-sq-ft slope by 7%. *HP: Ids 524, 1299.*

**Overlapping (correlated) columns.** They don't cause underfitting. The model can't tell which column deserves the credit, so it splits the weight between them, sometimes unstably. Predictions usually stay fine; the weights become hard to read. Ridge spreads the credit. Overlap is a keep-or-drop question, not an encoding question. *HP: LotShape, LandSlope vs LandContour.*

**Near-constant columns.** A column that is one value for 99.6% of rows can only change the predictions of the few rare rows. A single weight learned from 6 rows can still overfit them; coding the common value as 0 keeps that away from everyone else. If no test row has the rare value, the column can't help at all: drop it. *HP: Street, Utilities.*

## Regularization, bias and variance

**Regularization direction.** λ is the penalty strength. scikit-learn's `LogisticRegression` uses `C = 1 / λ`: a *larger* C means *weaker* regularization. Ridge and Lasso use `alpha`, which is λ itself. *T: logistic regression settings.*

**The reference category under a penalty.** Without a penalty, the choice of reference changes only what the weights mean; predictions are identical. With a penalty (Ridge), every one-hot weight is pulled towards 0, and 0 means "priced like the reference", so each group's prediction is pulled towards the reference's level, roughly (n × group mean + λ × reference mean) / (n + λ): the blending formula, with the reference as the anchor and λ as m. Big groups barely move; small groups move a lot, towards whichever group is the reference. Choose a large, typical group, or keep a column for every value (with a penalty there's no "dummy variable trap"), so that the pull goes towards the intercept instead of one particular group. *HP: Neighborhood.*

**How much a small group keeps under the penalty.** For one 0/1 column for a group of n houses whose average leftover is r, Ridge minimizes (squared leftovers of the group after adding w) + α × w², which gives w = n / (n + α) × r: the group keeps n / (n + α) of its correction, the rest is pulled back to the reference (w = 0). At α = 6: 4 houses keep 40%, 14 keep 70%, 100 keep 94%. Scaling a 0/1 column makes its weight small for the same correction, so the penalty barely touches it. *HP: scaling all 0/1 columns made RidgeCV raise α from 6 to 25 and scored slightly worse (0.1120 vs 0.1118): the small groups' corrections need holding back.*

**Underfitting (bias) vs overfitting (variance).** Underfitting: too simple for the pattern, so training and validation are both low and close together. Overfitting: learns the training rows' quirks, so training is high and validation clearly lower. Diagnose by comparing them. Regularization fights overfitting; for an underfitting model it can only help by being weakened. *T: logistic regression (0.830 training, 0.827 validation). HP: the 4-column straight line has RMSE 0.1609 on its own houses and 0.1611 in CV (4 weights, no gap); the baseline has 0.1402 and 0.1453 (about 40 weights, small gap). The gap grows with the number of weights relative to the number of rows.*

**More columns than rows: the penalty decides what's memorised.** With more columns than rows, a linear model can nearly separate its own training rows: a word used in one tweet only identifies that tweet, and a big weight on it gets that tweet right, with no understanding involved. The penalty stops it: a big weight that fixes one row isn't worth its cost, one that fixes dozens is. So the model learns mostly from what many rows share, which is why it generalises, and why training scores stop short of 1.0. A larger C (a weaker penalty) lets it memorise more: training up, validation up or down. *DT: TF-IDF, about 20,000 columns, 7,613 tweets, C = 1: train F1 0.859, validation 0.748. Guessed 0.73 and 0.70: the gap (0.11) was the bigger miss.*

**Learning curve.** Train and validation score against the number of training rows (10% … 100% of each fold's training part, scored on the same validation folds). Validation still rising at 100%: more rows would help. Flat: the method has got what it can from this kind of data. Gains usually come per *doubling* of the rows, so each extra row is worth less. It separates two limits that step-by-step tuning can't tell apart: the settings (nothing left to tune) and the amount of data (more would help). *DT: still rising, about +0.03 F1 per doubling (0.720 at 3,044 tweets, 0.747 at 6,089), after 7 setting changes gained nothing; predicted flat.*

**Feature ceiling.** When rows with identical inputs have different outcomes, no model can get them all right. Titanic's 11 features made 43 passenger types and capped accuracy at 0.838. When different model types stop at the same score, the limit is the information in the features. *T: error analysis. HP error analysis: abnormal sales ("trade, foreclosure, short sale" in one value) are right on average once they have a column (leftover −0.3), but spread twice as much as normal sales (sd 19 against 9); the data can't tell a foreclosure sold at half price from a trade at market price, so those errors stay.*

## Trees

**Decision tree.** Splits on thresholds (`Age <= 6.5`), with different thresholds in different branches, so curved effects and interactions are no problem. `min_samples_leaf` limits how small a leaf can be: a small leaf can learn the wrong rule by chance. *T.*

**Regression tree.** A leaf predicts the **average** target of its training rows (one number for a group: the average gives the smallest squared error). A split is chosen by trying every column and threshold and keeping the one with the smallest total squared error, each row measured against its own side's average: the sides should be as alike inside as possible (`criterion='squared_error'`, the regression counterpart of Gini purity). Example, 4 houses (800 sq ft $100k, 1,000 $120k, 2,000 $250k, 2,200 $270k): no split 22,900; size ≤ 900 13,267; **size ≤ 1,500 400** (sides average $110k and $260k); size ≤ 2,100 13,267. *HP: before the tree model.*

**Feature engineering for trees.** A split only uses the order of a column, so anything that keeps the order changes nothing: no log of input columns, no scaling (and no weights, so no penalty to balance). No one-hot reference levels either (nothing pulls groups toward a reference), and `min_samples_leaf` mostly replaces merging small groups; uneven steps are no problem. **The log of the target still matters:** the tree minimizes squared error, and in dollars a 20% miss on a $500k house ($100k) counts 25 times as much as on a $100k house ($20k); in log price both are about 0.18. **What does help trees: columns that combine columns.** A split looks at one column at a time, so a sum, difference or ratio of two columns takes a staircase of splits on both, while one new column does it in a single split. Examples: total area (above ground + basement), age (year sold − year built), debt / income. Fixing wrong values (a garage built in 2207) helps any model. *HP: before the tree model; the engineered columns (mostly logs, flags and merges) gave boosting almost nothing (0.1234 against 0.1240 raw). The in-between option, raw columns plus a few combined ones, wasn't tried.*

**Random forest.** Averages many trees, each trained on a bootstrap sample of rows, with a random subset of columns per split. It reduces variance (overfitting) but can't add information the columns don't have. *T.*

**Gradient boosting.** Trees are built one after another: tree 1 predicts the target; tree 2 is trained on tree 1's **leftover**; tree 3 on what trees 1 and 2 together still get wrong, and so on. The predictions are **added** (tree 1 + tree 2 + …), each correction scaled down by the **learning rate** (for example ×0.1): many small steps generalize better than a few big ones. Example: A $100k, B $150k, C $300k; tree 1 predicts 125, 125, 300; leftovers −25, +25, 0; tree 2 learns exactly those, and the sum is right. Unlike a random forest (independent trees, averaged, mainly fixing overfitting), boosting mainly fixes underfitting, step by step. XGBoost is gradient boosting; weighting the wrongly predicted examples is AdaBoost, an older method. *HP: before the tree model.*
- **The learning rate** is one number for the whole model: every leaf of every tree is scaled by it. Leaves differ in their value (the average leftover of their rows). `l2_regularization` does treat leaves differently: it shrinks each leaf's value by n / (n + λ), the same formula as Ridge's pull on small groups (default 0, off).
- **Number of trees:** the training error keeps falling with every tree (a leaf's average leftover is the value that minimizes its group's squared error, even if single rows get worse). The validation error falls, reaches a lowest point, then rises, as later trees fit noise. **Early stopping** holds back part of the training data and stops adding trees once it stops improving. A smaller learning rate needs more trees but usually reaches a slightly lower point.

**Trees on a straight-line effect.** A tree turns a steady rise into a staircase: each step is one leaf's average, and with `min_samples_leaf` 20 a step needs at least 20 houses. Ridge draws the line with one weight. When most effects are close to straight lines and add up (size, quality, age), and the data is small, the linear model wins; trees win when effects bend, depend on each other, or the columns aren't prepared. Fill values are a smaller issue: a tree can split a filled value (missing MasVnrArea = 0) away from the real ones, but it can't tell them apart from real zeros; left as missing, a tree can send them to their own side. *HP: boosting 0.1234 against Ridge 0.1118 on the Ridge columns.*

**Leaderboard leak.** A score that is far too good usually means the answers were available, not that the model was better. House Prices' test houses come from the public Ames dataset (De Cock, 2011), which includes their sale prices, so a submission of the real prices scores 0. Honest scores on this competition are around 0.11 to 0.12; compare with those, and with your own CV. *HP: entries at 0 on the leaderboard.*

**Blending.** Average two models' predictions: (1 − w) × model 1 + w × model 2. Where the two are wrong in different directions, the errors partly cancel. Example: actual 12.0; Ridge says 12.1, boosting 11.95; the 70/30 blend says 12.055, closer than either. A weaker model still helps with a small weight; with too much weight it pulls the blend toward its own error. Choosing w on the validation folds flatters it, like any setting chosen there. With several models, the same idea applies with one weight per model. **Stacking** learns the weights: a simple model (often a linear one) is fitted on the models' out-of-fold predictions, which is the honest way to choose them. *HP: Ridge 0.1118, boosting 0.1240; 50/50 0.1116, 70/30 0.1100.*

**Validation curve.** Score against one setting (such as `min_samples_leaf`). Try values on both sides of the best, reaching both the overfitting and the underfitting end, in doubling steps. *T: values 2, 5, 10, 20, 40, 80.*

## Evaluation

**Accuracy with uneven classes; precision and recall.** With 6.7% defaulters, always saying "no default" scores 93.3% accuracy and catches nobody. Accuracy counts both mistakes as equal, but a missed defaulter (the loan is lost) usually costs a bank far more than a wrongly declined good borrower (the interest is lost). **Recall** is the share of real defaulters the model catches; **precision** is the share of flagged borrowers who really default. Example, 1,000 borrowers with 67 defaulters: model X flags 10, all real (accuracy 94.3%, recall 15%, precision 100%); model Y flags 150, of whom 50 are real (accuracy 88.3%, recall 75%, precision 33%). The bank prefers Y despite its lower accuracy. *GMSC: before the first model.*
- **Confusion matrix:** TP (flagged, defaults), FP (flagged, doesn't), FN (not flagged, defaults), TN (not flagged, doesn't). Precision = TP / (TP + FP), recall = TP / (TP + FN), accuracy = (TP + TN) / all.
- **The cut-off:** a classifier outputs a probability, and the cut-off turns it into yes/no. X and Y can be the same model: a high cut-off flags few borrowers (precision up, recall down, like X); a low cut-off flags many (recall up, precision down, like Y). Choosing the cut-off is a business decision about what each mistake costs.

**AUC.** The chance that a random positive gets a higher probability than a random negative; it uses only the order of the probabilities, so it needs no cut-off. Example: defaulters at 0.9 and 0.3, good borrowers at 0.4, 0.2 and 0.1: 5 of the 6 pairs are in the right order, so AUC = 0.83. 1.0 means every positive ranks above every negative; 0.5 is a coin flip; "always no" gives everyone the same probability and scores 0.5, despite 93.3% accuracy. *GMSC: the Kaggle score.*
- **AUC ignores the scale:** halving every score (4, 2, 1 → 2, 1, 0.5) keeps the order, so AUC stays the same. A very strong penalty that shrinks all weights together therefore leaves AUC flat, and tuning C by AUC can end at the edge of any grid. *GMSC: inner AUC 0.8223 for every C from 1e-09 to 1e-05.*

**F1.** The harmonic mean of precision and recall, 2PR / (P + R), for one class: it's high only when both are. The metric decides which trivial model looks better. With a share *p* of positives, "always yes" has precision *p* and recall 1, so F1 = 2*p* / (1 + *p*); "always no" flags nothing, so recall is 0 and F1 is 0, however high its accuracy. *DT: p = 0.43, so "always disaster" scores F1 0.60 and accuracy 0.43; "always not disaster" scores F1 0 and accuracy 0.57.*

**A chosen setting at the edge of the grid.** The best value may lie beyond it: extend the range until the best is inside, or until the score is flat (then any value there is equivalent). *GMSC: C at the smallest value in every fold.*

**Cross-validation.** Split the working data into folds; each fold takes a turn as validation while the others train. Repeating it with different shuffles (10 × 5 = 50 folds) averages out lucky folds. A fixed seed means two versions are compared on the same folds. Fold-to-fold scores varied by about ±0.03, so small gains in one run may be luck. *T.*

**Duplicates: group them into one fold.** A row whose copy is in the training part is scored on memory, not on what the model learned, so CV comes out optimistic, and a change that only memorises better (keeping every rare word) looks like a gain. Give each row a group key and keep each group in one fold (`StratifiedGroupKFold(..., groups=key)`). Copies are often not identical: match on a normalised key. Grouping changes how models are measured, not the submitted model (that still fits on all the rows). The folds stay just as balanced as long as most groups are single rows: the splitter places the blocks, then evens out the rates with the singletons. *DT: retweets differ only by their `t.co` link, so the key is the text without URLs, case and extra spaces; 12.7% of rows repeated; disaster rate per fold 42.94–42.98% grouped against 42.94–43.01% plain.*

**Save the folds.** Each row is in the validation part of exactly one fold, so one column, the fold number per id, describes all the splits (the training part is every other fold). Save `id, fold` to a CSV; later read it, merge on `id` so the rows line up with the data, and pass `PredefinedSplit(test_fold=df["fold"])` as `cv=`. Two different models (or two sklearn versions) are then scored on exactly the same splits. Checks when building it: no fold left at −1, no group on both sides of any fold. *DT: `folds.csv`, for TF-IDF now and the transformer later.*

**A trivial model through the CV first.** Before any real model, run one whose score you can work out by hand (`DummyClassifier(strategy="constant", constant=1)`). If the CV prints that number on every fold, the folds, the scoring and the printing are right; a real model's surprises are then about the model. *DT: F1 0.6011 = 2 × 0.4297 / 1.4297, sd 0.0001.*

**Compare fold by fold (paired).** Like two runners timed on the same 50 routes: hilly routes slow both, so judge by who wins on each route, not by how much each runner's times vary. A fold's score depends mostly on which hard houses landed in it, and that hits both models alike. So compare the two models' scores fold by fold: the differences vary far less than the scores themselves. *HP: fold scores ±0.94 (×100), fold-by-fold difference ±0.12.*
- **How noisy a fold's difference is depends on how many predictions change.** A change fixes some rows and breaks others; the net is a small difference of two large counts, so it varies by about ±√(rows that changed) by chance. A fold that keeps losing may just be at the unlucky end, not a special kind of row; and studying one validation fold to design a change for it fits the change to that fold. *DR: √disagreements ÷ n. DT: keyword flipped about 150 tweets per fold each way (±12 by chance); fold 1 net −21.*

**Choosing the cut-off inside CV (`TunedThresholdClassifierCV`).** A wrapper around a classifier: in `fit`, each inner CV split gives a curve of the score (say F1) against the cut-off, from probabilities of a model that didn't train on those rows; the curves are averaged and the peak becomes `best_threshold_`; then the classifier is refitted on all the rows it was given, and `predict` says 1 when the probability ≥ `best_threshold_`. Choosing on the training rows' own probabilities would use over-confident numbers; choosing on the validation rows makes the score optimistic. Nested in `cross_validate`, each outer fold chooses its own cut-off (groups routed to the inner CV as for C). A cut-off moves the balance of precision and recall; it adds no information. *DT: 0.45–0.47 in every fold, on a flat top, +0.004.*

**F1 can rise while accuracy stays the same.** F1 has no true negatives in it. A change that swaps true negatives for true positives (predicting the positive class more often) leaves accuracy flat and raises F1 when recall is the weaker side, which is what lowering the cut-off does. So part of a change's F1 gain can be a shift in balance rather than new information. *DT: keyword swapped 85 TN for 85 TP, accuracy 0.7971 both, F1 +0.007.*

**Repeating columns add little.** A column's gain is what it adds that the model doesn't already know. A column that explains a lot on its own can add almost nothing if another column already says it. *HP: ExterQual ranks top 3 alone, but adds 0.05 (×100) on top of OverallQual. TotalBsmtSF, information the model didn't have, adds 0.78. LotShape adds 0.00: irregular lots are mostly newer and bigger, which Age, LotArea and GrLivArea already say.*

**Test set once.** The held-out test set is scored once, at the end. Choosing models on it makes it a second validation set and its score optimistic. Running the same setup again isn't choosing; picking the run you like is. *T. PR: fold 4, sent once in lesson 10; combining Claude with roberta-large can't be tried on it, because the combination would be chosen on the test results.*

**Kaggle's test set is the holdout.** A competition keeps the test labels hidden and returns only a score, so it does the holdout's job without costing any labelled rows: all of train goes to CV. It is also the more honest check: a local holdout cut from the same file shares that file's quirks. *T: CV 0.841, local holdout 0.838, Kaggle 0.787. GMSC and DT: no local holdout.* A local holdout earns its place when no one keeps hidden labels for you (a work project, a dataset without a test set).

**Overfitting the leaderboard.** Submitting never changes a model's weights, but choosing does: keep a change because its Kaggle score rose and the choice is fitted to the test set, which becomes one more validation set, optimistic like the others. With a few thousand test rows, gains of a few thousandths are chance. So choose on CV, submit only at milestones, write the expected score first, and never keep or drop a change because of its Kaggle score. *DT: 3,263 test tweets. GMSC: expected 0.865, got 0.8667.*

**Keep rule, written first.** Decide the rule for keeping a feature (minimum gain, share of folds won) *before* looking at the result, and write down any change to it without referring to the result. Adjusting the rule after seeing the result is how you fool yourself. For a targeted feature that can only fix a few errors, consistency across folds is the better test than a fixed gain. *T.*
- **Folds won can be luck:** for a change with no effect, each fold is a coin flip; with 5 folds, winning at least 4 happens 6 times in 32 (19%), all 5 once in 32 (3%).
- **Judge the differences, not the scores:** a hard fold (low for every model) makes the mean *score* noisy, but cancels in the fold-by-fold *difference*. Don't drop it: its rows are real, and a change that helps (or hurts) the hard rows shows there. *DT: fold 0 at 0.725 against 0.749–0.757; rule: all 5 folds won and mean F1 gain ≥ 0.008.*

**Bootstrap: how much does a score depend on the rows drawn?** Resample the n evaluation rows with replacement (n draws, so some rows twice, some not at all), recompute the score, repeat 2,000 times; the middle 95% of those scores is a 95% interval. It measures the noise of a small evaluation set without new labels. *PR: one run on 300 dev tweets, F1 0.714 to 0.827, about 12 times the spread between runs of the same prompt.*

**Paired bootstrap.** To compare two systems, resample the **same** rows for both and keep the difference of their scores each time, as with fold-by-fold comparison: a hard sample lowers both and cancels in the difference. The answer is the share of resamples the new system wins, and an interval for the difference; if the interval includes 0, the gap isn't shown to be real. *PR lesson 7: reason first beat label only in 99.2% of resamples; lesson 10: Claude minus roberta-large −0.018, 95% −0.041 to +0.005, Claude ahead in 5.7%.*
- **A keep rule needs both sources of noise:** with a model that answers differently between runs, the mean gain must exceed both setups' run-to-run spreads added, **and** the new setup must win at least 90% of paired resamples for every pair of runs. One pair can win by luck: thinking high → max won 99.8% on one pair and 34% and 77% on the others. *PR lesson 7.*

**Setting the minimum gain.** A keep rule's two conditions do two jobs: winning most folds rules out **chance**; the minimum gain asks whether the change is **worth having**, a question about use, not statistics. Write the reason next to the number, both before any run.
- **Measure the gain against the remaining gap, not the current score.** A relative gain is harder near the top of the scale (65% → 70% on an exam is easier than 95% → 100%). "Close 10% of the gap to 1.0" asks +0.035 at 0.65 and +0.015 at 0.85; "+5% relative" asks +0.033 and +0.043: three times as much near the top.
- **Anchor "worth having" in something countable:** questions that gain a right passage in first place (1% of 3,912 is 39), whether the answers would move beyond the judge's noise, or the cost the change adds (compute, latency, money). A free change only has to clear chance and a small usefulness bar.
- **The rule decides the outcome, so it's fixed first.** *RAG: "+5% relative" was set with no reason behind it; the RRF hybrid gained +2.7% (0.841 → 0.864) on 9 of 10 folds and was rejected. "Close 10% of the gap" (+0.016) would have kept it, which is why the rule can't be changed after seeing the result.*

**Rule of three.** 0 events in n trials doesn't mean a rate of 0: the 95% upper bound is about 3/n. *PR: 0 hallucinations in 27 unanswerable questions, so the true rate could still be up to about 11%.*

**Pipeline inside CV.** Anything learned from data (a scaler's mean, the one-hot levels, target-encoding means, a chosen alpha) must be learned from the training part of each fold only. Put every such step in one `Pipeline` (with a `ColumnTransformer` to send each column to its own step) and pass the pipeline to `cross_validate`, which copies it and refits all of it per fold. Fixed rules that need no data (log, merging levels, filling one known Id) can be done once beforehand. Don't stratify the folds for a continuous target: stratifying needs classes. *HP: baseline.*

**Tuning inside CV (nested).** `RidgeCV` tries a list of alphas on the training part it's given (with a fast leave-one-out shortcut) and keeps the best. Inside a pipeline inside `cross_validate`, each outer fold picks its own alpha without seeing its validation part, so the outer score stays honest. Picking alpha on the outer CV score itself and reporting that same score would be optimistic. Check that the chosen alphas aren't at the edge of the list; if they are, widen it. *HP: baseline, alpha 0.4–0.8 from 0.001–1000.*
- **The inner CV needs the same grouping as the outer one:** with copies split across the inner parts, a weak penalty is rewarded for memorising them and the inner CV picks it. scikit-learn passes groups down with metadata routing: `sklearn.set_config(enable_metadata_routing=True)`, an inner `StratifiedGroupKFold`, and `cross_validate(..., params={"groups": groups})`; each outer training part's groups reach the inner splitter. Pass `params` only to a model that asks for them, or routing raises an error. `LogisticRegressionCV` takes `Cs` (a list), and the chosen value is `C_[0]`. *DT.*
- **A plateau:** the tuner maximises the inner validation score, not the train–validation gap. If the score is flat over a range of settings, the chosen value inside it is noise and tuning gains nothing. *DT: C 3–10 chosen, train F1 0.859 → 0.948, validation +0.004; the extra weights sit on words found in one training tweet, which new tweets almost never contain.*

**A decision depends on the other columns.** A comparison is made on a particular model; when columns are added or dropped, the result can change. Comparisons made before a big change may need re-running. *HP: OverallQual one-hot beat a number column by 0.05 (×100); with TotalBsmtSF added, the edge was gone (0.00) and the simpler number column was kept.*

**Simpler version as current.** In a comparison, the version with fewer columns is the current one, so close calls go to the simpler model and every extra column has to earn its place, like a new column does. *HP: keep rule.*

**Extrapolation is not overfitting.** Overfitting: the model learned quirks of its training rows, seen as a clear gap between the error on its own rows and in CV. Extrapolation: a row outside the training range; a linear model continues its straight lines where there's no data to say whether they still hold (timing a runner up to 10 km and assuming the same pace for a marathon). A guard: clip each numeric test value to the training range before predicting. *HP: Id 2550, basement 5,095 sq ft vs training max 3,206, predicted $1.1M, $695k clipped; own houses 0.1198 vs CV 0.1236, so no overfitting.* **Trees don't extrapolate:** every prediction is a leaf average of training rows, so beyond the training range a tree stays flat at the values it has seen (no prediction above the most expensive training house). That's built-in clipping, helpful for a house like Id 2550, but a limit when a trend really continues beyond the data (bigger houses still pricier, prices rising each year).

**Compare with the base rate.** In a selection (the worst-predicted houses, say), a value being common is only a pattern if it's more common than in all the data. *HP error analysis: RL is 67% of the 15 worst houses but 79% of all houses, so no pattern; commercial zone (C) is 27% of the worst but 0.7% of all, and abnormal sales 47% against 7%: patterns.*

**Outlier removal and CV.** Removing hard rows from the validation folds too makes scores look better just because the hard rows are gone. To measure whether removing them helps, remove them from the training part of each fold only. *HP: Ids 524, 1299.*

**When to stop.** Signals: clearly above a simple baseline; much of the remaining error is chance (same inputs, different outcome); different models agree; gains below the fold noise; and validation wear: every comparison made on the same rows makes the CV score a little more optimistic (multiple comparisons). *T.*

## Clustering

**Distances need scaling.** k-means groups customers by distance, summed over all columns, so the column with the biggest numbers decides. Purchases $1,000 against $1,100 and frequency 0.1 against 0.9: distance √(100² + 0.8²) ≈ 100, all from dollars, though the frequency gap is the largest possible. After StandardScaler (gaps in sd: 0.05 and 2.0) frequency decides. *CC.*

**Outliers grab clusters.** k-means minimises the sum of *squared* distances, so one customer 22 sd from the rest adds 484 against about 1 for a typical one. Giving them their own centre cuts the total more than splitting hundreds of ordinary customers, so a cluster gets spent on a handful of extremes. This is the objective doing it on purpose, not a local minimum (a bad start, which `n_init` handles). *CC: PURCHASES, biggest customer 22.5 sd raw, 2.0 sd after log(1 + x).*

**The scaling defines "similar".** After a log, gaps are ratios: $0–$20, $20–$420 and $420–$8,800 are each about 1 sd apart (raw: 0.01, 0.19, 3.92 sd). Raw says small dollar gaps don't matter; log says doubling matters the same at any level. With no target, no score says which is right; pick one, apply it to every amount column alike (or the unlogged ones dominate), and judge the clusters it gives. *CC.*

**Inertia always falls with k.** Inertia (the sum of squared distances to each point's centre) is k-means' own score; at k = number of points it is 0. So the lowest inertia isn't the goal. The elbow (where the curve flattens), cluster sizes (no tiny clusters) and whether the segments are usable downstream pick k. *CC.*

**Cluster profiles.** To judge clusters, describe each in the original units (dollars, frequencies), not in sd: its size and the median of key columns (the median, because one extreme customer pulls a mean far from the typical member). A k is usable when every cluster gets its own name and its own action; when a higher k only splits a cluster on a small difference ($900 vs $1,100 balance), it's too high. *CC: k = 6 gave six named segments; 7 and 8 added nothing usable.*

**Clustering mixes every column.** One distance over all columns makes each cluster a mix of behaviours (buying, cash, payments). If the user of the segments thinks in separate questions ("frequent buyer?", "borrows cash?"), segmenting each dimension on its own and crossing them is an alternative, at the cost of many small cells. *CC.*

**No target, so state a goal.** A dataset without a problem statement gives no way to say which clusters are right. Write down what the segments are for before judging them. *CC: "segments for a marketing strategy".*

**PCA.** New axes, each a weighted mix of the columns, ordered by how much of the spread they capture; there are as many as columns, and you keep the first few. Run it on scaled columns, or the biggest-numbered column becomes axis 1. `explained_variance_ratio_` gives each axis's share of the spread, and `components_` its weight on every column, which is how you name an axis. Used here only to draw clusters in 2-D: overlap in the picture doesn't mean overlap in all columns, since the rest of the spread isn't shown. *CC: 56% in 2 axes; axis 1 = buy (+) or borrow cash (−), axis 2 = balance and payments.*

**k-means local minimum and `n_init`.** k-means moves the centres step by step from where they start, and stops when no step helps; a bad start can stop at a poorer arrangement. With `init='k-means++'` scikit-learn starts only once by default; `n_init=10` runs 10 starts and keeps the lowest inertia. Check: fit with a few seeds and compare inertia. *CC: 5 seeds gave 70,861 ± 1, seed 3 gave 73,882 and moved 1,793 customers; best of 10 gave 70,860.*

**Hierarchical (agglomerative) clustering.** Start with every point as its own cluster, then repeatedly merge the two closest clusters until one is left; no k, no centres, no random start. The merge history is the dendrogram, and k is chosen afterwards by cutting it at a height. The linkage defines the distance between two clusters: single = closest pair of points, complete = farthest pair, average = mean over all pairs, Ward = increase in inertia. Example on a line, A=1, B=2, C=6, D=7: {A,B} to {C,D} is 4 with single linkage (B–C) and 6 with complete (A–D). *Studied after CC.*

**Single linkage chains.** A chain of points each close to the next (1, 2, 3, … 20) merges into one cluster early under single linkage, since only the nearest pair counts; a few "bridge" points can join two real groups. Complete linkage resists, because its farthest-pair distance grows with the chain.

**Border customers.** `KMeans.transform` gives each point's distance to every centre; when the nearest is barely closer than the second (ratio nearest ÷ second near 1, at most 1 by definition), the assignment is a close call. Use a relative rule, since loose clusters have larger distances. *CC: ratio > 0.9 flagged 15%; Ward moved 57% of them against 19% of the rest.*

**Comparing two clusterings.** Cluster numbers are arbitrary, so match them first (each cluster to the one it shares most points with: `scipy.optimize.linear_sum_assignment` on the crosstab), then count who changed. Compare with the change from a different seed alone, the "noise". *CC: KNN fill 3.3% vs seeds 0.1–1.6%; Ward 25%.*

**DBSCAN.** Two settings: `eps` (the neighbourhood radius) and `min_samples` (points needed within `eps`, the point itself included). A **core** point has at least `min_samples` neighbours; a **border** point isn't core but lies within `eps` of a core point; everything else is **noise**. Clusters grow through core points: two core points within `eps` of each other are in the *same* cluster, so a cluster is a chain of overlapping neighbourhoods, not "every pair within `eps`". There is no k and no centres. In scikit-learn, `labels_` is −1 for noise, `core_sample_indices_` lists the core points (border = not core and not −1), and each point gets one label: a border point reachable from two clusters goes to whichever reached it first. *Studied after CC.*

**One DBSCAN cluster means no gaps, not "all close".** DBSCAN separates groups only where density drops. One cluster means a path of dense neighbours links any two points, however far apart; segments found by k-means in such data are cuts through a continuum, useful but with borders that are a choice. Its noise marks far-out points, not the points between segments. *CC: eps 2.5 and min_samples 34 gave 1 cluster and 330 noise (62% from the inactive segment); k-means border customers were noise 3× as often, but most noise sat twice as far from any centre.*

## Neural networks

**PyTorch and TensorFlow do the same job.** Both define layers, compute gradients automatically and train on a GPU. Keras hides the training loop in `fit`; in PyTorch you write it: predict, loss, `optimizer.zero_grad()`, `loss.backward()`, `optimizer.step()`. Deep learning = neural networks with many layers.

**Gradient, then step.** `loss.backward()` computes the gradient: for each weight, how much the loss changes if that weight rises a little (backpropagation does it through all layers at once). `optimizer.step()` moves each weight against its gradient by learning rate × gradient. Example: x = 2, y = 10, w = 3: prediction 6, loss 16, gradient 2 × (6 − 10) × 2 = −16; at learning rate 0.1, w becomes 4.6 and the loss 0.64.

**Learning rate too big: overshoot, then blow up.** At learning rate 0.5 the same step jumps past the minimum to w = 11 (loss 144), then to w = −13 (loss 1,296): each jump lands farther away, so the loss grows instead of shrinking. Too big can diverge, not just slow down.

**Scale inputs for gradient descent.** The gradient of a weight contains its input, so inputs of 255 give steps 255 times bigger than inputs near 1, and a learning rate fit for one diverges on the other. For images, divide all pixels by 255: StandardScaler per pixel turns a rare stray mark in a nearly always blank pixel into a huge input. *DR: pixel14, inked in 1 of 42,000 images, would become 205 sd; a centre stroke 1.1 sd.*

**ReLU keeps layers from collapsing.** ReLU = max(0, x), applied after each hidden layer. Without it, two linear layers multiply out to one linear layer (back to logistic regression); with it, each hidden unit can switch off, so the next layer combines partial patterns. The output isn't ReLU'd: it's 10 raw scores (logits), one per digit. `CrossEntropyLoss` applies softmax itself; `argmax` of the scores is the predicted digit. *DR: 784 → 128 → 10, 91.31% → 96.60%.*

**Mini-batches and epochs.** One update = predict a batch (128 images), average its loss, `backward`, `step`. One epoch = one pass over all training images, here 26,880 ÷ 128 = 210 updates. Batch size trades noise for count: batch 1 gives 26,880 noisy updates per epoch, the whole set gives 1 exact but tiny update (10 epochs = 10 steps, too few). The loss is averaged per batch, so the epoch loss multiplies by `len(batch)` before dividing by the image count, or a short last batch (33,600 = 262 × 128 + 64) counts as much as a full one.

**Where the gradients live.** `loss` and the optimizer never talk directly. The forward pass records every operation back to the weights; `loss.backward()` walks that record and writes each gradient into the weight's own `.grad`; the optimizer holds the same weight tensors (`network.parameters()`) and reads `.grad` in `step()`. `backward` *adds* to `.grad`, so `zero_grad()` clears it each batch, otherwise every update follows the sum of all past batches' gradients.

**Early stopping set.** Training accuracy keeps rising with epochs (100% by epoch 27) while unseen accuracy flattens, then may fall. Choosing the best epoch on the held-out set makes its score the best of 30 looks (validation wear), so the epoch is chosen on a set split off the training part and the held-out set judges once. *DR: 33,600 → 26,880 to train, 6,720 to stop.*

**Seed the network's starting weights.** Two runs of a network differ by their random starting weights and batch order. `torch.manual_seed` must run *before* the network is built, or only the batch order is fixed. Seeded, the same seed gives identical runs; for a comparison, average several seeds, since one run is one draw. *DR: built before seeding, three runs gave 96.74–97.04%; across seeds 0–4, sd 0.11–0.14 points.*

**Don't change the rule after the result.** The keep rule is written first so the result can't shape it. Moving it after seeing a near miss is choosing whatever passes: fitted to the held-out set, and false confidence. A rule can be revised, for the next comparison. *DR: early stopping +0.38 against +0.50 (5 seeds, gain several times the noise): not kept.*

**Convolution filters and ReLU.** A filter (for example 3 × 3 weights) slides over the image; each position gives a weighted sum of that patch, so a convolution is linear like a dense layer. ReLU after it makes each output mean "how much of my pattern is here" (0 when absent or reversed); a mirror-image pattern is caught by another filter of the same layer (`nn.Conv2d(1, 32, 3)` learns 32), which training finds on its own if it helps the loss.

**Receptive field.** Each layer sees a patch of the layer below, so stacked layers see wider areas of the image: two 3 × 3 convolutions reach 5 × 5 pixels (in 1-D: b4 uses a3–a5, which use p2–p6). Without ReLU the two would equal one 5 × 5 filter; with ReLU the second combines what the first found next to each other (strokes → corners → digit parts).

**Cross-entropy = log loss for many classes.** Softmax turns the 10 scores into probabilities adding up to 1; the loss is −log(probability of the true digit): 0.99 → 0.01, 0.70 → 0.36, 0.10 → 2.30. Binary log loss −[y·log(p) + (1 − y)·log(1 − p)] is the same with 2 classes: y and 1 − y just pick the true class's probability (p if y = 1, 1 − p if y = 0). The loss sees only the scores and the label, nothing about images. Its gradient on each score is probability − (1 for the true digit, else 0): true 4 at 0.70 gets −0.30 (pushed up), 9 at 0.25 gets +0.25 (pushed down); `backward` carries that push back to every weight, filters included.

**Noise of a difference between two models.** A single score on n images has sd √(p(1 − p) ÷ n) (each image a yes/no outcome; *DR: 0.12 points at 98.84% on 8,400*). Comparing two models on the same images, only the images where they disagree change the difference, so its sd ≈ √(disagreements) ÷ n. Independent noises add as variances: √(a² + b²). A bar of 1 sd is cleared by a no-better model 16% of the time, 2 sd 2.3%, 3 sd 0.1%. *DR: two CNN seeds disagree on ~69 images, so ≈ 0.10; with training noise 0.11; keep rule +0.3.*

**Averaging several networks (voting).** Train the same network with different seeds and combine: each votes for its digit (the most votes wins), or their probabilities are averaged. It fixes the mistakes specific to one seed (another network gets them right), not the shared ones (hard or mislabelled images). Votes ignore confidence (three hesitant networks outvote two certain ones); averaged probabilities don't; which is better is settled on data, not examples. Costs 5× the training. *DR: two CNN seeds share ~60% of their mistakes; votes and probabilities differed on 6 of 6,720 images (tie, votes); 5 voting CNNs 99.07% vs 98.84%, +0.23, not kept.*

**Data augmentation.** Train on randomly changed copies of the images, changed only in ways a writer could produce (shift a few pixels, rotate ±10°, zoom ±10%), a new draw for every image in every batch; never flips or big rotations (6 ↔ 9). Exact pixels can't be memorised, so the network learns the shape. Training images only: the early-stopping and held-out images stay real. On a batch, `torchvision`'s `RandomAffine` gives all images one shared draw; one `affine_grid` matrix per image plus `grid_sample` gives each its own. *DR: 99.11% vs 98.84%, +0.27, not kept; it got a different set of images right (≈ 94 disagreements vs 69 between seeds).*

**Dropout.** During training, `nn.Dropout(p)` sets each unit's output to 0 with probability p (often 0.5), a new random choice per image per batch, and multiplies the survivors by 1 ÷ (1 − p) so the total stays about the same. No unit can rely on a particular other one, so fragile combinations that memorise single images can't form; it's like many thinned networks sharing weights, used together at the end (a cheap relative of voting). Usually in the dense part, where most weights are (*DR: about 400,000 of the CNN's 420,000 in `Linear(3136, 128)`*). `network.train()` turns it on, `network.eval()` off; left on during evaluation, every score would come from a different crippled half of the network, lower and random. *DR: not tried. GPT: 0.2 on the attention weights, after `proj` and after the feed-forward; it hurt a 42,369-parameter model (validation 2.06 → 2.13) and was needed at 10.8 million.*

**Impossible mistakes.** Some images look like a different digit than their label, even to a person; no model can fix them, so they set a ceiling. Look at the mistakes (on the early-stopping set, not the held-out set) before predicting what a change can fix. *DR: a "3" that looks like a 9, two "9"s that look like 4s, among the CNN's most confident mistakes.*

## Language models and Transformers

**Next-character prediction.** A character-level model turns the text into ids (one per distinct character: 65 for Shakespeare) and learns to predict each next id. A chunk of 8 characters gives 8 examples at once: predict character t + 1 from characters 0 to t, so the targets are the chunk shifted by one. Chunks start at random places. A uniform guess costs −ln(1/65) ≈ 4.17, the loss to expect before training. *GPT: 5.04 at the start (random rows make confident guesses), 2.54 for a trained bigram, 1.49 at the end.*

**An embedding is a lookup table.** `nn.Embedding(65, 32)` is one learned (65, 32) weight; its forward pass is `weight[idx]`, row indexing with no multiplication (the same as a one-hot vector times the matrix). Only the rows in the batch get a gradient. Nothing in the layer says what a row means: the loss does. In a bigram model the row is the 65 scores for the next character; with `lm_head` after it, it's a 32-number description of the character.

**The bigram floor.** A model that sees only the current character can't tell `th` from `sh`: both are just `h`. Once its table is right, more training doesn't help, and more weights don't either if they still see only the current character. *GPT: about 2.5, also with `lm_head` and with a position table.*

**Adam: steps, not characters, decide how far training gets.** Adam divides each gradient by its own running size, so a step moves each weight by about the learning rate, whatever the batch size. A bigger batch gives a less noisy direction, not a bigger step. *GPT: batch 4, 5,000 steps gave 2.89; 10,000 steps reached the floor, 2.54.*

**Position embeddings.** Attention sees the earlier positions as an unordered set: `abc` and `cba` would look the same. A second table, one learned row per position, is added to each character's row, so attention can tell "the character just before me" from "7 back". On its own it predicts nothing when chunks start at random places. The table has `block_size` rows, so generation feeds the model only the last `block_size` characters.

**Self-attention.** Each position computes a query ("what I'm looking for"), a key ("what I contain") and a value ("what I pass on"), each a learned `Linear`. The scores are query · key for every pair, divided by √head_size so softmax doesn't jump to one position; future positions are set to −∞ (the causal mask) so softmax gives them exactly 0; softmax makes each row weights that sum to 1; the output is those weights times the values. Only key, query and value learn; the rest is fixed plumbing. Unlike averaging the past, the weights depend on the data. Like a CNN's filters, you choose how many channels, never what they mean. *GPT: one head, 2.54 → 2.41.*

**Multi-head attention.** Several smaller heads instead of one, concatenated on the last dimension, then a learned `proj` that mixes them (and lets every head write to every channel of the residual stream). Each head has its own softmax, so a position gets several separate mixes of the past. *GPT: 4 heads of 8 have the same 3,072 weights as one head of 32, and went 2.41 → 2.27; one head carried the current character, others looked one or two back.*

**Feed-forward after attention.** Attention only gathers: a weighted average, then a linear layer, can only add evidence up. A per-position `Linear`, ReLU, `Linear` can combine it ("the one before me was `t` **and** I'm `h`"). It acts on the last dimension only, so it can't mix positions. Transformers make it 4 times as wide in the middle. *GPT: 2.27 → 2.23.*

**Residual connections.** `x = x + layer(x)` instead of `x = layer(x)`. At an addition the gradient is copied to both inputs, unchanged, so the gradient always has a direct path back to the embeddings, and the input is never lost on the way. Without them, a chain of layers multiplies its local gradients (vanishing gradients), and every layer must learn to pass its input on before the next can use it. Each layer learns a correction to x. *GPT: 3 blocks without residuals 2.38 (worse than 1 block's 2.23), with them 2.09.*

**Layer norm.** `nn.LayerNorm(n)` rescales each position's n numbers to mean 0 and standard deviation 1, then applies a learned scale and shift (2n parameters). It works within one position, unlike batch norm, which works across the batch. It's needed because the residual stream grows with every addition, and attention's softmax is sensitive to the size of its input. GPT puts it on the branch before each layer (pre-norm, `x + sa(ln1(x))`), plus once before `lm_head`, so the stream stays a pure addition. *GPT: 2.09 → 2.06; checked on an untrained model, with `std(correction=0)`: layer norm divides by n, not n − 1.*

**Testing a model's guarantees.** A causal model must not use the future: change only the last character of each input, and the logits at every other position must be identical (`torch.equal`). Make the test fail by breaking what it guards (here, removing the mask). Exact zeros can be compared with `==`; sums of rounded floats need `torch.allclose`. Random layers (dropout) make two forward passes differ, so such tests run in `model.eval()`. *GPT: the first version changed 1 block of 32 and still passed: the asserts were too loose.*

**`model.eval()` is a flag.** It sets `training = False` on every module, and `nn.Dropout` (and batch norm) check it on each call. The mode at the moment of a forward pass is what counts, not what ran before. `F.dropout(x, p)` ignores the flag unless passed `training=self.training`. Generate text in eval mode too.

**Counting parameters.** `nn.Linear(in, out)` has in × out weights plus out biases (unless `bias=False`), stored as (out, in). Embeddings have rows × width; layer norm 2 × width; ReLU, softmax, dropout and buffers (like the mask) have none. An assert that adds the layers up, written from the settings, catches a layer missing or counted twice. *GPT: 4,225 for the bigram, 10,788,929 at the end.*

**Tensors: dimensions.** A shape lists its dimensions from the outermost; a (2, 3, 4) tensor is two sheets of 3 rows by 4 columns. An integer index removes a dimension (`x[0]`), a slice keeps it (`x[0:1]`). A function's `dim` is the dimension used up: `sum(dim=0)` on a (2, 3) matrix gives one sum per column. Broadcasting lines shapes up from the right and repeats missing ones: (B, T, C) + (T, C) adds the same rows to every block. `Linear` and batched `@` act on the last dimension(s) and keep the others. A slice is a view of the same memory; `clone()` copies. *GPT: [tensor_slicing.py](gpt-from-scratch/tensor_slicing.py).*

## Fine-tuning a pretrained model

**Pretrained body, new head.** BERT was pretrained by guessing masked words and judging whether sentence B follows A: tasks that need no labels, so it could learn from billions of words, and that force it to understand the sentences. For a new task, `AutoModelForSequenceClassification.from_pretrained(..., num_labels=2)` keeps that body and adds a new `classifier`, a `Linear(768, 2)` on the `[CLS]` position (like GPT's `lm_head`, with 2 outputs instead of the vocabulary). The load report shows it: **MISSING** `classifier.weight` and `classifier.bias` (in the model, not in the file: they start random), **UNEXPECTED** `cls.predictions...` and `cls.seq_relationship...` (the pretraining heads, in the file but not the model: dropped). Fine-tuning then trains the head and nudges the body with a small learning rate (`Trainer`'s default 5e-5, against 3e-4 for GPT from scratch).

**The model outputs logits.** `trainer.predict(...).predictions` is (rows, classes) of raw scores, not probabilities: they can be negative and don't sum to 1. The loss applies softmax inside `cross_entropy`, as in GPT. For probabilities, softmax over the last axis; for the label, `argmax` over the last axis (softmax isn't needed: it doesn't change which score is larger). `label_ids` are the true labels, so the two together are the predicted and true answer per row.

**The untrained head is a majority-class baseline, not a coin flip.** The random head is drawn once and fixed, and pretrained BERT gives similar `[CLS]` vectors for most inputs (its outputs sit in a narrow region of the space, "anisotropy"; the pooler's tanh squashes them further). Near-identical inputs through one fixed head land on the same side, so it predicts one class for (almost) every row: the majority share or its complement, depending on the draw. So the bar to beat is "always say the majority", not 50%; F1 flatters that answer (all positive: recall 1). *HF: 68% of validation pairs are paraphrases; baseline accuracy 0.6838, F1 0.8122, logits about −0.09 and 0.36 on every row. An unseeded training run sat at exactly 0.6838 after epoch 1.*

**Seed before the head is drawn; one fine-tuning run is one draw.** `Trainer` seeds itself (`TrainingArguments.seed`, 42) inside `Trainer(...)`, after the model, and its random head, already exist: the data order and dropout are fixed, the head isn't. `set_seed(seed)` before `from_pretrained` fixes it too (it seeds Python, NumPy, torch and CUDA). Fine-tuning on small data is known to vary a lot from seed to seed, some runs stalling near the majority class, so compare settings over several seeds (as with DR's networks). *HF: unseeded runs gave train loss 0.32 and 0.57, accuracy 0.79 for the bad one; seeded, two runs matched to every printed digit: 0.8554 accuracy, 0.8977 F1 (the course: about 0.86 and 0.90).*

**Checkpoints vs. the saved model.** During `train()`, the Trainer writes checkpoints into `output_dir` every `save_steps` (500 by default) or every epoch: the weights plus the optimizer's state (Adam keeps two running values per weight, so `optimizer.pt` is twice the model: 876 MB against 438 MB), the scheduler and the random state, so training can resume after a crash. `trainer.save_model(dir)` writes once: weights, config and tokenizer, what `from_pretrained(dir)` needs to use the model (Java: restart points of a batch job vs. the released jar). `save_total_limit` deletes old checkpoints. Logging also goes by steps, which is why epochs show as decimals: step 500 of 459 per epoch is epoch 1.089.

**Pick the best epoch, and choose what "best" means.** With `eval_strategy="epoch"` the Trainer scores the validation set after every epoch, and `metric_for_best_model` tracks the best checkpoint. The last epoch isn't always the best (GPT's validation was flat for its last 2,000 steps), and loss and accuracy can disagree: the loss also grows when the model becomes more confident on the pairs it gets wrong. *HF: eval_loss 0.42 → 0.48 → 0.65 while accuracy rose 0.831 → 0.843 → 0.855; by loss, epoch 1 would have been "best".*

**Choosing the epoch count inside CV.** The epoch count is a setting like C or the cut-off, so in CV each fold chooses its own, from its training part only: split off a check part, train once for the most epochs you'd allow, scoring the check part after each epoch (one run gives every count, approximately: with a decaying learning rate, epoch 3 of a 5-epoch run isn't the same as the end of a 3-epoch run), then train a **fresh** model on the whole training part for the best count and score the fold once. Retraining, rather than keeping the model trained without the check part, gives it the extra tweets, and the count stays honest because the fold played no part. With several seeds, average their check curves before picking: one seed's peak is partly noise. Choosing once for all folds would let the other folds' tweets choose the count that scores them. *DT: per fold ≈ 4,870 to train and 1,220 to check up to 5 epochs, then ≈ 6,090 to retrain.*

**Two sources of spread: the folds and the seeds.** A CV score varies because of which examples land in each fold (some folds are harder) and because of training luck (the seed). Measure both before deciding how many seeds a comparison needs. A fold-by-fold comparison already removes the fold part, since both models see the same folds, so what can flip a fold's result is the seed part. Here that was small. *DT: BERT's sd over the 5 folds 0.008, over 3 seeds on fold 0 0.0018; fold 0 was the hardest fold for both TF-IDF and BERT.*

**Calibration: does a 0.9 mean 90%?** A model is calibrated when, of the examples it gives about 0.9, about 90% are positive. Overconfident means the probabilities sit too near 0 and 1; underconfident means they huddle near the middle. A fine-tuned network trained on cross-entropy tends to be overconfident, because the loss keeps rewarding pushing a training example further towards its label. A strongly penalised logistic regression tends to be underconfident. It matters when probabilities are used as numbers rather than only compared with a cut-off: in a blend, a plain average lets the overconfident model decide nearly every case. It also explains a flat F1-against-cut-off curve: few examples sit between the cut-offs, so moving the cut-off changes few predictions. *DT: BERT put 77% of the tweets below 0.05 or above 0.95, but only 87.9% of its ≥ 0.95 tweets were disasters; TF-IDF's 0.8–0.95 band was 97.7% disasters.*

**A larger model needs a gentler recipe: lower learning rate, warm-up.** A large pretrained model fine-tuned at a base model's learning rate often collapses: the first updates, driven by the random head's large errors, wreck the pretrained body, the loss stays near ln 2 = 0.69 and every example gets one label. Two standard fixes: a lower learning rate (the RoBERTa paper uses 1e-5 to 3e-5 for roberta-large, against 5e-5 for BERT-base), and **warm-up**: the learning rate rises from 0 to its peak over the first few percent of steps, then decays, so the head settles before the body takes full-size steps. Pick the recipe before the run, from the paper, not by trying several on the same folds. In transformers 5, `warmup_steps` below 1 is a fraction of the steps (`warmup_ratio` is gone). *DT: roberta-large at lr 1e-5, warm-up 6%, 3 epochs: no collapse in 15 runs (training loss 0.37 each), CV F1 0.8082 against BERT-base's 0.7981, all 5 folds won, about 110 s per run against 46 s.*

**Check that a reload really loads.** Save, load in a fresh run, and compare the outputs (`pd.testing.assert_frame_equal(a, b, check_exact=False, atol=1e-4, rtol=0)`: absolute difference within 0.0001, no relative tolerance). For one layer, compare its weights with `torch.equal`. *HF: the reloaded `bert-mrpc/` gave the same logits. But `load_best_model_at_end=True` (transformers 5.23) left LayerNorm at the last epoch's values: the files name its weights `gamma`/`beta` (BERT's original names), `from_pretrained` renames them, the Trainer's best-model reload doesn't (warnings: "missing keys", "unexpected keys"). Reloading the best checkpoint with `from_pretrained` and `load_state_dict` instead loads everything.*

## Serving a model

**Training and serving are separate programs.** Training fits the model once, offline, and saves it to a file (`joblib.dump`, like serializing an object); the API loads that file once at startup and only predicts. Refitting per request would take far longer than a prediction. *API: `save_model()` in GMSC writes `model.joblib`; `lifespan` loads it.*

**What serving must match from training.** The fitted model, the column names and order, the library version that saved the file, and any feature engineering (none for the boosting model, which uses the raw columns). Not the seed: it only shapes the trees during `fit`, so predictions are fixed once the model exists. Not scaling, unless the model used it: trees compare against thresholds, so units don't matter. *API: the table in credit-api/README.md.*

**Column order.** A model fitted on a DataFrame remembers the column names (`feature_names_in_`) and refuses a DataFrame in another order; a numpy array has no names, so swapped columns are scored silently and wrongly. JSON key order means nothing, so the API builds the row in `feature_names_in_` order. *API: swapping age and income as numpy moved one borrower from 4% to 26% (`column_order_check` in GMSC's diagnostics.py).*

**Training-serving skew.** The served model differs from the one that was validated: copied training code that drifts, a different library version, a different preprocessing step. Guards: one function that fits the model, used for both the submission and the saved file; pinned versions; a test that the API gives the model exactly the row training would (any model, so it survives the next promotion); checks at startup that stop a mismatched model from serving. *API: `create_and_fit_boosting_model()` in GMSC, used by both; `load_model` raises on a version or column mismatch; `test_api_returns_the_models_own_probability`.*

**Test the serving code, not the model.** A serving test pinned to one model's outputs fails at the next promotion even though the code didn't change, and needs the real model wherever tests run. Instead, the tests use a stand-in model, and the model's quality is decided at promotion. Both sides still check the contract:
- **the publisher** (promotion), when the model is published;
- **the server** (startup), against what only it knows: its library versions and its schema.

**A stand-in model must be sensitive to what the test checks.** To catch two mixed-up columns, every column needs its own weight and the test row a different value per column. Then a linear model's score changes under any swap. A tree model can ignore a column in part of the range. *API: a boosting stand-in missed a swap of the 60–89 and 90-day late counts; a linear one, with a test that checks every pair, replaced it.*

**Reject unknown fields.** If a request with a typo'd field name ("monthly_incom") were accepted, the real field would default to missing, and the model would score the borrower as "income not reported": a wrong prediction with no error. `extra="forbid"` makes it a 422. *API: schemas.py.*

**Docker image and container.** A Dockerfile is a build recipe; the image is the result: a Linux file system with Python, the libraries, the code and the model, plus the command that starts the app. A container is a running image, so every machine runs the same environment (like a fat jar shipped with its own JRE and OS). *API: `docker build -t credit-api .`, `docker run -p 8000:8000 credit-api`.*

**Layer cache.** Each Dockerfile step is cached; a rebuild reruns from the first step whose input changed. So `COPY requirements.txt` and `RUN pip install` come before the code: a code edit then skips the install. *API: the user's Dockerfile.*

**Inside a container, 127.0.0.1 is the container itself.** A server must listen on 0.0.0.0 to be reachable through `-p host:container` (`fastapi run`, not `fastapi dev`). *API: the first Dockerfile used `fastapi dev`.*

**Container data needs a volume.** A container's writable layer is deleted with it, and every `docker run` starts a new container from the unchanged image. Data that must last goes in a volume (`-v name:/path`, storage Docker keeps separately) or in a database on another server. *API: the prediction log in `/app/data`; checked with two containers in a row.*

**Prediction logging.** One record per prediction: a request id (returned to the client), the time, the model version, the inputs as received, the output and the latency. Uses: drift monitoring (inputs and predictions against training), replaying inputs through a new model before switching, and live accuracy once real outcomes arrive and are joined by the id. Written where the validated input and the output exist (the endpoint), not in middleware. *API: the `predictionlog` table.*

**Model version from a hash.** A file name stays the same across retraining (`model.joblib`); a hash of the file's bytes changes whenever the model does. *API: 12 characters of SHA-256, computed at startup; MLflow's version number replaces it later.*

**Experiment tracking.** Each training run records what's needed to compare it with other runs and to rebuild it:
- the score (the CV mean and sd, which show whether a difference between runs is noise);
- the params;
- the data version (a hash of the file);
- the code version (MLflow takes the git commit);
- the model.

A notebook printout loses all of this. *GMSC: `train_and_log()`, the experiment `credit-risk`.*

**The CV score belongs to the recipe, not to one fitted model.** Cross-validation fits one model per fold, only to score it on the rows it didn't see. The model that gets shipped is the same recipe fitted on all the rows; it usually does slightly better than the CV score, having seen more data. So the score and the shipped model must come from the same code and the same data. *GMSC: `build_boosting_model()` used by both the CV and the final fit.*

**Model registry.** A named model (`credit-risk`) with numbered versions, each linked to the run that produced it: its score, params and data. Serving asks the registry for a model instead of being handed a file. *GMSC: versions 1 and 2.*

**Aliases and promotion.** An alias (`champion`) is a movable name for one version, like a release tag; it replaced MLflow's stages. Serving uses whatever version `models:/credit-risk@champion` points at, so a new model goes live by moving the alias and rebuilding or restarting, with no change to the API's code. The alias is the production-ready mark, so the checks run before it moves:
- **The contract:** the signature matches what serving sends.
- **Comparable scores:** the same data hash, so the folds are the same rows.
- **The keep rule:** the candidate beats the champion by more than the noise, fold by fold. That needs the per-fold scores logged, not just the mean.

*GMSC: `promote(version)`; version 5 is the first champion.*

**Model signature.** The column names and types the model accepts, stored with it. `mlflow.pyfunc` enforces it: a float sent for an `int64` column is an error. So infer it from data shaped like what serving will send. *GMSC: version 1 rejected the API's float rows; version 2 was inferred from `X.astype(float)`.*

**Safe model files.** Pickle and joblib files can run any code while loading, so a file from an untrusted source is a security risk. skops stores only data and loads only listed types; a type it doesn't know has to be trusted by name. A `.skops` file is a zip archive: `schema.json` describes every object (class, module, settings) in readable JSON, and numpy `.npy` files hold the arrays. The loader checks each class in the schema against the trusted list before it builds anything. A pickle is a list of instructions that Python carries out while loading, including "call this function", so you can't see what it will do without running it. The trusted list belongs in the serving code, not in the model folder, or a tampered file could trust its own types. *GMSC: `skops_trusted_types` with the boosting model's `TreePredictor`; API: `TRUSTED_TYPES` in predictor.py.*

**Fetch the model at build time, not at startup.** If the API loads from the registry at startup, every start (a restart, a second copy for more traffic, a move to another machine) needs the registry to be up, even when the model hasn't changed. Downloaded before `docker build`, the model is part of the image:
- the image is one fixed, reproducible version, like a jar with its dependencies inside;
- a new champion means a rebuild (CI's job);
- rolling back means running the previous image;
- the cloud deployment doesn't need access to the MLflow server.

*API: `fetch_champion.py` writes `model/`, and the Dockerfile copies it.*

**Continuous integration (CI).** Every push runs the checks on a fresh machine, so "it works on my machine" can't hide a missing dependency or a file that isn't in git. In GitHub Actions a workflow (`.github/workflows/*.yml` at the repo root) has a trigger (`on`), jobs (each on its own new runner) and steps. A step either uses a published action, like a Maven plugin (`actions/checkout` to get the code, `actions/setup-python`), or runs a shell command. `needs:` orders jobs, so a build starts only after the tests pass. `paths:` limits the trigger to the folders a project lives in. `defaults.run.working-directory` applies to `run:` steps only. *API: `credit-api.yml`, the test job.*

**Secrets in CI.**
- **Store them as secrets.** Credentials go in the CI system's secret store, never in the repo. GitHub encrypts a secret and masks it as `***` in the logs. A plain "variable" is visible to anyone with access to the repo's settings, so it isn't for tokens.
- **Pass them to one step.** A secret reaches a step only through that step's `env:` (`${{ secrets.NAME }}`), so the other steps never see it.
- **Use a separate token for CI.** CI gets its own token, not a copy of a personal one. Then it can be revoked or renewed without breaking anything else, and the logs show which token did what. A service principal (a non-person account) goes one step further.

*API: the build job's fetch step, with `DATABRICKS_HOST` and `DATABRICKS_TOKEN`.*

**Signing in from CI without a password (OIDC).** GitHub issues each job a short-lived token that says which repo, branch or environment it's from. The cloud is set up once to trust tokens with an exact subject, and swaps the token for its own short-lived credential. No password or key is stored anywhere, so none can leak or expire.
- **Exact subjects and environments:** subjects can't use wildcards, so the deploy job runs in a GitHub environment (`production`). The environment decides which branches may use it (`R_*`), and the cloud trusts the environment's one subject.
- **Repo and account IDs in the subject:** GitHub puts the numeric IDs in the subject, e.g. `repo:owner@4107855/repo@1432358494:...`. A new repo created under a deleted one's name gets a new ID, so it can't inherit the trust.
- **Least privilege:** the identity gets only what the deploy needs: push to the registry, change the one app, and read the resource group.

*API: `credit-api-release.yml`, `id-credit-api-github`.*

**Release branches and image tags.**
- **One name for one release:** the release branch, the image tag and the running revision share a name (`R_26_11_14_12_38_36`).
- **The name sorts by time:** biggest unit first, in one fixed time zone.
- **A tag points at one image:** it's never reused, so rolling back is pointing the app at the previous tag.
- **The pattern is enforced:** only those branches can deploy, because the environment refuses any other.

*API: the release workflow.*

**Build-only tools stay out of the image.** A tool needed only to build the image (here `mlflow-skinny`, which fetches the model) is installed on the build machine, not listed in the image's requirements. The image holds what the app needs at run time. *API: the build job installs `mlflow-skinny`; requirements.txt doesn't list it.*

**A managed platform's MLflow isn't the open-source one.** Each platform supports its own subset and sets its own defaults, so check the features the code relies on before choosing, and test with a throwaway model before moving. Azure ML's MLflow follows MLflow 2: no aliases. On Databricks, the default sklearn format becomes cloudpickle, and the metric history of a run that logged a model has an extra point. *GMSC: the registry moved to Databricks; `serialization_format="skops"` stated explicitly.*

**LLM inference servers.** Serving a large language model at scale needs more than a FastAPI endpoint around `model.generate()`: memory management, batching, and hardware use all matter. Three common tools, each solving a different version of the problem:

- **TGI (Text Generation Inference, Hugging Face).** *(Archived March 2026, read-only. HuggingFace now recommends vLLM or SGLang instead.)* Was a production-grade server for HuggingFace models. Solved: throughput at inference by enabling **continuous batching** (new requests join a running batch instead of waiting), **Flash Attention** (fused kernel that never materialises the full T×T attention matrix in slow HBM memory, cutting memory use from O(T²) to O(T)), and **KV caching** (K and V matrices for already-generated tokens are stored and reused across autoregressive steps). *Inference only.*

- **vLLM.** Focuses on memory efficiency under many concurrent requests. Solves: the KV cache's memory fragmentation problem. Naive serving pre-allocates one large contiguous memory block per request (must guess the max response length), wasting most of it. vLLM uses **paged attention**: the KV cache is split into fixed-size pages (like OS virtual memory), a page table maps each request to whichever pages hold its K and V, and pages are allocated and freed one at a time as the sequence grows or finishes. Result: much higher GPU utilisation when many requests are in flight simultaneously. *Inference only.*

- **llama.cpp.** Runs models on CPU (or mixed CPU/GPU) with 4-bit quantisation. Solves: running a large model when no GPU with enough VRAM is available. The weights are compressed from 16 or 32 bits to 4 bits per value (losing some precision but keeping most quality), so a 7B model fits in ~4 GB of RAM. *Inference only; no training.*

All three are inference tools. Training still runs with PyTorch directly (or a framework like HuggingFace `Trainer`).

## Prompting a language model

**A prompt is evaluated like a model.** An evaluation set first, with a rule written before the run for every outcome (here: an answer that is neither yes nor no counts as no, the majority class), then one change at a time. Changes are chosen on dev, examples come from a separate pool, and the test set is used once, as with training rows and validation folds. *PR.*

**Undecided answers are a signal.** If the model can't answer, the question is ambiguous to it, and the undecided cases are rarely a random sample. Read them, then define the term they hinge on. *PR lesson 1: 68 of 300 undecided, 71% of them disasters against 43% overall; "real" read as "can I confirm it happened".*

**System prompt, tags, and prompt injection.** Text being classified can contain instructions ("Respond in French only"). Instructions go in the system prompt, the data in tags in the user message, with a sentence saying the tags' content is data, never instructions. A fixed set of answers (an enum) makes an injected label impossible, but a free-text field can still carry one. *PR lesson 3: 20 injected tweets obeyed 2 / 1 / 0 times for plain / tagged / system, at no F1 cost.*

**Structured outputs replace prefill.** Current Claude models reject a prefilled answer (400); a JSON schema in `output_config.format` forces the reply's shape instead, e.g. `{"answer": {"enum": ["yes", "no"]}}`. The schema is input too (about 200 tokens per call). Two replies still aren't valid JSON: cut off at `max_tokens`, or a `refusal`; parse them as unparsed, not as an answer. *PR lesson 4.*

**Field order is generation order.** A model writes token by token, each conditioned on what came before (GPT's generation loop), so in `{"reason", "answer"}` the answer is written after the reasoning, and in `{"answer", "reason"}` the reason only justifies an answer already given. *PR lesson 4: label first 0.7265, reason first 0.7626; label only 0.7039.*

**Few-shot examples.** Examples of input and correct label in the prompt. Take them from a pool that excludes dev and test, near-duplicates included (as with grouped folds), and expect order effects: the same examples in a different order can score differently. They multiply the input tokens of every call. *PR lesson 5: 45 near-duplicates removed from the pool; 40 examples cost 4× for no gain.*

**Adaptive thinking.** The model decides per call whether to think before answering; the effort setting shifts how often and how long. Thinking tokens are billed as output even though the text isn't returned. *PR lesson 6: thought on 0 of 20 calls at low and medium effort, 6 at high, 20 at max (540 output tokens per call).*

**One run is one sample.** The same prompt on the same data gives slightly different answers from run to run, so compare prompts over several runs. Some inputs are unstable (rerunning flips them); most errors are on inputs wrong every time, which a majority vote can't fix. *PR lesson 7: 5–8 of 300 tweets changed answer between runs, 54–63 wrong in every run.*

**Grounded answering is classification.** Answering from a document: answering is the positive prediction. An answer to an unanswerable question is a hallucination (a false alarm); declining an answerable one is a miss. Unanswerable questions come in kinds: near miss (the topic is there, the fact isn't), outside knowledge, false premise. Allow declining in exact words ("I don't know") so it can be counted, and ask for quotes before the answer so the answer can be checked against the document in code. This is the second half of RAG: retrieval chooses the document, the prompt answers from it. *PR lesson 8.*

**Prompt caching.** A repeated prefix (system prompt, document, schema) is stored after the first call; later calls read it at 0.1× the input price, the first writes it at 1.25×. It matches by exact prefix, needs at least 512 tokens on Haiku 5.5 (shorter fails silently), lives 5 minutes, and calls sent at the same moment all miss: send one first. Check the usage fields, not the code. *PR lesson 9: 21 questions on a 4,800-token document cost $0.0110 uncached, $0.0064 all at once (8 wrote), $0.0025 with one first.*

**Concurrent calls and the Batches API.** An API call is I/O-bound, so a thread pool (an `ExecutorService`) overlaps the waiting: time falls, cost doesn't, until the rate limit. The Batches API sends many calls as one request, at half price, with results within 24 hours. *PR lesson 9: 40 tweets 58.4 / 14.4 / 7.7 / 4.2 s with 1 / 4 / 8 / 16 workers, 1.4 s per call throughout.*

**Temperature.** Each step ends with a probability for every token, and one is drawn. Temperature divides the logits before the softmax: near 0 the most likely token always wins (greedy), high values flatten the choice. Low for answers that must stick to facts (RAG), high for variety. Newer Claude models accept only the default (1), which is why repeated runs differ; reasoning models tend to lock it; open models run their own sampler, so it's always settable. *PR lesson 7, GPT's `generate`.*

## Running a model locally

**Memory bandwidth sets generation speed.** Each output token reads every active weight once, so tokens per second ≈ memory speed ÷ bytes read per token. *LM: Qwen3.5 9B, 5.6 GB at about 400 GB/s of GPU memory → 72 tokens/s.* Where the weights sit decides the speed: GPU memory about 500 GB/s, RAM for the CPU 60–90 GB/s, RAM reached by the GPU over PCIe about 25–30 GB/s, disk 2–7 GB/s. The slowest link a token needs sets the pace.

**Quantisation.** Weights stored in fewer bits, with a scale per small block (Q4_K_M ≈ 4.8 bits per weight). 8 bits is nearly lossless, 4 a small loss, 3 and below a clear loss, and long reasoning compounds small errors. For a fixed memory budget, more parameters at about 4 bits usually beat fewer at 8. *LM: 4-bit chosen over 3-bit for reasoning.*

**Shared GPU memory.** Task Manager's "shared GPU memory" is system RAM (up to half of it) that the GPU can use over PCIe. A model that spills into it slows to PCIe speed. A pinned buffer for the CPU's share of a split model also shows there; it's part of "in use", not extra. *LM: 12.4 GB shared while Qwen4 35B-A3B was loaded.*

**Mixture of experts and offloading.** An MoE layer has many experts and a router that picks a few per token (Qwen4 35B-A3B: 8 of 256, about 3B of 35B parameters active). The experts replace the feed-forward layer inside each block; attention and the layernorms stay shared. In GPT's `Block`, `FeedForward` becomes a router (`nn.Linear(n_embd, num_experts)`) plus a list of `FeedForward` experts, and the output is the router-weighted sum of the top k experts' outputs. *GPT, LM.* A model bigger than the GPU can run in two ways. A **layer split** puts whole layers on the GPU or the CPU, fixed at load (Ollama's default; like sharding). An **expert cache** keeps attention and the most used experts on the GPU and the rest in RAM; experts are not used evenly, so a cache of a third of them can serve 9 picks in 10. An average over all weights hides that skew; the hit rate matters more than the size. *LM: layer split 26% GPU → 30 tokens/s, CPU-bound (CPU 76% busy, GPU 35%); the video's expert-cache setups reached 60–100 on smaller cards.*

**Loading a model.** Weights go disk → RAM → GPU memory, and the disk is the slow link: 36 GB at about 2 GB/s took 20 s, against 14 ms per token once loaded. Ollama keeps a model loaded for 5 minutes after the last request (`keep_alive`), and `ollama stop` unloads it. Not everything has to be loaded: a table the model only looks up (a few rows per token, like `HashMap.get()`) can stay on disk and be read on demand. *LM: Qwen4 35B-A3B's ~10 GB n-gram table, read at 3–5 MB/s during generation.*

**Ollama's prompt cache.** Ollama keeps the last conversation's KV cache; a new prompt starting with the same tokens skips them. Measuring prompt speed needs a different prompt each time. *LM: 29 of 33 tokens cached on an identical rerun.*

**Contextual embeddings.** A word with two meanings ("python": snake or language) gets one fixed vector in Word2Vec, between its meanings and nearer the more frequent one. A transformer embedding model mixes in the surrounding words through attention, so the same word in two sentences lands in two places. A one-word query has no context, so it lands where the training data mostly used the word. *RAGC.*

**Nearest-neighbour search always returns k.** Search ranks chunks against each other and has no idea of "too far": it always returns the top k, relevant or not. Guards: a minimum similarity (cheap, but the cutoff is per embedding model and must be measured on labelled questions, answerable and not) and a prompt that allows "I don't know" (PR lesson 8). *RAGC.*

## Retrieval and RAG

**MRR@k (mean reciprocal rank).** For each question, 1 / rank of the first right passage in the top k, 0 if none; averaged. One right passage is often enough to answer, so it rewards finding one early, not finding all; recall@k would punish questions with many right passages (5 of 157 at best for k = 5). No model or judge involved, so it has no run-to-run noise and costs nothing: compute it on every question. *RAG: Secukinumab question with 27 right passages, at least 7 holding the whole answer.*

**Floor and ceiling baselines.** Floor: the model answers from memory, no passages. Ceiling: it gets the right passages (perfect retrieval). A retriever is judged by where it lands between them; the gap is all retrieval can add to the answers. A stronger model raises the floor and shrinks that gap, so a weaker model is the better instrument for measuring retrieval. *RAG: open questions 46 → 71 correct of 87; Haiku kept over Opus.*
- **One prompt for every run:** "no passages: answer from memory; passages: answer only from them, else say they don't contain it". A prompt that only says the second makes the floor decline everything and measure the instruction.
- **Score yes/no questions apart,** with always-"Yes" as a reference: it was right 3 times in 4. *RAG: floor 7 of 13, below always-Yes's 10, by declining.*

**An LLM judge.** Compares the answer with the reference answer (an answer can be right in different words). Correctness and grounding are separate questions: the judge sees only the reference, so extra claims it can't check are ignored unless they contradict it. "Partly" = right but missing parts of the reference.
- **Measure its noise on fixed answers:** save the answers, judge them several times, each verdict in a fresh session, count the verdicts that change. Re-running the whole pipeline mixes the answering model's noise in. The changes show up on the fuzzy boundaries (partly vs correct), not on rule-based ones (declined never moved). *RAG: 94 of 100 unanimous over 6 passes; ~2.2 verdicts in 100 differ between two runs.*
- **After a judge-prompt change, re-judge every saved run** so all results share one judge; keep the old verdicts to see what moved.
- **A rule keyed on wording misfires when the wording is the answer:** "the passages don't contain …" was marked declined even where the reference itself said "not reported". *RAG: question 107.*
- **`claude -p` as a judge:** with `ANTHROPIC_API_KEY` in its environment it bills the API, not the plan (about $1.50 for 100 verdicts); `--safe-mode` keeps CLAUDE.md, memory and hooks out of the judge's context.

**Check the "right" labels.** Read the misses before tuning anything. *RAG: 731 passages were only author affiliations ("Author information: (1) Department of …"); for 100 questions every right passage was one, so no retriever could find them. Left out, with the reason written down: it's the data, not the score.*

**Repeated tokens skew BM25.** BM25 adds a score for every query token found in a passage, so generating extra tokens from one word (il, 17a, il-17a, il17a) counts that word several times and lets it outweigh the question's other words. Passages about the term in any context rise. *RAG: hyphen-preserving tokens, MRR 0.841 → 0.836; "IL-17A" went from 67% to 82% of the score.*

**Embedding models count tokens, not words.** Biomedical words split into pieces ("secukinumab" → sec, ##uki, ##n, ##umab; 1.34 tokens per word), and text past the model's limit is cut off without an error. Count with the model's own tokenizer. Rather than cut, split long texts into overlapping pieces (20%: a sentence on a boundary is whole in one piece) and score a passage by its best piece. *RAG: MedCPT, 512 tokens, 4.0% of passages over.*

**Exact terms favour keyword search.** When questions name specific terms that appear word for word in the right passages (drug and gene names), BM25 beats a dense retriever even one trained on the domain; dense search wins when the same thing is said in different words. *RAG: BM25 0.841, MedCPT 0.783.*

**Fusing two retrievers.** Check first whether they miss different questions; the best of the two per question is an upper bound (no fusion knows in advance which to trust). RRF adds 1 / (60 + rank) from each list: ranks only, so scores on different scales need no rescaling, and with its defaults nothing is tuned on the evaluation set. Fuse deeper lists than you keep (100 for a top 10), or a passage at rank 15 in one list can't rise. *RAG: 113 questions found only by MedCPT; upper bound 0.909; RRF 0.864.*

**Reranking with a cross-encoder.** A bi-encoder (MedCPT's query and article models) embeds the question and each passage separately, so passages are embedded once and search is a dot product: fast, but the two never see each other. A cross-encoder reads question and passage together in one input (`[CLS] question [SEP] passage [SEP]`) and scores the pair: more accurate, but one model run per pair, too slow for 40,000 passages. So it reorders only a first stage's top candidates (here the hybrid's top 50). *RAG: MedCPT cross-encoder, MRR 0.866 → 0.885 (14.2% of the gap) but better on only 8 of 10 folds: rejected.*

**When the answer is said in other words.** A passage that states the answer in different words from the question can be missed by every retriever. BM25 can't link synonyms (and a typo in the question removes even an exact match). A dense model compresses the whole passage into one vector that reflects what it is mostly *about*, so one synonymous sentence in an abstract on another main topic doesn't outweigh dozens of abstracts on the question's topic. A known fix is **query rewriting**: before searching, an LLM corrects the question and adds the field's other names for what's asked (here RPKM, FPKM, TPM, "normalised read counts"), so keyword search can match terms the question never used; it costs one small model call per question and changes the search for every question, so it is judged as a change like any other. *RAG: question 1181, "What is a popular mesaure of gene expression in RNA-seq experiments?"; the one passage with the expected RPKM says "widely used … RNA abundance … RNA sequencing"; ranks: BM25 beyond 100, MedCPT 99, hybrid 148.*

**Ties have no order.** `argpartition` promises nothing about equal values, so a top 10 taken from a top 100 can swap two tied passages. Check the same set, not the same order. *RAG: 1 question in BM25, 2 in MedCPT.*

**What a test result can and can't say.** Test close to dev means the choices made on dev weren't fitted to dev: they carry over to new questions. It doesn't say they were the best choices; that comes from the dev comparisons against the alternatives, which the test never sees. *RAG: hybrid 0.876 vs dev 0.866, answers 77.6% vs 76.5%; the expectation (0.83, 71%) allowed for a drop that didn't come.*

**What an LLM call costs, by token kind.** Count input, cache write, cache read and output separately: they're priced very differently (Opus 5.5 per million: $4 input, $8 one-hour cache write, $0.20 cache read, $20 output). A cache read covers only the part identical from the start of the prompt; anything after the first difference is new. In one-off calls (a judge), whatever is written to the cache after the shared part is never read back, so it is pure overhead, and can be the largest cost. Thinking is part of output. *RAG judge via `claude -p`: 2,636 read (Claude Code's prompt, judge prompt, schema), ~924 written (question and answers), 278 output; the cache write was 55% of the $0.0135 per call; 100 calls ≈ 11% of a 5-hour plan session.*

## Reinforcement learning

**State-action value function Q(s, a).** The return if you start in state s, take action a once, then behave optimally. Forcing only the first action makes actions comparable: everything after it is the same (optimal), so Q(s, left) vs Q(s, right) judges just that first step. The best action is argmax_a Q(s, a), and the best return is max_a Q(s, a). In real RL the policy isn't known: Q is learned first and the policy is read off it. *RL, γ = 0.5: Q(2, right) = 12.5 although right is the wrong move from 2; Q(3, right) = 100 × 0.5⁴ = 6.25 (3 → 4 → 3 → 2 → 1).*

**Bellman equation.** Q(s, a) = R(s) + γ · max_a′ Q(s′, a′): "behave optimally from s′" is the best Q at s′, so Q is defined by Q, with no policy in it. Same shape as tree height, height(node) = 1 + max(height(children)): R(s) is the +1, the max over actions is the max over children, terminal states are the leaves (Q = their reward). *RL: Q(3, right) = 0 + 0.5 · max(12.5, 10) = 6.25, the same as following the path.*

**Why the current state's reward is added.** Rewards are the only source of values; the recursion only carries them backward, discounted. Leaving R(s) out works only where it's 0. R(s) is the same for every action at s, so it never changes the choice at s, but it changes the choice at the states leading into s. *RL: with R(3) = −20, Q(4, left) falls from 12.5 to 2.5 and the best action at 4 becomes right (10).*

**γ changes the optimal policy.** A smaller γ discounts the far future more, so a near small reward can beat a far big one, and "behave optimally after" changes with it. *RL, γ = 0.25: at state 4, left 1.5625 vs right 2.5, so right; Q(5, left) = 0.25 · 2.5 = 0.625 (5 → 4 → 5 → 6).*

**Value iteration and bootstrapping.** The rover's states form a graph with cycles (3 → 4 → 3), so plain recursion would never end. Instead: start with a guess for every Q, apply Q ← R + γ · max Q to every pair, repeat until it stops changing; γ < 1 makes it converge. Each update goes one step and trusts the current estimate for the rest (bootstrapping). Unlike a tree search, the best value of each state is stored once and reused, not recomputed on every path (dynamic programming).

**DQN (Deep Q-Network).** A neural network replaces the Q table, because states like the lunar lander's 8 continuous numbers can't be listed. Input x = state + one-hot action (8 + 4 = 12 numbers), output one number, the prediction of Q(s, a). Training data comes from flying the lander (random actions at first): each step gives a tuple (s, a, R, s′), with R and s′ from the simulator, and one tuple is one training example. The label y = R + γ · max Q(s′, a′) is computed, not given: R is real, max Q(s′, ·) is the network's own guess (a forward pass for each of the 4 actions at s′). A network predicts from its weights alone, so it needs no y to give that guess; y is only for training. There is one network, used for both: Q is it before a round's training, Q_new after.

```python
Q = NeuralNetwork(input_size=12, hidden=[64, 64], output_size=1)  # random weights
buffer = []  # replay buffer: most recent 10,000 tuples

def compute_y(R, s_next, Q, gamma):
    q_values = []
    for a2 in actions:                         # nothing, left, main, right
        x_next = concat(s_next, one_hot(a2))
        q_values.append(Q.predict(x_next))     # forward pass, current weights
    return R + gamma * max(q_values)

for round in range(many):
    # 1. fly the lander and record what happens
    s = env.reset()
    for step in range(steps_per_round):
        a = random_action()                    # later: pick the a with highest Q(s, a)
        R, s_next = env.step(a)                # simulator gives reward and next state
        buffer.append((s, a, R, s_next))
        buffer = buffer[-10000:]               # keep only the most recent 10,000
        s = s_next

    # 2. build the training set using the current Q
    X = []
    y = []
    for (s, a, R, s_next) in buffer:
        X.append(concat(s, one_hot(a)))
        y.append(compute_y(R, s_next, Q, gamma))

    # 3. train: Q's weights become Q_new
    Q.fit(X, y)
```

**Why DQN improves from random weights.** At an ending (landing, crash, terminal state) nothing follows, so y = R exactly, correct from round 1. Once the network has learned those, the y's one step before them are correct in the next round, and so on: correct values spread one step backward per round, and the random starting outputs are overwritten. *RL, γ = 0.5, random outputs ≈ 8: tuple (2, left → 1) gets y = 4 in round 1, 50 in round 2; tuple (3, left → 2) gets 4, then 2, then 25 in round 3.*
