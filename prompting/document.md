# ML concepts

Concepts that came up while working on the problems in this repo, each in a few lines: what it is, and where it came up. Mostly the ones that were new, or that I had wrong at first. The per-problem `feature_notes.md` files record the decisions column by column; this file collects the ideas behind them.

Where: **T** = [Titanic](titanic/feature_notes.md), **HP** = [House Prices](house-prices/feature_notes.md), **GMSC** = Give Me Some Credit (`give-me-some-credit/`), **CC** = [credit card clustering](credit-card-clustering/feature_notes.md), **DR** = [Digit Recognizer](digit-recognizer/feature_notes.md), **API** = [credit risk API](credit-api/README.md), **GPT** = [GPT from scratch](gpt-from-scratch/learning_notes.md) (Karpathy's "Let's build GPT", built by hand on Tiny Shakespeare), **HF** = [Hugging Face demo](hugging-face-demo/main.py) (the Hugging Face course, chapter 3: `bert-base-uncased` fine-tuned on MRPC, 3,668 sentence pairs, "do the two sentences mean the same?"), **DT** = [Disaster Tweets](disaster-tweets/feature_notes.md) (7,613 tweets, disaster or not, scored by F1), **RL** = reinforcement learning course videos (Mars rover: states 1–6, rewards 100, 0, 0, 0, 0, 40, states 1 and 6 terminal; no code in this repo).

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

