# Disaster Tweets: the transformer plan

Fine-tune a pretrained transformer on the same task, on the **same grouped folds** (`folds.csv`), so every result compares fold by fold with the TF-IDF model. The TF-IDF plan is in [plan.md](plan.md); its decisions and results are in [feature_notes.md](feature_notes.md).

- **The bar:** the final TF-IDF model, grouped CV F1 **0.7476 ± 0.012** (per fold 0.7247, 0.7516, 0.7490, 0.7555, 0.7571), Kaggle 0.79374. Honest scores quoted for fine-tuned BERT-type models are about 0.83–0.84 on Kaggle.
- **Why a transformer should help:** the learning curve was still rising (about +0.03 F1 per doubling of the tweets), and no setting of bag of words got more out of these tweets. A pretrained model brings what it learned from billions of words: the "more data" the curve asks for. And it reads words in context ("my mixtape is fire" against "the forest is on fire"), which bag of words can't.
- **What carries over from the Hugging Face demo** ([main.py](../hugging-face-demo/main.py)): `AutoModelForSequenceClassification` adds a new random `Linear(768, 2)` head; `set_seed(seed)` goes **before** `from_pretrained`, or the head starts differently each run; `Trainer` with `compute_metrics`; checkpoints in `output_dir` hold the optimizer state and are for resuming, not for keeping.
- **What's new here:** five fine-tunes per comparison (one per fold) instead of one; a metric (F1) that must be computed per fold the same way as in `cross_validate`; and the epoch count must not be chosen by looking at the validation fold (see step 2).
- **Who writes what** (as before): **the user** writes the fold loop, the training and anything that could leak (epoch choice, seeds, what the model sees); **Claude** writes the analysis, the plots and the setup. The user reviews Claude's code.
- **Layout:** `transformer.py` (the user's: fold loop, training, out-of-fold predictions, submission); out-of-fold probabilities saved per run (`oof_<run>.csv`: `id`, `fold`, `p`) for analysis and a possible blend; model files and checkpoints not in git.
- **Commits:** one per step, with its section in `feature_notes.md` ("Transformer" part); new concepts go into `concepts.md`.
- **Compute:** RTX 4070 SUPER (12 GB), the venv already has torch with CUDA, transformers, datasets, accelerate, evaluate. Tweets are short: median **33** BERT tokens, 95% within 53, the longest 84. So `max_length=96` (or dynamic padding) covers every tweet, and one fine-tune of a base model should take a few minutes.

## Step 1: one fold, end to end (user)

1. Fold 0 only: train on folds 1–4, evaluate on fold 0. `bert-base-uncased`, the course's settings (learning rate 5e-5, batch size 8 to 32, **3 epochs**), seeded.
2. `compute_metrics` returns F1 on class 1 (plus precision, recall, accuracy), from argmax of the logits, so it matches `cross_validate`'s F1 at a 0.5 cut-off.
3. Save fold 0's probabilities (softmax of the logits, column 1) with their `id`.

How to write it:
- **Data:** merge `train.csv` with `folds.csv` on `id`; fold 0 is the validation part, folds 1–4 the training part. Each part becomes a `datasets.Dataset` (`Dataset.from_pandas`) with `text`, `label` and `id`. Tokenize with `truncation=True, max_length=96`; a `DataCollatorWithPadding` pads each batch (as in the demo).
- **Seed:** `set_seed(SEED)` before `from_pretrained(..., num_labels=2)`.
- **`TrainingArguments`:** `num_train_epochs=3`, `learning_rate=5e-5`, `per_device_train_batch_size=16`, `bf16=True` (the 4070 supports it; faster), `report_to="none"`.
  - **`eval_strategy="no"`**, then one `trainer.predict()` on fold 0 after training. Scoring fold 0 after every epoch would show which epoch was best, and step 2's epoch decision would then be shaped by the validation tweets.
  - **`save_strategy="no"`**: no checkpoints (GBs each); the `output_dir` itself goes in `.gitignore`.
- **After training:** `p = softmax(logits)[:, 1]`; save `id`, `fold`, `p` to `oof_bert_fold0.csv`; recompute F1 from `p ≥ 0.5` with `f1_score` and compare it with `compute_metrics`.
- **Assert:** no fold 0 `id` is in the training part.
- Run output goes into `output.txt` (gitignored).

**Prediction first:** fold 0's F1 (TF-IDF scored 0.7247 there, its hardest fold), and the minutes per epoch. **The user's prediction (2026-11-25): F1 0.83, about 1 minute per epoch.**

**Check:** the F1 recomputed from the saved probabilities (`p ≥ 0.5`) with `sklearn.metrics.f1_score` equals what `compute_metrics` printed; the validation tweets of fold 0 never reach the training set (an assert on the ids).

## Step 2: decisions before the full CV (user, written in feature_notes.md before any 5-fold run)

1. **The number of epochs:** fixed in advance (the course's 3), or chosen inside each fold's training part (a grouped split of the training part, as with C and the cut-off). **Not** by watching fold *k*'s validation F1 and keeping the best epoch: that choice is fitted to the tweets that score it (step 4 of the TF-IDF plan, the cut-off, was the same trap).
   **Changed 2026-11-27:** fixed at 3 after fold 0's check curves came out flat (means 0.7824–0.7854 over 1–5 epochs; see feature_notes.md). Steps 3 and 5 use 3 epochs, no check split.
2. **Seeds:** a fine-tune's score varies with the seed (the head's start and the batch order; the demo's unseeded run scored 0.79 accuracy against 0.855 seeded). Decide how many seeds per fold (1 is cheap; 3 shows the spread), and how a comparison uses them (the mean over seeds, per fold).
3. **The keep rule for transformer changes:** the TF-IDF rule (all 5 folds won, mean gain ≥ 0.008), or a different one written now, given that seed noise adds to fold noise.
4. **What the model sees:** the text only, as TF-IDF did. Keyword is a later change (step 5).
5. **The seed-spread run (user):** (as first planned; after the epoch change, only the last part, 3 seeds × 3 epochs on folds 1–4, is rerun) fold 0 only, 3 seeds (42, 43, 44), the step 1 code turned into functions so step 3 is a loop over folds:
   - Split the training part (folds 1–4) with `StratifiedGroupKFold(5, shuffle=True, random_state=SEED)` on the normalised text; the first split gives inner-train (≈ 4,870) and check (≈ 1,220), the same for all seeds.
   - Per seed: one 5-epoch run on inner-train, `eval_strategy="epoch"` on the check part (never fold 0); the check F1 per epoch from `trainer.state.log_history`.
   - Average the 3 check curves; *n* = the best average epoch (a tie → fewer epochs).
   - Per seed: a fresh model on the whole training part for *n* epochs, `eval_strategy="no"`; predict fold 0 once; F1 at `p ≥ 0.5`.
   - Print the curves, *n*, fold 0's F1 per seed with mean and sd, and the time; save `oof_bert_seeds_fold0.csv` (`id`, `fold`, `seed`, `p`).
   - The sd decides step 5's seed count: above 0.003 → 3 seeds.

**Check:** no id shared between inner-train, check and fold 0, no group across inner-train and check; 5 check scores per seed.

## Step 3: the transformer baseline, 5 folds (user)

1. The fold loop over `folds.csv`: for each fold, a fresh seeded model, trained on the other four folds, scored on this one. Out-of-fold probabilities for all 7,613 tweets saved.
2. Print F1 per fold, mean and sd, and the time.
3. Compare with the TF-IDF model **fold by fold** with the keep rule.

**Prediction first:** the mean CV F1, and whether it passes the keep rule against TF-IDF. **The user's prediction (2026-11-27): mean 0.79, passes (fold 0, TF-IDF's hardest, already won by 0.057).**

**Check:** every tweet gets exactly one out-of-fold probability; the per-fold F1 matches the printed one.

## Step 4: look inside (Claude)

1. **Where the two models disagree:** tweets the transformer gets right and TF-IDF wrong, and the reverse, per class (out-of-fold, same folds). Does the transformer fix the metaphors ("I'm On Fire.") and the news-style false alarms?
2. **The mistakes left:** the most confident false positives and negatives; how many are in the 66 conflicting groups (label noise neither model can fix).
3. **The cut-off:** F1 against the cut-off on the out-of-fold probabilities (reading only, as in the TF-IDF step 4).
4. **Fold 1:** does it still lose to the others?

**Check:** the user reads the disagreements and predicts which step 5 change helps most. **The user's prediction (2026-11-27): 5a (a model pretrained on tweets: it has seen more tweets); the blend (5e) won't help, since the metaphors and news-style false alarms stay false alarms in both models.**

## Step 5: improvements, one at a time (user, judged by the keep rule)

| | Change | Why it might help |
|---|---|---|
| 5a | a model pretrained on tweets (`cardiffnlp/twitter-roberta-base` or `vinai/bertweet-base`) | it has seen hashtags, @mentions, slang and t.co links in pretraining |
| 5b | `keyword` in the input (`"keyword: earthquake. text…"`) | TF-IDF's keyword change was the closest to passing (+0.007, 4 of 5 folds) |
| 5c | a larger model (`roberta-large`, `bert-large`) | more capacity; about 3 times the time, and less stable on small data |
| 5d | the cut-off chosen inside the folds | as TF-IDF's 5g |
| 5e | blend: the average of TF-IDF's and the transformer's probabilities (weight fixed in advance, e.g. 0.5, or chosen inside the folds) | the two models make different mistakes; the deferred "blending / stacking" from House Prices |

Each change is compared with the current transformer fold by fold; the simpler version stays unless the change clears the rule.

**5a, as planned (2026-11-27):** `cardiffnlp/twitter-roberta-base` (not BERTweet: slow tokenizer only, its own normalisation). Same recipe as the baseline (seed 42, 3 epochs, lr 5e-5, batch 16, `max_length=96`, same folds); the text preprocessed as in pretraining (`@…` → `@user`, `http…` → `http`); token lengths logged before training (0 over 96 expected); a fold that collapses (loss stays near 0.69) is reported, and a lower learning rate is a separate change. Keep rule against BERT's per-fold F1, 1 seed. **The user's prediction: mean 0.81, passes.**

**5b, as planned (2026-11-28):** BERT with the input `"keyword: {keyword}. {text}"` (keyword URL-decoded; missing → `none`), built before the fold loop, the same for every fold; otherwise the baseline recipe, no tweet preprocessing. Keep rule against BERT's per-fold F1; `oof_bert_keyword.csv`. **The user's prediction: mean gain +0.009, 4 of 5 folds won (so rejected by the all-folds condition).**

**5e, as planned (2026-11-29):** no training. Blend = 0.5 × TF-IDF's out-of-fold probability + 0.5 × BERT's, weight fixed in advance (option A; a weight chosen per fold would be a separate change, decided before seeing this result). TF-IDF's probabilities recomputed on the same folds (as step 4); BERT's for seeds 42, 43, 44 from `oof_bert_all_fold.csv` and `oof_bert_seeds_fold0.csv`, `_fold1_2.csv`, `_fold3_4.csv`, each checked against its logged F1. Per seed, F1 per fold at the 0.5 cut-off; then the mean over the 3 seeds per fold, judged by the keep rule against `BERT_FOLD_F1_3_SEEDS`. The F1 scores are averaged, not the seeds' probabilities: averaging probabilities is a seed ensemble, a different change. **The user's prediction: mean near 0.7981 (unsure of the direction), at most 4 of 5 folds won, rejected.**

**5c, as planned (2026-11-30):** `roberta-large` with its standard recipe from the RoBERTa paper, fixed before any result and judged as one change (option B): learning rate 1e-5, warm-up over the first 6% of steps (`warmup_steps=0.06`: transformers 5 dropped `warmup_ratio` and reads a value below 1 as a fraction), 3 epochs, batch 16, bf16, `max_length=96`, no preprocessing; token lengths re-checked (RoBERTa's tokenizer differs from BERT's). Seeds 42, 43, 44 on all 5 folds (15 runs, about 40 minutes), a fold's score the mean over seeds, keep rule against `BERT_FOLD_F1_3_SEEDS`. A run that collapses (loss stays near 0.69, one label for every tweet) is reported, not rerun with another seed. If 5c passes, how much the recipe alone gives (BERT-base at lr 1e-5 with warm-up) is a separate check. **The user's prediction: mean gain +0.006, 4 of 5 folds won (so rejected).**

## Step 6: submission

1. **The final model:** decide between (a) one model fine-tuned on all 7,613 tweets with the step 2 epoch count, or (b) the average of the five fold models' probabilities on test (no extra training; each model saw 80% of the tweets). Write the choice and why before predicting.
2. Write `submission_transformer.csv`, checked against `sample_submission.csv` (as `create_submission`); submit.
3. **Expected score written first,** using what step 7 of the TF-IDF plan showed: Kaggle came out about 0.046 above grouped CV.

**Check:** the Kaggle score against the expectation, and against TF-IDF's 0.79374.

**Step 6, as decided (2026-11-29):** both (a) and (b), each with seeds 42, 43, 44 and the baseline recipe (bert-base-uncased, 3 epochs, no preprocessing; 5a, 5b, 5e were rejected). Test probabilities averaged over all of a way's models (3 for (a), 15 for (b)), then p ≥ 0.5. The seed average is untested by CV (a seed ensemble). Both are submitted to learn which way works better here; the two Kaggle scores are not used to choose later changes, which stay judged on CV (5c next). The fold runs of (b) also predict their validation fold, compared with the saved out-of-fold probabilities. Written by Claude at the user's request (`final_runs`, `write_submission`). **The user's prediction: the same gap as TF-IDF (+0.046 over CV), so about 0.844 for both.**

**Step 6 again, roberta-large (2026-11-30):** the kept 5c model (lr 1e-5, warm-up 6%), the 5 fold models × 3 seeds as BERT's (b); each fold model reproduced its saved out-of-fold probabilities exactly; test probabilities averaged over the 15, p ≥ 0.5. **The user's prediction, written before submitting: Kaggle 0.843** (BERT's fold models: 0.84033).

## Progress

| Step | Result | Date |
|---|---|---|
| 1 one fold | fold 0: BERT F1 0.7816 vs TF-IDF 0.7247 (+0.057); 17 s per epoch; checks pass | 2026-11-26 |
| 2 decisions | epochs chosen inside each fold (one check split, up to 5 epochs, seed curves averaged, retrain on the whole training part); seed spread measured on fold 0 first, 1 seed for the baseline, 3 for step 5 if the seed sd is above 0.003; keep rule unchanged; text only. Epochs then fixed at 3 (fold 0's check curves flat over 1–5). Seed-spread run: fold 0 F1 0.7816 / 0.7847 / 0.7848, sd 0.0018 → 1 seed for step 5; step 1 reproduced | 2026-11-27 |
| 3 baseline, 5 folds | BERT CV F1 **0.7951 ± 0.008** (0.7816, 0.7964, 0.8061, 0.7997, 0.7920) vs TF-IDF 0.7476: all 5 folds won, mean gain +0.048, kept; predicted 0.79 and a pass; 3.8 min; checks pass | 2026-11-27 |
| 4 look inside | BERT's gain is recall (misses 983 → 699, false alarms 562 → 626); agrees with TF-IDF on 84.8%, shares 56% of its mistakes; does not fix the metaphors and news-style false alarms (17 of TF-IDF's 20 most confident ones), whose labels are disputed; overconfident (77% of p below 0.05 or above 0.95); cut-off flat (best 0.74, +0.002), so 5d is unlikely; fold 0 has the most tweets both models get wrong | 2026-11-27 |
| 5 improvements | 5a twitter-roberta-base: 0.7990 ± 0.010, +0.0039, 4 of 5 folds (fold 4 −0.011), rejected (predicted 0.81, pass); 5b keyword: 0.7994 ± 0.013, +0.0042, 4 of 5 (fold 3 −0.014), rejected (predicted +0.009, 4 of 5); seed sd remeasured (pooled 0.0046 → 0.0056 over 45 runs), so 3 seeds per change (option A); on 3 seeds BERT 0.7981, 5a +0.0014 (3 of 5), 5b +0.0028 (4 of 5), both rejected (predicted); 5e blend w 0.5: 0.7994, +0.0013, 3 of 5, rejected (predicted near 0.7981, at most 4 of 5); changes about 1.5% of predictions, precision up, recall down; **5c roberta-large (lr 1e-5, warm-up 6%): 0.8082, +0.0101, all 5 folds, KEPT** (predicted +0.006, 4 of 5); no collapse in 15 runs | 2026-11-28 to 30 |
| 6 submission | BERT, seeds 42–44 averaged: (a) all 7,613 tweets Kaggle **0.83634**, (b) 5 fold models **0.84033** (agree on 95.9% of test); TF-IDF 0.79374; predicted about 0.844 (the TF-IDF gap); fold runs reproduce the saved out-of-fold p exactly; then roberta-large (5c, kept), 5 fold models × 3 seeds: **Kaggle 0.84860** (CV 0.8082; predicted 0.843) | 2026-11-29, 30 |
