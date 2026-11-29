"""Transformer step 5e: blend TF-IDF's and BERT's out-of-fold probabilities (plan_transformer.md, 5e).

No training. w = 0.5, fixed in advance. Judged per seed, then the mean F1 over seeds 42, 43, 44
per fold, against BERT_FOLD_F1_3_SEEDS.
    venv/Scripts/python.exe blend_transformer.py
"""
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import PredefinedSplit, cross_val_predict

import data_analysis
import disaster_tweets as dt
from disaster_tweets_transformer import BERT_FOLD_F1, BERT_FOLD_F1_3_SEEDS, SEEDS, TFIDF_FOLD_F1, log
from look_inside import load

W = 0.5   # TF-IDF's weight in the blend, fixed before any result (option A)


def load_probabilities():
    """One row per tweet and BERT seed: id, fold, target, seed, p_tfidf, p_bert (7613 x 3 rows)."""
    df = load()[["id", "fold", "target", "text"]]
    cv = PredefinedSplit(test_fold=df["fold"])
    df["p_tfidf"] = cross_val_predict(dt.build_pipeline(dt.get_tfidf_base_line()), df.text, df.target,
                                      cv=cv, method="predict_proba")[:, 1]
    got = [f1_score(g.target, g.p_tfidf >= 0.5) for _, g in df.groupby("fold")]
    assert np.allclose(np.round(got, 4), TFIDF_FOLD_F1), got

    # seed 42 from the step 3 run; seeds 43 and 44 from the seed-spread runs
    seed_42 = pd.read_csv(data_analysis.HERE / "oof_bert_all_fold.csv").assign(seed=42)
    others = pd.concat([pd.read_csv(data_analysis.HERE / f"oof_bert_seeds_{name}.csv")
                        for name in ["fold0", "fold1_2", "fold3_4"]])
    # fold 0's seed-spread run also has seed 42: it must be the same run as step 3's
    again = others[others.seed == 42].merge(seed_42, on=["id", "fold"], validate="one_to_one")
    assert len(again) == 1524 and np.allclose(again.p_x, again.p_y, atol=1e-6)
    bert = pd.concat([seed_42, others[others.seed != 42]])[["id", "fold", "seed", "p"]]
    assert sorted(bert.seed.unique()) == SEEDS
    assert not bert.duplicated(["id", "seed"]).any()

    out = df.drop(columns="text").merge(bert.rename(columns={"p": "p_bert", "fold": "fold_bert"}),
                                        on="id", how="inner", validate="one_to_many")
    assert len(out) == 7613 * len(SEEDS)
    assert (out.fold == out.fold_bert).all()
    assert out.groupby("seed").id.nunique().eq(7613).all()
    out = out.drop(columns="fold_bert")

    # BERT's probabilities reproduce the logged F1: seed 42 per fold, and the 3-seed mean per fold
    f1 = out.groupby(["fold", "seed"]).apply(lambda g: f1_score(g.target, g.p_bert >= 0.5)).unstack()
    assert np.allclose(np.round(f1[42], 4), BERT_FOLD_F1), f1[42]
    # atol 1e-4: the constant is the mean of the logged (rounded) per-seed F1, so fold 4 reads 0.7949 not 0.7948
    assert np.allclose(f1.mean(axis=1), BERT_FOLD_F1_3_SEEDS, atol=1e-4), f1.mean(axis=1)
    return out


def main():
    
    all_data = load_probabilities()
    
    print(f"Loaded {len(all_data)} rows: {all_data.id.nunique()} tweets x seeds {SEEDS}; all checks pass")
    print(all_data.head().to_string(index=False))
    # The user's part: the blend with weight W, F1 per fold and seed, the mean over seeds per fold,
    # and the keep rule against BERT_FOLD_F1_3_SEEDS.
    p_tfidf = all_data['p_tfidf']
    p_bert = all_data['p_bert']
    blend = W * p_tfidf + (1 - W) * p_bert
    all_data['blend'] = blend

    #The F1 per fold and seed at the 0.5 cut-off
    #The mean over the seeds for each fold
    folds = all_data['fold'].unique()
    folds.sort()
    seeds=  all_data['seed'].unique()
    seeds.sort()
    f1s_all_folds = {}
    for fold in folds:
        f1_per_fold_per_seed = {}
        for seed in seeds:
            mask = (all_data['fold'] == fold) & (all_data['seed'] == seed)
            data_per_fold_per_seed = all_data[mask]
            labels = data_per_fold_per_seed['target']
            preds = data_per_fold_per_seed['blend'] >= 0.5
            f1_per_fold_per_seed[seed] = f1_score(labels, preds)

        f1s_per_fold = pd.Series(f1_per_fold_per_seed)
        sd = np.std(f1s_per_fold.to_numpy())
        print(f"For fold {fold} F1: {f1s_per_fold.round(4).to_dict()}")
        print(f"mean {f1s_per_fold.mean():.4f}, sd {sd:.4f}, min {f1s_per_fold.min():.4f}, max {f1s_per_fold.max():.4f}")

        f1s_all_folds[fold] = f1s_per_fold.mean()

    f1s = pd.Series(f1s_all_folds)
    sd = np.std(f1s.to_numpy())
    print(f"All folds F1: {f1s.round(4).to_dict()}")
    print(f"mean {f1s.mean():.4f}, sd {sd:.4f}, min {f1s.min():.4f}, max {f1s.max():.4f}")

    dt.keep_rule(BERT_FOLD_F1_3_SEEDS, f1s.to_numpy())

    


if __name__ == "__main__":
    main()
