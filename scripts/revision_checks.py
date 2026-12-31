"""Revision checks asked for by the ICEEICT 2027 reviewers (paper 2991). Training rows only; the test set is never loaded.

Usage: python revision_checks.py Dry_Eye_Dataset.csv OUTDIR [step ...]
Steps: repcv   25 paired ROC-AUC values behind Table IV + Nadeau-Bengio corrected test + Holm       (R5, R6)
       fig2    every Fig. 2 feature set on the same 25 splits, so Fig. 2 and Table IV share one run     (R5, R7)
       addone  add-one-feature gains with XGBoost, same 25 splits, same test                         (R5)
       null    SHAP null reference: the 23 non-ocular columns replaced by shuffled copies            (R7)
       nested  small nested CV on all 26 features                                                    (R7)
"""
import sys, json, time, platform, warnings
from pathlib import Path
import numpy as np, pandas as pd, sklearn, scipy, xgboost
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, RandomizedSearchCV, GridSearchCV, cross_val_score
sys.path.insert(0, str(Path(__file__).resolve().parent))
from revision_common import *
warnings.filterwarnings("ignore")

csv, out = sys.argv[1], Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
steps = sys.argv[3:] or ["repcv", "fig2", "addone", "null", "nested"]
Xtr, ytr = load_train(csv)
splits = list(rcv(5).split(Xtr, ytr))
json.dump(dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__,
               sklearn=sklearn.__version__, xgboost=xgboost.__version__, seed=SEED),
          open(out / "environment.json", "w"), indent=1)


def aucs(mk, cols):
    r = []
    for a, b in splits:
        m = mk().fit(Xtr.iloc[a][cols], ytr.iloc[a])
        r.append(roc_auc_score(ytr.iloc[b], m.predict_proba(Xtr.iloc[b][cols])[:, 1]))
    return np.array(r)


if "repcv" in steps:
    S = {(m, c): aucs(mk, f) for m, mk in MODELS.items() for c, f in CFG.items()}
    pd.DataFrame([dict(Model=m, Configuration=c, Evaluation=i + 1, ROC_AUC=v) for (m, c), a in S.items() for i, v in enumerate(a)]
                 ).to_csv(out / "repeated_cv_auc_scores.csv", index=False)
    # values printed by the original Kaggle run (notebook 01, steps 35-36)
    KG = {("Logistic Regression", "All Features"): (.5958, .0080, .5810, .6098), ("Logistic Regression", "No Ocular Symptoms"): (.5020, .0062, .4913, .5128),
          ("Logistic Regression", "Ocular Symptoms Only"): (.5943, .0082, .5764, .6106), ("XGBoost", "All Features"): (.5904, .0078, .5763, .6034),
          ("XGBoost", "No Ocular Symptoms"): (.5003, .0099, .4847, .5194), ("XGBoost", "Ocular Symptoms Only"): (.5941, .0091, .5709, .6104)}
    chk = pd.DataFrame([dict(Model=k[0], Configuration=k[1], mean=a.mean(), sd=a.std(ddof=1), min=a.min(), max=a.max(),
                             kaggle_mean=KG[k][0], kaggle_sd=KG[k][1], kaggle_min=KG[k][2], kaggle_max=KG[k][3],
                             exact_to_4dp=all(abs(round(u, 4) - v) < 1.01e-4 for u, v in zip((a.mean(), a.std(ddof=1), a.min(), a.max()), KG[k])))
                        for k, a in S.items()])
    chk.to_csv(out / "repeated_cv_check_against_kaggle.csv", index=False); print(chk.round(4).to_string())
    rows = []
    for m in MODELS:
        block = []
        for a, b in [("All Features", "No Ocular Symptoms"), ("Ocular Symptoms Only", "No Ocular Symptoms"), ("All Features", "Ocular Symptoms Only")]:
            block.append(dict(Model=m, Comparison=f"{a} vs {b}", **nadeau_bengio(S[m, a] - S[m, b])))
        for r, p in zip(block, holm([r["p"] for r in block])): r["p_holm"] = p
        rows += block
    r = pd.DataFrame(rows); r.to_csv(out / "table4_corrected_tests.csv", index=False); print(r.to_string())
    # the 5-fold values of Table III, Fig. 2: same folds, only the column order differs
    order = {"file order (Table III)": list(Xtr.columns), "group order (Fig. 2)": ALL}
    o = {k: float(cross_val_score(xgb(), Xtr[c], ytr, cv=cv5, scoring="roc_auc").mean()) for k, c in order.items()}
    json.dump(o, open(out / "xgb_column_order_check.json", "w"), indent=1); print(o)

if "fig2" in steps:
    from sklearn.metrics import balanced_accuracy_score
    g = list(G); inc = {f"{i+1}. +{g[i]}": sum((G[k] for k in g[:i + 1]), []) for i in range(5)}
    sets = {**{"A: " + k: v for k, v in CFG.items()}, "A: Lifestyle + Digital Only": G["Lifestyle"] + G["Digital_Exposure"], **{"B: " + k: v for k, v in inc.items()}}
    rows = []
    for c, f in sets.items():
        for m, mk in MODELS.items():
            u, w = [], []
            for a, b in splits:
                p = mk().fit(Xtr.iloc[a][f], ytr.iloc[a]).predict_proba(Xtr.iloc[b][f])[:, 1]
                u.append(roc_auc_score(ytr.iloc[b], p)); w.append(balanced_accuracy_score(ytr.iloc[b], p >= .5))
            rows.append(dict(Set=c, n=len(f), Model=m, ROC_AUC=np.mean(u), SD=np.std(u, ddof=1), Balanced_Accuracy=np.mean(w)))
    r = pd.DataFrame(rows); r.to_csv(out / "fig2_repeated_cv.csv", index=False); print(r.round(4).to_string())

if "addone" in steps:
    base = aucs(xgb, OC); rows, per = [], {}
    for f in NO:
        d = aucs(xgb, OC + [f]) - base; per[f] = d
        rows.append(dict(feature=f, **nadeau_bengio(d)))
    r = pd.DataFrame(rows); r["p_holm"] = holm(r.p); r = r.sort_values("p").reset_index(drop=True)
    r.to_csv(out / "add_one_feature_xgb.csv", index=False)
    pd.DataFrame(per).rename_axis("Split0").to_csv(out / "add_one_feature_xgb_splits.csv")
    print("XGB symptom-only", base.mean()); print(r.round(4).to_string())

if "null" in steps:
    import shap
    B = 100; t0 = time.time(); s15 = list(rcv(3).split(Xtr, ytr))

    def imp(X):
        r = []
        for a, b in s15:
            m = xgb().fit(X.iloc[a], ytr.iloc[a])
            r.append(np.abs(shap.TreeExplainer(m).shap_values(X.iloc[b])).mean(0))
        return np.array(r)                                  # 15 splits x 26 features
    real = imp(Xtr[ALL])
    rng = np.random.default_rng(SEED); null = []
    for i in range(B):
        X = Xtr[ALL].copy()
        for c in NO: X[c] = rng.permutation(X[c].values)    # each non-ocular column shuffled on its own; symptoms untouched
        null.append(imp(X).mean(0))
        if i % 10 == 9: print("shuffle", i + 1, round(time.time() - t0), "s", flush=True)
    null = np.array(null); k = len(NO)                      # NO are the first 23 columns of ALL
    rm = real.mean(0)
    share = lambda v: 100 * v[..., :k].sum(-1) / v.sum(-1)
    t = pd.DataFrame(dict(feature=NO, real=rm[:k], real_sd=real.std(0, ddof=1)[:k], null_mean=null.mean(0)[:k], null_sd=null.std(0, ddof=1)[:k],
                          null_q95=np.quantile(null, .95, axis=0)[:k]))
    t["ratio"] = t.real / t.null_mean; t["p_perm"] = [(1 + (null[:, j] >= rm[j]).sum()) / (B + 1) for j in range(k)]
    t.to_csv(out / "shap_null_reference.csv", index=False)
    pd.DataFrame(null, columns=ALL).to_csv(out / "shap_null_draws.csv", index=False)
    ns, rs = share(null), share(rm)
    s = dict(n_shuffles=B, real_share_nonocular=float(rs), real_share_mean_of_splits=float(share(real).mean()), null_share_mean=float(ns.mean()),
             null_share_min=float(ns.min()), null_share_max=float(ns.max()), p_share=float((1 + (ns >= rs).sum()) / (B + 1)),
             real_sum=float(rm[:k].sum()), null_sum_mean=float(null[:, :k].sum(1).mean()), real_ocular_mean=float(rm[k:].mean()), null_ocular_mean=float(null[:, k:].mean()),
             n_above_null_q95=int((t.real > t.null_q95).sum()), above=t.feature[t.real > t.null_q95].tolist(), below_null_mean=int((t.real < t.null_mean).sum()))
    json.dump(s, open(out / "shap_null_summary.json", "w"), indent=1)
    print(json.dumps(s, indent=1)); print(t.round(4).to_string())

if "nested" in steps:
    inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    lrg = {"classifier__C": [1e-4, 1e-3, 1e-2, .1, 1, 10], "classifier__class_weight": [None, "balanced"]}
    xg = dict(n_estimators=[50, 100, 250, 500], learning_rate=[.01, .03, .05, .1], max_depth=[1, 2, 3, 4, 6], min_child_weight=[1, 5, 20],
              subsample=[.7, .85, 1.], colsample_bytree=[.5, .7, .85, 1.], reg_lambda=[1, 5, 20])
    rows = []
    for i, (a, b) in enumerate(cv5.split(Xtr, ytr)):
        for m, mk, s in [("Logistic Regression", lr, GridSearchCV(lr(), lrg, scoring="roc_auc", cv=inner)),
                         ("XGBoost", xgb, RandomizedSearchCV(xgb(), xg, n_iter=40, scoring="roc_auc", cv=inner, random_state=SEED))]:
            ev = lambda e: roc_auc_score(ytr.iloc[b], e.predict_proba(Xtr.iloc[b][ALL])[:, 1])
            s.fit(Xtr.iloc[a][ALL], ytr.iloc[a])
            rows.append(dict(Model=m, outer_fold=i + 1, auc_predefined=ev(mk().fit(Xtr.iloc[a][ALL], ytr.iloc[a])), auc_tuned=ev(s), best=json.dumps(s.best_params_)))
            print(rows[-1], flush=True)
    r = pd.DataFrame(rows); r.to_csv(out / "nested_cv.csv", index=False)
    print(r.groupby("Model")[["auc_predefined", "auc_tuned"]].agg(["mean", "std"]).round(4))
