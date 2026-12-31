"""Shared pieces for the revision checks. Cleaning, feature groups, split, seed and model settings are
copied unchanged from notebooks/01_main_pipeline.ipynb and scripts/extra_checks.py."""
import numpy as np, pandas as pd
from scipy.stats import t as tdist
from sklearn.model_selection import train_test_split, StratifiedKFold, RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

SEED = 42
G = {"Demographic": ["Gender_Male", "Age", "Height", "Weight"],
     "Sleep_Health": ["Sleep duration", "Sleep quality", "Stress level", "Systolic BP", "Diastolic BP", "Heart rate",
                      "Sleep disorder", "Wake up during night", "Feel sleepy during day", "Medical issue", "Ongoing medication"],
     "Lifestyle": ["Daily steps", "Physical activity", "Caffeine consumption", "Alcohol consumption", "Smoking"],
     "Digital_Exposure": ["Smart device before bed", "Average screen time", "Blue-light filter"],
     "Ocular_Symptoms": ["Discomfort Eye-strain", "Redness in eye", "Itchiness/Irritation in eye"]}
ALL = sum(G.values(), [])
OC = G["Ocular_Symptoms"]
NO = [f for f in ALL if f not in OC]
CFG = {"All Features": ALL, "No Ocular Symptoms": NO, "Ocular Symptoms Only": OC}


def load_train(csv):
    """Returns ONLY the training part. The locked test rows are dropped here, so no revision check can use them."""
    df = pd.read_csv(csv)
    bp = df["Blood pressure"].astype(str).str.strip().str.extract(r"^(\d{2,3})/(\d{2,3})$").astype(int)
    df["Systolic BP"], df["Diastolic BP"] = bp[0], bp[1]
    df = df.drop(columns=["Blood pressure"])
    yn = G["Ocular_Symptoms"] + ["Sleep disorder", "Wake up during night", "Feel sleepy during day", "Caffeine consumption",
         "Alcohol consumption", "Smoking", "Medical issue", "Ongoing medication", "Smart device before bed", "Blue-light filter"]
    for c in yn:
        df[c] = df[c].astype(str).str.strip().map({"N": 0, "Y": 1})
    df["Gender_Male"] = (df["Gender"].astype(str).str.strip() == "M").astype(int)
    df = df.drop(columns=["Gender"])
    df["Dry_Eye"] = df["Dry Eye Disease"].astype(str).str.strip().map({"N": 0, "Y": 1})
    df = df.drop(columns=["Dry Eye Disease"])
    df = df.loc[~(df["Systolic BP"] <= df["Diastolic BP"])].reset_index(drop=True)
    assert len(df) == 19989
    X, y = df.drop(columns=["Dry_Eye"]), df["Dry_Eye"]
    Xtr, _, ytr, _ = train_test_split(X, y, test_size=0.20, random_state=SEED, stratify=y)
    assert len(Xtr) == 15991
    return Xtr, ytr


def lr():
    return Pipeline([("scaler", StandardScaler()),
                     ("classifier", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED))])


def xgb(**kw):
    p = dict(n_estimators=250, learning_rate=0.05, max_depth=4, min_child_weight=1, subsample=0.85, colsample_bytree=0.85,
             objective="binary:logistic", eval_metric="logloss", tree_method="hist", random_state=SEED, n_jobs=-1, verbosity=0)
    p.update(kw)
    return XGBClassifier(**p)


MODELS = {"Logistic Regression": lr, "XGBoost": xgb}
cv5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
rcv = lambda r: RepeatedStratifiedKFold(n_splits=5, n_repeats=r, random_state=SEED)


def nadeau_bengio(d, test_over_train=0.25):
    """Corrected resampled t-test on paired split differences d (same formula as scripts/add_one_feature.py).
    var = s^2 * (1/k + n_test/n_train), df = k-1. Returns mean, se, t, df, p and the matching 95% interval."""
    d = np.asarray(d, float)
    k = len(d)
    se = np.sqrt(d.var(ddof=1) * (1 / k + test_over_train))
    t = d.mean() / se
    h = tdist.ppf(0.975, k - 1) * se
    return dict(mean_delta=d.mean(), se=se, t=t, df=k - 1, p=2 * tdist.sf(abs(t), k - 1), ci_lo=d.mean() - h, ci_hi=d.mean() + h)


def holm(p):
    p = np.asarray(p, float); m = len(p); o = np.argsort(p); out = np.empty(m)
    out[o] = np.minimum(1, np.maximum.accumulate((m - np.arange(m)) * p[o]))
    return out
