"""Rebuilds Table 3 of Ling et al. (Front. Med. 2026, 13:1942816) from the same Kaggle file.
Unadjusted logistic models of DED on screen time inside each subgroup, odds ratios per 10 hours.
Usage: python ling_table3_check.py Dry_Eye_Dataset.csv OUT.csv"""
import sys, numpy as np, pandas as pd
from statsmodels.formula.api import logit
d = pd.read_csv(sys.argv[1]); d.columns = [c.strip() for c in d.columns]
bp = d["Blood pressure"].str.split("/", expand=True).astype(float); yes = lambda c: (d[c] == "Y").astype(int)
X = pd.DataFrame({"y": yes("Dry Eye Disease"), "screen": d["Average screen time"]})
X["Male"] = (d["Gender"] == "M").astype(int)
FLAGS = ["Sleep disorder", "Wake up during night", "Feel sleepy during day", "Caffeine consumption", "Alcohol consumption",
         "Smoking", "Medical issue", "Ongoing medication", "Smart device before bed"]
for c in FLAGS: X[c] = yes(c)
cut = lambda v, b: pd.cut(v, b, labels=[0, 1, 2]).astype(int)
X["Age tertile"] = cut(d["Age"], [17, 26, 35, 45]); X["Systolic BP tertile"] = cut(bp[0], [0, 106, 123, 140]); X["Diastolic BP tertile"] = cut(bp[1], [0, 69, 79, 90])
X["BMI tertile"] = pd.qcut(d["Weight"] / (d["Height"] / 100) ** 2, 3, labels=[0, 1, 2]).astype(int)
# published odds ratio, lower and upper limit; level 0/1/2 = no/yes or low/middle/high; for Male 0 = female, 1 = male
P = {"Male": [(1.4, 1.2, 1.6), (1.1, .9, 1.2)], "Sleep disorder": [(1.2, 1., 1.4), (1.2, 1., 1.4)], "Wake up during night": [(1.2, 1., 1.4), (1.2, 1., 1.4)],
     "Feel sleepy during day": [(1.1, .9, 1.3), (1.3, 1.1, 1.5)], "Caffeine consumption": [(1.1, .9, 1.2), (1.4, 1.2, 1.6)], "Alcohol consumption": [(1.2, 1., 1.4), (1.2, 1.1, 1.5)],
     "Smoking": [(1.3, 1.1, 1.5), (1.1, 1., 1.3)], "Medical issue": [(1.1, 1., 1.3), (1.3, 1.1, 1.5)], "Ongoing medication": [(1.2, 1., 1.4), (1.2, 1., 1.4)],
     "Smart device before bed": [(1.2, 1., 1.4), (1.2, 1., 1.4)], "Age tertile": [(1.2, 1., 1.5), (1.4, 1.1, 1.7), (1.1, .9, 1.3)],
     "Systolic BP tertile": [(1.2, 1., 1.4), (1.3, 1.1, 1.6), (1.1, .9, 1.4)], "Diastolic BP tertile": [(1.1, .9, 1.3), (1.2, 1., 1.5), (1.3, 1.1, 1.5)],
     "BMI tertile": [(1.2, 1., 1.4), (1.2, 1., 1.5), (1.2, 1., 1.5)]}
rows = []
for v, levels in P.items():
    for g, pub in enumerate(levels):
        s = X[X[v] == g]; m = logit("y ~ screen", s).fit(disp=0); b = m.params["screen"]; lo, hi = m.conf_int().loc["screen"]
        got = np.exp(10 * np.array([b, lo, hi]))
        rows.append(dict(subgroup=v, level=g, n=len(s), or_per_10h=got[0], lo=got[1], hi=got[2], p=m.pvalues["screen"],
                         published=f"{pub[0]} ({pub[1]}-{pub[2]})", match=bool((np.abs(got - pub) <= .0501).all())))
r = pd.DataFrame(rows); r.to_csv(sys.argv[2], index=False); print(r.round(4).to_string())
o = r[r.subgroup != "Male"]; print("other subgroups matching:", o.match.sum(), "of", len(o), "| sex rows matching:", r[r.subgroup == "Male"].match.sum(), "of 2")
