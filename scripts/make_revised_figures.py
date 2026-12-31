"""Redraws Fig. 2 (all bars and points from the 25 repeated-CV splits) and Fig. 3 (SHAP and gain both from XGBoost).
Usage: python make_revised_figures.py RESULTS_REVISION_DIR ORIGINAL_RESULTS_DIR FIGURES_DIR"""
import sys, json
from pathlib import Path
import pandas as pd
from scipy.stats import spearmanr
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
R, O, F = map(Path, sys.argv[1:4])
plt.rcParams.update({"font.family": "serif", "font.size": 8, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
COL = {"Logistic Regression": "#2a78d6", "XGBoost": "#eb6834"}

# ---- Fig. 2
d = pd.read_csv(R / "fig2_repeated_cv.csv")
fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.3))
A = ["A: All Features", "A: No Ocular Symptoms", "A: Lifestyle + Digital Only", "A: Ocular Symptoms Only"]
for i, (m, c) in enumerate(COL.items()):
    v = [d[(d.Set == s) & (d.Model == m)].ROC_AUC.iloc[0] for s in A]
    x = [j + (i - .5) * .38 for j in range(4)]
    a.bar(x, v, .36, color=c, label=m)
    for p, q in zip(x, v): a.text(p, q + .002, f"{q:.3f}", ha="center", va="bottom", fontsize=6)
    s = d[d.Set.str.startswith("B:") & (d.Model == m)].sort_values("Set").ROC_AUC.tolist()
    b.plot(range(5), s, "-", marker="os"[i], ms=4, lw=1.4, color=c, label=m)
    COL[m] = (c, s[4] - s[3])
a.set_xticks(range(4), ["All\n(26)", "No ocular\n(23)", "Lifestyle+\nDigital (8)", "Ocular\nonly (3)"])
b.set_xticks(range(5), ["Demo.\n(4)", "+Sleep/\nHealth (15)", "+Life-\nstyle (20)", "+Digital\n(23)", "+Ocular\n(26)"])
a.set_ylabel("Mean ROC-AUC (25 CV splits)"); a.set_title("(a) Feature-group ablation", fontsize=8); b.set_title("(b) Incremental addition of groups", fontsize=8)
for x in (a, b):
    x.set_ylim(.45, .625); x.set_yticks([.45, .5, .55, .6]); x.axhline(.5, color="#777", ls="--", lw=.7); x.tick_params(labelsize=7)
b.text(4.15, .4965, "chance (0.50)", fontsize=6, color="#555", ha="right", va="top")
b.annotate(f"+{COL['Logistic Regression'][1]:.4f} (LR)\n+{COL['XGBoost'][1]:.4f} (XGB)", (3.93, .592), xytext=(2.45, .583), fontsize=6.5, va="center", arrowprops=dict(arrowstyle="->", lw=.7))
a.legend(frameon=False, fontsize=6.5, loc="upper center", bbox_to_anchor=(.5, 1.0)); b.legend(frameon=False, fontsize=6.5, loc="upper left")
fig.tight_layout(pad=.4); fig.savefig(F / "ablation_incremental.pdf", bbox_inches="tight")

# ---- Fig. 3 (SHAP and gain both from XGBoost)
s = pd.read_csv(O / "shap_stability_folds.csv").groupby("Feature")["MeanAbsSHAP"].agg(["mean", "std"])
g = pd.read_csv(R / "add_one_feature_xgb.csv").set_index("feature").join(s); assert len(g) == 23
rho, p = spearmanr(g["mean"], g.mean_delta)
l = pd.read_csv(O / "add_one_feature.csv").set_index("feature").join(s); lrho, lp = spearmanr(l["mean"], l.mean_delta)   # same link with the LR gains, quoted in the text
json.dump(dict(spearman_rho=rho, spearman_p=p, gain_min=g.mean_delta.min(), gain_max=g.mean_delta.max(), min_p_holm=g.p_holm.min(), lr_spearman_rho=lrho, lr_spearman_p=lp, lr_gain_min=l.mean_delta.min(), lr_gain_max=l.mean_delta.max()), open(R / "fig3_xgb_summary.json", "w"), indent=1)
short = {"Average screen time": ("Screen time", (-4, -9)), "Smart device before bed": ("Device at bed", (-14, 5)), "Systolic BP": ("Systolic BP", (-9, 5)),
         "Alcohol consumption": ("Alcohol", (-8, 5)), "Heart rate": ("Heart rate", (-10, -9))}
fig, ax = plt.subplots(figsize=(3.5, 2.1))
ax.axhline(0, color="#555", lw=.8)
ax.errorbar(g["mean"], g.mean_delta, xerr=g["std"], fmt="o", ms=3.6, color="#1f4e8c", ecolor="#9db4d3", elinewidth=.7, mew=0)
for f, (n, o) in short.items(): ax.annotate(n, (g["mean"][f], g.mean_delta[f]), xytext=o, textcoords="offset points", fontsize=6.5)
ax.set_ylim(-.015, .012); ax.set_xlabel("Mean |SHAP|, XGBoost (15 refits, bar = SD)", fontsize=7)
ax.set_ylabel(r"$\Delta$ROC-AUC in XGBoost when" "\nadded to the three symptoms", fontsize=7); ax.tick_params(labelsize=6.5)
ax.grid(axis="y", color="#e5e5e5", lw=.5); ax.set_axisbelow(True)
fig.tight_layout(pad=.3); fig.savefig(F / "shap_vs_gain.pdf", bbox_inches="tight")
print(rho, p)
