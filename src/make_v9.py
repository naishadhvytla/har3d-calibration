"""
make_v9.py TABLES_DIR GENERATED_DIR [REVIEW_COPULA_JSON]

Tables and macros of the final revision (Stages 9j and 9k of the notebook):
  generated/tab_dependence.tex   Table 4 with the copula null      copula_pooled.csv, pooled_dependence.csv
  generated/tab_estimators.tex   Table 5, copula column            estimator_sensitivity.csv, copula_estimators.csv
  generated/tab_copula.tex       dependence estimates, size, power copula_dependence.csv, copula_clip_bias.csv,
                                                                    copula_size.csv, copula_power.csv, power_pooled.csv
  generated/tab_calsize.tex      calibration-set size              calibration_size.csv
  generated/numbers_v9.tex       macros quoted in the text         all of the above, per_class_copula.csv,
                                                                    power_shapes.csv, copula_separability.csv
Run after make_revision.py (it replaces two of its tables).
"""
import csv
import sys
from pathlib import Path

T, G = Path(sys.argv[1]), Path(sys.argv[2])
SMALL = ["action3d", "daily", "utkinect"]
LABEL = {"action3d": "MSR-Action3D", "daily": "DailyActivity3D", "utkinect": "UTKinect"}
MAC = {}


def rd(name):
    return list(csv.DictReader(open(T / name)))


def pv(p):
    p = float(p)
    if p < 0.001:
        return r"$<$0.001"
    return f"{p:.4f}" if p < 0.01 else f"{p:.3f}"


def mac(name, val):
    MAC[name] = str(val)


def num(x, d=3):
    x = float(x)
    s = f"{abs(x):.{d}f}"
    return ("$-$" if x < 0 and float(s) != 0 else "") + s


def write(name, text):
    (G / name).write_text(text)
    print("wrote", G / name)


ALPH = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
DSM = {"action3d": "Action", "daily": "Daily", "utkinect": "UT"}

# ------------------------------------------------------------ dependence estimates
dep = {r["dataset"]: r for r in rd("copula_dependence.csv")}
_js = T.parent / "review_copula.json"          # unrounded estimates, where available
if _js.exists():
    import json
    for ds, d in json.loads(_js.read_text())["dependence"].items():
        for k_csv, k_js in (("rho", "rho"), ("rho_lo95", "rho_lo"), ("rho_hi95", "rho_hi"),
                            ("tau", "tau"), ("tau_lo95", "tau_lo"), ("tau_hi95", "tau_hi")):
            dep[ds][k_csv] = d[k_js]
bias = rd("copula_clip_bias.csv")
for ds in SMALL:
    d, k = dep[ds], DSM[ds]
    mac(f"rhoHat{k}", f"{float(d['rho']):.3f}")
    mac(f"rhoLo{k}", f"{float(d['rho_lo95']):.3f}")
    mac(f"rhoHi{k}", f"{float(d['rho_hi95']):.3f}")
    mac(f"tauCop{k}", f"{float(d['tau']):.3f}")
    mac(f"tauLo{k}", f"{float(d['tau_lo95']):.3f}")
    mac(f"tauHi{k}", f"{float(d['tau_hi95']):.3f}")
    mac(f"rhoZero{k}", f"{100 * float(d['bootstrap_share_rho_zero']):.0f}")
    mac(f"disp{k}", f"{float(d['dispersion_ratio']):.2f}")
    b = [r for r in bias if r["dataset"] == ds]
    bt = [r for r in b if abs(float(r["tau"]) - float(d["tau_stage9d"])) < 1e-6] or b[:1]
    b10 = [r for r in b if abs(float(r["tau"]) - 0.10) < 1e-6]
    mac(f"biasMean{k}", num(bt[0]["mean_bias"], 4))
    mac(f"biasAbs{k}", f"{float(bt[0]['mean_abs_bias']):.4f}")
    mac(f"biasMax{k}", f"{float(bt[0]['max_abs_bias']):.3f}")
    if b10:
        mac(f"biasAbsTen{k}", f"{float(b10[0]['mean_abs_bias']):.4f}")
        mac(f"biasMaxTen{k}", f"{float(b10[0]['max_abs_bias']):.3f}")
        mac(f"biasShareTen{k}", f"{100 * float(b10[0]['share_abs_bias_gt_0.01']):.0f}")

# ------------------------------------------------------------ Table 4
pd_old = [r for r in rd("pooled_dependence.csv") if r["estimator"] == "aece15"]
old = {(r["null"], r["tau"]): r for r in pd_old}
cp = rd("copula_pooled.csv")
sd_ind = float(old[("independent", "0")]["null_sd"])


def row(lab, r, var=None):
    var = (float(r["null_sd"]) / sd_ind) ** 2 if var is None else var
    k = r["test_sets_positive"]
    k = k if "/" in str(k) else f"{k}/12"
    s = (f"{lab} & {num(r['mean_excess'], 4)} & {float(r['null_sd']):.4f} & {var:.1f} & {pv(r['p'])} & {k}")
    for ds in SMALL:
        s += f" & {num(r[ds + '_mean_excess'])} & {pv(r[ds + '_p'])} & {r[ds + '_test_sets_positive']}"
    return s + "\\\\\n"


est_row = [r for r in cp if r["null"] == "copula, estimated rho"][0]
up_row = [r for r in cp if r["null"] == "copula, upper 95% bound of rho"][0]
grid = [r for r in cp if r["null"] == "copula, fixed rho"]
body = row("independent cells", old[("independent", "0")], 1.0)
body += row("clip-coupled", old[("coupled", "0")])
body += row(r"copula, $\hat\rho$", est_row)
body += row(r"copula, upper bound of $\rho$", up_row)
body += "\\midrule\n"
for r in grid:
    if float(r["rho"]) == 0:
        continue
    body += row(rf"copula, $\rho={float(r['rho']):g}$", r)
body += "\\midrule\n"
body += row(r"additive, $\hat\tau$", old[("clustered", "estimated")])
rho_txt = ", ".join(f"${float(dep[ds]['rho']):.3f}$ $[{float(dep[ds]['rho_lo95']):.3f},{float(dep[ds]['rho_hi95']):.3f}]$"
                    for ds in SMALL)
write("tab_dependence.tex", r"""\begin{table*}[t]
\caption{The pooled excess adaptive ECE of the 240 small-dataset cells under
null models of increasing dependence (Sec.~\ref{sec:dependence}). Independent
cells: every cell drawn on its own, the implicit assumption of a test that
treats cells or test sets as independent. Clip-coupled: one draw per clip
decides every prediction of that clip. Copula: clip-coupled, with the latent
values of the clips of one subject correlated by $\rho$ \eqref{eq:copula};
every prediction stays correct with probability equal to its confidence.
$\hat\rho$ is the per-dataset estimate with its $95\%$ subject-bootstrap
interval (""" + rho_txt + r""" for MSR-Action3D, DailyActivity3D and UTKinect);
the middle rows fix $\rho$ for every dataset; upper bound: the upper end of
the $95\%$ interval of each dataset. The last row is the additive subject
null of the previous version at its $\hat\tau$, whose clipping does not
preserve the marginals (Table~\ref{tab:copula}). Excess: mean over test sets of the within-test-set mean excess
over the floor of that null; s.d.: standard deviation of that statistic under
the null; var.: its variance relative to independent cells; $k$: test sets
with positive excess. $p$: one-sided Monte-Carlo value ($5{,}000$ draws for
the first four rows and the last, $2{,}000$ for the others; $<$0.001 marks
values below $0.001$, the smallest attainable being $0.0002$ and $0.0005$).}
\label{tab:dependence}
\centering\footnotesize\setlength{\tabcolsep}{2.6pt}
\begin{tabular}{@{}lccccc@{\hskip 8pt}ccc@{\hskip 8pt}ccc@{\hskip 8pt}ccc@{}}
\toprule
 & \multicolumn{5}{c}{all three datasets (12 test sets)} & \multicolumn{3}{c}{MSR-Action3D} & \multicolumn{3}{c}{DailyActivity3D} & \multicolumn{3}{c}{UTKinect}\\
\cmidrule(r){2-6}\cmidrule(r){7-9}\cmidrule(r){10-12}\cmidrule{13-15}
Null model & excess & s.d. & var. & $p$ & $k$ & excess & $p$ & $k$ & excess & $p$ & $k$ & excess & $p$ & $k$\\
\midrule
""" + body + r"""\bottomrule
\end{tabular}
\end{table*}
""")
for tag, r in (("Est", est_row), ("Up", up_row)):
    mac(f"cop{tag}Excess", f"{float(r['mean_excess']):.4f}")
    mac(f"cop{tag}ExcessR", f"{float(r['mean_excess']):.3f}")
    mac(f"cop{tag}P", pv(r["p"]).replace("$<$", "<"))
    mac(f"cop{tag}PRel", ("$<$0.001" if float(r["p"]) < 0.001 else f"$={float(r['p']):.3f}$"))
    mac(f"cop{tag}SD", f"{float(r['null_sd']):.4f}")
    mac(f"cop{tag}Var", f"{(float(r['null_sd']) / sd_ind) ** 2:.1f}")
    mac(f"cop{tag}K", r["test_sets_positive"])
    for ds in SMALL:
        mac(f"cop{tag}P{DSM[ds]}", f"{float(r[ds + '_p']):.3f}")
        mac(f"cop{tag}Exc{DSM[ds]}", f"{float(r[ds + '_mean_excess']):.3f}")
# largest fixed rho at which the pooled p stays below 0.05, and the first at which it does not
ok = [float(r["rho"]) for r in grid if float(r["p"]) < 0.05]
bad = [float(r["rho"]) for r in grid if float(r["p"]) >= 0.05]
mac("rhoLastSig", f"{max(ok):g}" if ok else "none")
mac("rhoFirstNS", f"{min(bad):g}" if bad else "none")
for i, r in enumerate(grid):          # copGridP<letter>: letter = position on the rho grid (A = 0)
    mac(f"copGridRho{ALPH[i]}", f"{float(r['rho']):g}")
    mac(f"copGridP{ALPH[i]}", f"{float(r['p']):.3f}")
    mac(f"copGridExc{ALPH[i]}", f"{float(r['mean_excess']):.4f}")

# ------------------------------------------------------------ separability
sep = rd("copula_separability.csv")
mac("sepCopHolm", sum(float(r["p_holm_copula"]) < 0.05 for r in sep))
mac("sepCopRaw", sum(float(r["p_copula"]) < 0.05 for r in sep))
for ds in SMALL:
    mac(f"sepCopHolm{DSM[ds]}", sum(float(r["p_holm_copula"]) < 0.05 for r in sep if r["dataset"] == ds))

# ------------------------------------------------------------ Table 5
est = rd("estimator_sensitivity.csv")
cop = {r["estimator"]: r for r in rd("copula_estimators.csv")}
ELAB = {"aece5": r"adaptive ECE, $M{=}5$", "aece10": r"adaptive ECE, $M{=}10$",
        "aece15": r"adaptive ECE, $M{=}15$ (main)", "aece20": r"adaptive ECE, $M{=}20$",
        "aece30": r"adaptive ECE, $M{=}30$", "ece15": r"equal-width ECE, $M{=}15$",
        "ce2db15": r"debiased squared CE, $M{=}15$", "ks": "KS calibration error"}
body = ""
pc = []
for r in est:
    c = cop[r["estimator"]]
    pc.append(float(c["p"]))
    body += (f"{ELAB[r['estimator']]} & {float(r['mean_observed']):.3f} & {(0.0 if round(float(r['mean_floor']), 3) == 0 else float(r['mean_floor'])):.3f} & "
             f"{r['cells_p_lt_0.05']} & {r['cells_separable_holm']} & {num(r['pooled_excess'])} & "
             f"{r['test_sets_positive']} & {pv(r['p_coupled'])} & {num(c['pooled_excess'])} & {pv(c['p'])} & "
             f"{pv(r['p_coupled_action3d'])} & {pv(r['p_coupled_daily'])} & {pv(r['p_coupled_utkinect'])}\\\\\n")
mac("estCopPmax", f"{max(pc):.3f}")
mac("estCopPmin", pv(min(pc)).replace("$<$", "<"))
mac("estCopNsig", sum(p < 0.05 for p in pc))
write("tab_estimators.tex", r"""\begin{table*}[t]
\caption{Sensitivity of RQ1 to the calibration estimator and the number of
bins. Every estimator is tested against its own matched null on the same 240
ST-GCN cells. Observed and floor: means over cells. Separable: cells with
$p<0.05$ before and after Holm correction over the 240 cells. Pooled excess:
mean over the 12 test sets of the within-test-set mean excess over the
clip-coupled floor; $k$: test sets in which it is positive. $p$-values of the
pooled excess are Monte-Carlo values under the clip-coupled null, all datasets
and per dataset; copula: excess and $p$ under the copula null at the estimated
$\rho$ (Sec.~\ref{sec:dependence}). $5{,}000$ draws; $<$0.001 marks values
below $0.001$ (display convention), the smallest attainable value being
$1/5{,}001\approx0.0002$.}
\label{tab:estimators}
\centering\footnotesize\setlength{\tabcolsep}{2.8pt}
\begin{tabular}{@{}lcccccccccccc@{}}
\toprule
 & \multicolumn{2}{c}{mean over cells} & \multicolumn{2}{c}{cells separable (of 240)} & \multicolumn{5}{c}{pooled over test sets} & \multicolumn{3}{c}{$p$ coupled, per dataset}\\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-10}\cmidrule(lr){11-13}
Estimator & observed & floor & $p<0.05$ & Holm & excess & $k$ & $p$ coupled & excess copula & $p$ copula & Action3D & Daily & UTKinect\\
\midrule
""" + body + r"""\bottomrule
\end{tabular}
\end{table*}
""")

# ------------------------------------------------------------ size and power (Table: copula)
size = rd("copula_size.csv")
MECH = {"none": "none", "homogeneous": r"exchangeable \eqref{eq:copula}",
        "heterogeneous subjects": "subject-specific", "class-dependent": "half of classes",
        "confidence-dependent": "conf.-dependent"}
srows = ""
for r in size:
    srows += (f"{MECH[r['true_dependence']]} & {float(r['size_all']):.3f} & "
              + " & ".join(f"{float(r['size_' + ds]):.3f}" for ds in SMALL) + "\\\\\n")
    mac("size" + "".join(w.capitalize() for w in r["true_dependence"].replace("-", " ").split()), f"{float(r['size_all']):.3f}")
allsz = [float(r[f"size_{x}"]) for r in size for x in ["all"] + SMALL]
mac("sizeMin", f"{min(allsz):.3f}"); mac("sizeMax", f"{max(allsz):.3f}")
mac("sizeAllMin", f"{min(float(r['size_all']) for r in size):.3f}")
mac("sizeAllMax", f"{max(float(r['size_all']) for r in size):.3f}")
mac("sizeR", size[0]["replicates"]); mac("sizeSE", f"{float(size[0]['mc_se_at_0.05']):.3f}")
powr = rd("copula_power.csv")
pmd = {}
for r in powr:
    pmd[r["scenario"]] = (r["mde_over"], r["mde_under"])
ppo = [r for r in rd("power_pooled.csv") if r["scope"] in ("all", "all three")]
cc = (ppo[0]["mde_over"], ppo[0]["mde_under"]) if ppo else ("", "")


def md(x):
    return r"$>$0.10" if x in ("inf", "") or float(x) == float("inf") else f"{float(x):.3f}"


for key, tag in (("estimated rho", "Est"), ("upper 95% bound of rho", "Up")):
    mac(f"mdeCop{tag}Over", md(pmd[key][0])); mac(f"mdeCop{tag}Under", md(pmd[key][1]))
deprows = ""
for ds in SMALL:
    d = dep[ds]
    deprows += (f"{LABEL[ds]} & {float(d['dispersion_ratio']):.2f} & {float(d['rho']):.3f} "
                f"[{float(d['rho_lo95']):.2f}, {float(d['rho_hi95']):.2f}] & {float(d['tau']):.3f} "
                f"[{float(d['tau_lo95']):.2f}, {float(d['tau_hi95']):.2f}] & "
                f"{MAC['biasAbs' + DSM[ds]]} / {MAC['biasMax' + DSM[ds]]}\\\\\n")
write("tab_copula.tex", r"""\begin{table}[t]
\caption{Subject dependence on the small datasets. Top: dispersion ratio of
the between-subject mean square of the residuals to its expectation under
independence (Sec.~\ref{sec:dependence}); latent correlation $\hat\rho$ of
the copula null and the equivalent additive effect $\hat\tau$, with $95\%$
subject-bootstrap intervals; mean and largest $|\E[\mathrm{clip}(c+\delta)]-c|$
of the additive null at its $\hat\tau$ over all predictions. Middle:
rejection rate at $\alpha{=}0.05$ of the complete pooled procedure ($\rho$
re-estimated in every simulated data set) when the true dependence has the
structure shown and calibrated marginals; """ + size[0]["replicates"] + r""" replicates
(Monte-Carlo s.e.\ """ + f"{float(size[0]['mc_se_at_0.05']):.3f}" + r"""). Bottom: minimum detectable
error of the pooled test (80\% power, common logit shift).}
\label{tab:copula}
\centering\scriptsize\setlength{\tabcolsep}{2pt}
\begin{tabular}{@{}lcccc@{}}
\toprule
 & disp. & $\hat\rho$ [95\% CI] & $\hat\tau$ [95\% CI] & clip bias\\
 & ratio & & & mean / max\\
\midrule
""" + deprows + r"""\midrule
Size, dependence & all & Action3D & Daily & UTKinect\\
\midrule
""" + srows + r"""\midrule
Pooled MDE & \multicolumn{2}{c}{over-confident} & \multicolumn{2}{c}{under-confident}\\
\midrule
clip-coupled & \multicolumn{2}{c}{""" + md(cc[0]) + r"""} & \multicolumn{2}{c}{""" + md(cc[1]) + r"""}\\
copula, $\hat\rho$ & \multicolumn{2}{c}{""" + md(pmd['estimated rho'][0]) + r"""} & \multicolumn{2}{c}{""" + md(pmd['estimated rho'][1]) + r"""}\\
copula, $\rho$ upper & \multicolumn{2}{c}{""" + md(pmd['upper 95% bound of rho'][0]) + r"""} & \multicolumn{2}{c}{""" + md(pmd['upper 95% bound of rho'][1]) + r"""}\\
\bottomrule
\end{tabular}
\end{table}
""")

# ------------------------------------------------------------ calibration-set size
cs = rd("calibration_size.csv")
DES = {"validation subjects": "validation (1--2 subj.)", "1 other test subject": "1 test subject",
       "2 other test subjects": "2 test subjects", "3 other test subjects": "3 test subjects",
       "validation + all other test subjects": "val.\\ + 3 test subj."}
body = ""
for meth, lab in (("temperature", "Temperature"), ("vector", "Vector")):
    body += f"\\multicolumn{{6}}{{@{{}}l}}{{\\emph{{{lab} scaling}}}}\\\\\n"
    for r in [x for x in cs if x["method"] == meth]:
        body += (f"\\quad {DES[r['calibration_set']]} & {float(r['mean_calibration_clips']):.0f} & "
                 f"{num(r['brier_reduction'], 4)} & {r['subjects_brier_improved']}/{r['n_subjects']} & "
                 f"{num(r['nll_reduction'], 3)} & {r['subjects_nll_improved']}/{r['n_subjects']}"
                 + (f" & {num(r['top1_change'], 3)}" if meth == "vector" else " & --") + "\\\\\n")
        key = {"validation subjects": "Val", "1 other test subject": "One", "2 other test subjects": "Two",
               "3 other test subjects": "Three", "validation + all other test subjects": "Xfit"}[r["calibration_set"]]
        k = ("TS" if meth == "temperature" else "VS") + key
        mac(f"cs{k}Clips", f"{float(r['mean_calibration_clips']):.0f}")
        mac(f"cs{k}Brier", num(r["brier_reduction"], 4))
        mac(f"cs{k}BrierK", r["subjects_brier_improved"])
        mac(f"cs{k}NLL", num(r["nll_reduction"], 3))
        mac(f"cs{k}NLLK", r["subjects_nll_improved"])
        mac(f"cs{k}Top", num(r["top1_change"], 3))
body = body.replace("& --\\\\", "& 0\\\\")
write("tab_calsize.tex", r"""\begin{table}[t]
\caption{Post-hoc scaling with calibration sets of different size and
composition (Stage 9k). For each test subject the method is fitted on the
validation subjects of the split, on $1$, $2$ or $3$ \emph{other} test
subjects of the same split (every subset of that size, results averaged), or
on both (cross-fitting), and applied to the held-out subject. Clips: mean
size of the calibration set. Reduction in Brier score and NLL relative to the
uncalibrated model (positive is better), mean over the $27$ test subjects,
and the number of subjects improved; $\Delta$top-1: change in accuracy, which
temperature scaling cannot change. Descriptive: calibration sets of different
subjects overlap.}
\label{tab:calsize}
\centering\footnotesize\setlength{\tabcolsep}{1.6pt}
\begin{tabular}{@{}lccccccc@{}}
\toprule
Calibration set & clips & $\Delta$Brier & subj. & $\Delta$NLL & subj. & $\Delta$top-1\\
\midrule
""" + body + r"""\bottomrule
\end{tabular}
\end{table}
""".replace("lccccccc", "lcccccc"))

# ------------------------------------------------------------ per class and shapes
pcc = rd("per_class_copula.csv")
for ds in SMALL:
    for r in [x for x in pcc if x["dataset"] == ds]:
        tag = {"independent subjects (clip-coupled)": "CC", "estimated rho": "Est", "upper 95% bound of rho": "Up"}[r["null"]]
        mac(f"pc{tag}{DSM[ds]}", r["classes_holm_below_0.05"])
        mac(f"pc{tag}Raw{DSM[ds]}", r["classes_p_below_0.05"])
        mac(f"pcN{DSM[ds]}", r["n_classes"])
shp = rd("power_shapes.csv")
FAM = {"logit shift (paper)": "Shift", "temperature-like": "Temp", "shift above confidence 0.8": "High"}
for r in shp:
    mac(f"shape{FAM[r['family']]}{DSM[r['dataset']]}", f"{float(r['median_mde']):.3f}")
    mac(f"shapeNever{FAM[r['family']]}{DSM[r['dataset']]}", r["cells_never_80"])

out = "\n".join(rf"\newcommand{{\{k}}}{{{v}}}" for k, v in sorted(MAC.items())) + "\n"
write("numbers_v9.tex", out)
print(len(MAC), "macros")
