"""Member 2: train binomial logistic GLMs on Spark sufficient statistics.
Grouped successes/failures preserve the individual Bernoulli coefficient MLE
and likelihood-ratio differences for identical covariate patterns.
"""
from dataclasses import dataclass
import warnings
import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm
from scipy.stats import chi2, norm
from statsmodels.stats.multitest import multipletests
from sklearn.metrics import (roc_auc_score, average_precision_score, roc_curve,
                             precision_recall_curve, confusion_matrix,
                             accuracy_score, precision_score, recall_score,
                             f1_score, brier_score_loss, log_loss)
import matplotlib.pyplot as plt
from pyspark.sql import functions as F
from .config import SEED, AGE_LEVELS, TIME_LEVELS, WEATHER_LEVELS

T = "C(time_group, Treatment(reference='Morning'))"
W = "C(weather, Treatment(reference='Clear'))"
A = "C(age_group, Treatment(reference='25-44'))"
Y = "year_centered"
FULL = f"1 + {T} * {A} + {W} + {Y}"
REDUCED = {
    "RQ1 Time of day (incl. interaction)": f"1 + {A} + {W} + {Y}",
    "RQ2 Weather": f"1 + {T} * {A} + {Y}",
    "RQ3 Driver age (incl. interaction)": f"1 + {T} + {W} + {Y}",
    "RQ4 Time × age interaction": f"1 + {T} + {A} + {W} + {Y}",
}
FEATURES = ["year", "time_group", "weather", "age_group"]

def grouped_split(cases, use_oldest=False):
    """Stable collision-level 80/20 split BEFORE collecting aggregated cells."""
    if use_oldest:
        cases = cases.withColumn("age_group",
            F.when(F.col("oldest_driver_age") < 25, "0-24")
            .when(F.col("oldest_driver_age") < 45, "25-44")
            .when(F.col("oldest_driver_age") < 65, "45-64").otherwise("65+"))
    return (cases.withColumn("split", F.when(
                 F.pmod(F.xxhash64("year", "case_id", F.lit(SEED)), F.lit(100)) < 80,
                 "train").otherwise("test"))
            .groupBy("split", *FEATURES)
            .agg(F.count("*").alias("n"), F.sum("fatal").alias("fatal_n"))
            .orderBy("split", *FEATURES).toPandas())

def prepare(grouped):
    data = grouped.copy()
    data["year_centered"] = data["year"].astype(int) - 2009
    if data.empty or (data.n <= 0).any() or (data.fatal_n < 0).any() or (data.fatal_n > data.n).any():
        raise ValueError("Invalid grouped counts")
    if data.fatal_n.sum() == 0 or data.fatal_n.sum() == data.n.sum():
        raise ValueError("Both outcomes are needed")
    return data

@dataclass
class Fitted:
    result: object
    design_info: object
    formula: str

    def design(self, data):
        return patsy.build_design_matrices([self.design_info], data, return_type="dataframe")[0]

    def predict(self, data):
        return np.asarray(self.result.predict(self.design(data)))

def fit(grouped, formula=FULL):
    data = prepare(grouped)
    X = patsy.dmatrix(formula, data, return_type="dataframe")
    if np.linalg.matrix_rank(X.to_numpy()) != X.shape[1]:
        raise ValueError("Design matrix is rank deficient; inspect sparse/missing groups or invariant year.")
    endog = np.column_stack([data.fatal_n, data.n - data.fatal_n])
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        result = sm.GLM(endog, X, family=sm.families.Binomial()).fit(maxiter=150)
    bad = [str(w.message) for w in captured if "separation" in str(w.message).lower()
           or "overflow" in str(w.message).lower()]
    if bad or not result.converged or not np.isfinite(result.bse).all():
        raise RuntimeError(f"Unstable GLM; inspect sparse cells. {bad}")
    if (result.bse > 10).any():
        warnings.warn("Very large standard errors: rare/sparse categories may make ORs unreliable.")
    return Fitted(result, X.design_info, formula)

def odds_ratios(model):
    res = model.result
    ci = res.conf_int()
    return pd.DataFrame({"term": res.params.index, "coefficient": res.params.values,
                         "odds_ratio": np.exp(res.params.values), "ci_low": np.exp(ci.iloc[:,0].values),
                         "ci_high": np.exp(ci.iloc[:,1].values), "p_value": res.pvalues.values})

def omnibus_tests(train, full):
    rows = []
    for question, formula in REDUCED.items():
        reduced = fit(train, formula)
        lr = max(0.0, 2 * (full.result.llf - reduced.result.llf))
        df = int(full.result.df_model - reduced.result.df_model)
        if df <= 0:
            raise ValueError("Nested models must have different degrees of freedom.")
        rows.append({"question": question, "LR_chi2": lr, "df": df,
                     "p_value": chi2.sf(lr, df)})
    result = pd.DataFrame(rows)
    reject, adjusted, _, _ = multipletests(result.p_value, alpha=.05, method="holm")
    result["holm_p"] = adjusted
    result["reject_at_0.05"] = reject
    return result

def time_contrasts(model):
    """Adjusted within-age time vs Morning ORs, with delta-method Wald intervals."""
    rows = []
    for age in AGE_LEVELS:
        for time in TIME_LEVELS[1:]:
            design = pd.DataFrame({"time_group": [time, "Morning"], "age_group": [age, age],
                                   "weather": ["Clear", "Clear"], "year_centered": [0, 0]})
            try:
                x = model.design(design).to_numpy()
            except patsy.PatsyError:
                continue  # absent category in a sensitivity-period fit
            delta = x[0] - x[1]
            beta = float(delta @ model.result.params.to_numpy())
            se = float(np.sqrt(max(0, delta @ model.result.cov_params().to_numpy() @ delta)))
            rows.append({"age_group": age, "time_group": time, "reference": "Morning",
                         "odds_ratio": np.exp(beta), "ci_low": np.exp(beta - 1.96*se),
                         "ci_high": np.exp(beta + 1.96*se),
                         "p_value": 2*norm.sf(abs(beta/se)) if se else np.nan})
    return pd.DataFrame(rows)

def evaluate(model, train, test, out):
    """Two weighted rows per covariate pattern reproduce case-level metrics."""
    out.mkdir(parents=True, exist_ok=True)
    d = prepare(test)
    p = model.predict(d)
    y = np.r_[np.ones(len(d)), np.zeros(len(d))]
    prob = np.r_[p, p]
    weights = np.r_[d.fatal_n.to_numpy(), (d.n-d.fatal_n).to_numpy()]
    keep = weights > 0
    y, prob, weights = y[keep], prob[keep], weights[keep]
    pred = (prob >= .5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0,1], sample_weight=weights).ravel()
    baseline = train.fatal_n.sum() / train.n.sum()
    metrics = {"train_collisions": int(train.n.sum()), "test_collisions": int(d.n.sum()),
               "test_fatal": int(d.fatal_n.sum()), "test_prevalence": float(np.average(y, weights=weights)),
               "train_prevalence": float(baseline), "roc_auc": roc_auc_score(y, prob, sample_weight=weights),
               "average_precision": average_precision_score(y, prob, sample_weight=weights),
               "brier": brier_score_loss(y, prob, sample_weight=weights),
               "baseline_brier": brier_score_loss(y, np.full(len(y), baseline), sample_weight=weights),
               "log_loss": log_loss(y, prob, sample_weight=weights, labels=[0,1]),
               "accuracy_at_0.5": accuracy_score(y, pred, sample_weight=weights),
               "all_nonfatal_accuracy": 1-float(np.average(y, weights=weights)),
               "precision_at_0.5": precision_score(y, pred, sample_weight=weights, zero_division=0),
               "recall_at_0.5": recall_score(y, pred, sample_weight=weights, zero_division=0),
               "f1_at_0.5": f1_score(y, pred, sample_weight=weights, zero_division=0),
               "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}
    fpr, tpr, _ = roc_curve(y, prob, sample_weight=weights)
    precision, recall, _ = precision_recall_curve(y, prob, sample_weight=weights)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    ax[0].plot(fpr, tpr, label=f"AUC={metrics['roc_auc']:.3f}")
    ax[0].plot([0,1],[0,1],"--",color="gray")
    ax[0].set(xlabel="False positive rate", ylabel="True positive rate", title="Test ROC curve")
    ax[0].legend()
    ax[1].plot(recall, precision, label=f"AP={metrics['average_precision']:.3f}")
    ax[1].axhline(metrics["test_prevalence"], ls="--", color="gray", label="Random baseline")
    ax[1].set(xlabel="Recall", ylabel="Precision", title="Test precision–recall curve")
    ax[1].legend()
    fig.savefig(out / "model_roc_pr.png", dpi=180)
    plt.close(fig)
    pd.DataFrame([metrics]).to_csv(out / "evaluation.csv", index=False)
    return metrics

def plot_contrasts(contrasts, path):
    data = contrasts.copy()
    data["label"] = data.age_group + " | " + data.time_group
    good = data[np.isfinite(data[["odds_ratio", "ci_low", "ci_high"]]).all(axis=1) & (data.ci_low > 0)]
    if good.empty:
        raise ValueError("No finite contrasts to graph")
    fig, ax = plt.subplots(figsize=(8, 7), layout="constrained")
    pos = np.arange(len(good))
    ax.errorbar(good.odds_ratio, pos, xerr=[good.odds_ratio-good.ci_low,
                 good.ci_high-good.odds_ratio], fmt="o", color="#276B86", capsize=3)
    ax.axvline(1, color="gray", ls="--")
    ax.set(yticks=pos, yticklabels=good.label, xscale="log",
           xlabel="Adjusted odds ratio (95% CI) vs Morning", title="Within-age time-of-day contrasts")
    ax.invert_yaxis()
    fig.savefig(path, dpi=180)
    plt.close(fig)
