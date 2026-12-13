import argparse
import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
import numpy as np
import pandas as pd
from scipy import stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from model import Config, simulate

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
REGIMES = [
    ("off", "No options", "#556879"),
    ("all", "Universal access", "#087F8C"),
    ("rich", "Rich-only access", "#DC8449"),
]
BUDGETS = [
    (0.01, "beta_0.01"),
    (0.025, "beta_0.025"),
    (0.05, "all"),
    (0.075, "beta_0.075"),
    (0.10, "beta_0.1"),
]


def holm(p):
    p = np.array(p)
    order = np.argsort(p)
    adjusted = np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p))))
    result = np.empty(len(p))
    result[order] = np.minimum(adjusted, 1)
    return result


def boot(x, y, kind="mean", seed=878):
    rng = np.random.default_rng(seed)
    a = x[rng.integers(len(x), size=(10000, len(x)))]
    b = y[rng.integers(len(y), size=(10000, len(y)))]
    if kind == "mean":
        effects = a.mean(1) - b.mean(1)
    else:
        wins = a[:, :, None] > b[:, None, :]
        ties = a[:, :, None] == b[:, None, :]
        effects = (wins + 0.5 * ties).mean((1, 2))
    return np.quantile(effects, [0.025, 0.975]).tolist()


def welch(x, y):
    x, y = np.array(x), np.array(y)
    test = stats.ttest_ind(x, y, equal_var=False, alternative="greater")
    vx = x.var(ddof=1) / len(x)
    vy = y.var(ddof=1) / len(y)
    se = np.sqrt(vx + vy)
    df = (vx + vy)**2 / (vx**2 / (len(x) - 1) + vy**2 / (len(y) - 1))
    effect = x.mean() - y.mean()
    interval = effect + np.array([-1, 1]) * stats.t.ppf(0.975, df) * se
    return dict(
        test="Welch", stat=float(test.statistic), p=float(test.pvalue),
        df=float(df), effect=float(effect), ci=interval.tolist(),
        bootstrap_ci=boot(x, y), mean_a=float(x.mean()), mean_b=float(y.mean()),
        n_a=len(x), n_b=len(y),
    )


def mann_whitney(x, y):
    test = stats.mannwhitneyu(x, y, alternative="greater", method="asymptotic")
    n_a, n_b = len(x), len(y)
    return dict(
        test="Mann-Whitney U", stat=float(test.statistic), p=float(test.pvalue),
        effect=float(test.statistic / (n_a * n_b)), ci=boot(x, y, "superiority"),
        mean_a=float(x.mean()), mean_b=float(y.mean()),
        mean_difference=float(x.mean() - y.mean()), n_a=n_a, n_b=n_b,
    )


def example_path(results_dir, regime, base, first_run):
    log_path = results_dir / "logs" / f"{regime}_00.npz"
    if log_path.exists():
        return log_path

    # A Git checkout may have the summary CSV but omit the large step logs.
    log_path.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=log_path.parent) as temp_dir:
        pending = Path(temp_dir) / log_path.name
        config = replace(base, access=regime)
        summary = simulate(config, int(first_run["seed"]), pending)
        keys = ["gini_start", "gini_end", "dg", "dealer_change"]
        if not np.allclose([summary[key] for key in keys], first_run[keys].astype(float),
                           rtol=1e-8, atol=1e-12):
            raise ValueError(f"{regime}: recreated example disagrees with the saved run")
        pending.replace(log_path)
    return log_path


def save_figures(results_dir, runs, sensitivity, base):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11,
        "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 160,
    })
    figures = results_dir / "figures"
    figures.mkdir(exist_ok=True)

    fig, ax = plt.subplots(figsize=(7.3, 4.4))
    ax.boxplot([runs[name]["dg"] for name, _, _ in REGIMES],
               tick_labels=[label for _, label, _ in REGIMES], showfliers=False)
    rng = np.random.default_rng(99)
    for position, (name, _, colour) in enumerate(REGIMES, start=1):
        values = runs[name]["dg"]
        ax.scatter(rng.normal(position, 0.045, len(values)), values,
                   s=12, alpha=0.65, color=colour)
    ax.set(ylabel=f"Gini change over steps {base.burn}–{base.steps}",
           title="One marker = one independent run")
    ax.axhline(0, color="#aaa", lw=0.8)
    fig.tight_layout()
    fig.savefig(figures / "gini.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.3, 4.4))
    budgets = [entry["beta"] * 100 for entry in sensitivity]
    effects = np.array([entry["effect"] for entry in sensitivity])
    lower, upper = np.array([entry["ci"] for entry in sensitivity]).T
    ax.errorbar(budgets, effects, yerr=[effects - lower, upper - effects],
                fmt="o-", color="#087F8C", capsize=5)
    ax.axhline(0, color="#999", lw=0.8)
    ax.set(xlabel="Premium budget, % of wealth",
           ylabel="Difference in ΔG relative to no options",
           title="Mean effect and pointwise 95% CI")
    fig.tight_layout()
    fig.savefig(figures / "sensitivity.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    for name, label, colour in REGIMES:
        first_run = runs[name].iloc[0]
        path = example_path(results_dir, name, base, first_run)
        with np.load(path) as log:
            final_wealth = np.sort(log["wealth"][-1])
            lorenz = np.r_[0, np.cumsum(final_wealth) / final_wealth.sum()]
            column = log["metric_names"].tolist().index("gini")
            gini = np.r_[first_run["gini_start"], log["step_metrics"][base.burn:, column]]
        axes[0].plot(np.linspace(0, 1, len(lorenz)), lorenz, label=label, color=colour)
        axes[1].plot(np.arange(base.burn, base.steps + 1), gini, color=colour, label=label, lw=1)
    axes[0].plot([0, 1], [0, 1], color="#aaa", ls="--")
    axes[0].set(xlabel="Cumulative share of agents", ylabel="Cumulative wealth share")
    axes[0].legend(fontsize=8)
    axes[1].set(xlabel="Step", ylabel="Gini")
    fig.suptitle("Illustration: prespecified first seed of each regime")
    fig.tight_layout()
    fig.savefig(figures / "paths.png")
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(8, 6))
    endpoints = [("off", "dg"), ("all", "dg"), ("off", "dealer_change"), ("all", "dealer_change")]
    for ax, (name, metric) in zip(axes.flat, endpoints):
        stats.probplot(runs[name][metric], plot=ax)
        ax.set(title=f"{name}: {metric}", xlabel="Normal quantiles", ylabel="Run quantiles")
    fig.tight_layout()
    fig.savefig(figures / "qq.png")
    plt.close(fig)


def main(results_dir=RESULTS_DIR):
    names = [name for name, _, _ in REGIMES] + [
        name for _, name in BUDGETS if name != "all"
    ]
    runs = {name: pd.read_csv(results_dir / f"{name}.csv") for name in names}
    off, all_access, rich = (runs[name] for name, _, _ in REGIMES)
    tests = [
        welch(all_access["dg"], off["dg"]),
        mann_whitney(rich["dg"].to_numpy(), all_access["dg"].to_numpy()),
        welch(all_access["dealer_change"], off["dealer_change"]),
    ]
    for index, (test, adjusted_p) in enumerate(zip(tests, holm([t["p"] for t in tests])), start=1):
        test.update(hypothesis=f"H{index}", p_holm=float(adjusted_p), reject=bool(adjusted_p < 0.05))

    sensitivity = [
        dict(welch(runs[name]["dg"], off["dg"]), beta=beta)
        for beta, name in BUDGETS
    ]
    for test, adjusted_p in zip(sensitivity, holm([t["p"] for t in sensitivity])):
        test["p_holm"] = float(adjusted_p)

    diagnostics = []
    for name, frame in runs.items():
        for metric in ["dg", "dealer_change"]:
            values = frame[metric]
            diagnostics.append(dict(
                config=name, metric=metric, shapiro_p=float(stats.shapiro(values).pvalue),
                skew=float(stats.skew(values)), min=float(values.min()), max=float(values.max()),
            ))
    columns = [
        "gini_start", "gini_end", "dg", "dealer_change", "top_change", "vol",
        "excess_kurtosis", "acf1", "abs_acf5", "leverage", "capped_fraction",
    ]
    summary = {name: {column: float(frame[column].mean()) for column in columns}
               for name, frame in runs.items()}
    output = dict(
        tests=tests, sensitivity=sensitivity, diagnostics=diagnostics, summary=summary,
        max_conservation_error=max(frame["conservation_error"].max() for frame in runs.values()),
        production_runs=sum(len(frame) for frame in runs.values()),
    )

    base = Config(**json.loads((results_dir / "config.json").read_text(encoding="utf-8")))
    save_figures(results_dir, runs, sensitivity, base)
    (results_dir / "analysis.json").write_text(json.dumps(output, indent=2), encoding="utf-8")
    pd.DataFrame(tests).to_csv(results_dir / "tests.csv", index=False)
    pd.DataFrame(diagnostics).to_csv(results_dir / "diagnostics.csv", index=False)
    print(f"Statistical tests and figures: {results_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the statistical tests and make figures.")
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    main(parser.parse_args().results_dir)
