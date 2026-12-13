"""Run simulations, statistical tests, sensitivity analysis and figures."""
from __future__ import annotations

from pathlib import Path
import json
import math
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from simulation import MarketConfig, calibrate_from_course_data, simulate_market

RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
RESULTS.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)

INK = "#25324A"
VERMILION = "#0F2D69"
GREEN = "#4F6FAE"
OCHRE = "#7D96C8"
GREY = "#8E99AB"
PAPER = "#F1F5FB"
COLORS = {"none": GREY, "delta": VERMILION, "leland": GREEN}
LABELS = {"none": "MM, no stock hedge", "delta": "MM, BS Delta", "leland": "MM, Leland Delta"}

plt.rcParams.update({
    "figure.dpi": 140,
    "savefig.dpi": 180,
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.18,
    "legend.frameon": False,
    "text.color": INK,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
})


def paired_mean_ci(values, confidence=0.95):
    values = np.asarray(values, dtype=float)
    n = len(values)
    mean = float(np.mean(values))
    se = float(stats.sem(values))
    half = float(stats.t.ppf(0.5 + confidence / 2, n - 1) * se)
    return {"mean": mean, "ci_low": mean - half, "ci_high": mean + half, "se": se, "n": n}


def bootstrap_ci(values, statistic=np.median, n_boot=10000, seed=9917, confidence=0.95):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    samples = rng.choice(values, size=(n_boot, len(values)), replace=True)
    estimates = statistic(samples, axis=1)
    alpha = 1.0 - confidence
    return float(np.quantile(estimates, alpha / 2)), float(np.quantile(estimates, 1 - alpha / 2))


def stratified_spearman_ci(frame, n_boot=10000, seed=7729, confidence=0.95):
    """Percentile CI that resamples independent pairs within each design group."""
    rng = np.random.default_rng(seed)
    groups = [g.reset_index(drop=True) for _, g in frame.groupby("sensitivity_group", sort=True)]
    estimates = np.empty(n_boot)
    for b in range(n_boot):
        pieces = []
        for group in groups:
            indices = rng.integers(0, len(group), len(group))
            pieces.append(group.iloc[indices])
        sample = pd.concat(pieces, ignore_index=True)
        estimates[b] = stats.spearmanr(sample["dealer_share"], sample["vol_difference"]).statistic
    alpha = 1.0 - confidence
    return float(np.quantile(estimates, alpha / 2)), float(np.quantile(estimates, 1 - alpha / 2))


def rank_biserial_paired(differences):
    d = np.asarray(differences, dtype=float)
    d = d[d != 0]
    ranks = stats.rankdata(np.abs(d))
    w_plus = float(ranks[d > 0].sum())
    w_minus = float(ranks[d < 0].sum())
    return (w_plus - w_minus) / (w_plus + w_minus)


def holm_adjust(p_values):
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adjusted_sorted = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        candidate = (m - rank) * p[idx]
        running = max(running, candidate)
        adjusted_sorted[rank] = min(1.0, running)
    adjusted = np.empty(m)
    adjusted[order] = adjusted_sorted
    return adjusted


def save_figure(fig, name):
    fig.savefig(FIGURES / f"{name}.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    calibration = calibrate_from_course_data()
    (RESULTS / "calibration.json").write_text(json.dumps(calibration, indent=2), encoding="utf-8")
    common = dict(mu=calibration["mu_arithmetic"], v0=calibration["v0"], theta=calibration["theta"])

    baseline_rows = []
    representative_paths = []
    strategies = ["none", "delta", "leland"]
    for rep in range(30):
        seed = 20260000 + rep
        for strategy in strategies:
            keep = rep == 0
            cfg = MarketConfig(strategy=strategy, seed=seed, **common)
            result = simulate_market(cfg, keep_path=keep)
            if keep:
                metrics, path = result
                path["strategy"] = strategy
                representative_paths.append(path)
            else:
                metrics = result
            metrics["replication"] = rep + 1
            baseline_rows.append(metrics)
        print(f"baseline replication {rep + 1}/30", flush=True)
    baseline = pd.DataFrame(baseline_rows)
    baseline.to_csv(RESULTS / "baseline_replications.csv", index=False)
    paths = pd.concat(representative_paths, ignore_index=True)
    paths.to_csv(RESULTS / "representative_paths.csv", index=False)

    sensitivity_rows = []
    shares = [0.10, 0.20, 1.0 / 3.0, 0.40, 0.50]
    for group, share in enumerate(shares):
        for rep in range(30):
            seed = 20300000 + group * 1000 + rep
            for strategy in ["none", "delta"]:
                cfg = MarketConfig(strategy=strategy, seed=seed, dealer_share=share, **common)
                metrics = simulate_market(cfg)
                metrics["replication"] = rep + 1
                metrics["sensitivity_group"] = group + 1
                sensitivity_rows.append(metrics)
        print(f"sensitivity market-maker share {share:.3f}", flush=True)
    sensitivity = pd.DataFrame(sensitivity_rows)
    sensitivity.to_csv(RESULTS / "sensitivity_replications.csv", index=False)

    # Run spread-coefficient sensitivity configurations.
    spread_coefficients = [0.0, 0.0006, 0.0012, 0.0018, 0.0024]
    spread_robustness_rows = []
    for group, coefficient in enumerate(spread_coefficients):
        for rep in range(30):
            seed = 20260000 + rep
            for strategy in ["none", "delta"]:
                cfg = MarketConfig(strategy=strategy, seed=seed,
                                   inventory_half_spread=coefficient, **common)
                metrics = simulate_market(cfg)
                metrics["replication"] = rep + 1
                metrics["spread_robustness_group"] = group + 1
                metrics["inventory_half_spread"] = coefficient
                spread_robustness_rows.append(metrics)
        print(f"spread robustness inventory coefficient {coefficient:.4f}", flush=True)
    spread_robustness = pd.DataFrame(spread_robustness_rows)
    spread_robustness.to_csv(RESULTS / "spread_robustness_replications.csv", index=False)

    # One observation per independent replication, with common shocks inside each pair.
    wide = baseline.pivot(index="seed", columns="strategy",
                          values=["realised_volatility", "mean_quoted_spread_bps"])
    d_vol = (wide[("realised_volatility", "delta")] - wide[("realised_volatility", "none")]).to_numpy()
    d_spread = (wide[("mean_quoted_spread_bps", "delta")] - wide[("mean_quoted_spread_bps", "none")]).to_numpy()
    shapiro = stats.shapiro(d_vol)
    h1_summary = paired_mean_ci(d_vol)
    dz = float(np.mean(d_vol) / np.std(d_vol, ddof=1))
    if shapiro.pvalue > 0.05:
        h1_test = stats.ttest_rel(wide[("realised_volatility", "delta")],
                                  wide[("realised_volatility", "none")])
        h1_name = "Paired t-test"
    else:
        h1_test = stats.wilcoxon(d_vol, alternative="two-sided")
        h1_name = "Wilcoxon signed-rank (normality rejected)"

    h2_test = stats.wilcoxon(d_spread, alternative="two-sided")
    h2_median = float(np.median(d_spread))
    h2_low, h2_high = bootstrap_ci(d_spread, statistic=np.median)
    nonzero_spread = d_spread[d_spread != 0]
    positive_spread = int(np.sum(nonzero_spread > 0))
    sign_test = stats.binomtest(positive_spread, len(nonzero_spread), 0.5, alternative="two-sided")

    swide = sensitivity.pivot(index=["sensitivity_group", "seed"], columns="strategy",
                              values=["realised_volatility", "mean_quoted_spread_bps"])
    swide["vol_difference"] = (swide[("realised_volatility", "delta")]
                               - swide[("realised_volatility", "none")])
    swide["spread_difference"] = (swide[("mean_quoted_spread_bps", "delta")]
                                  - swide[("mean_quoted_spread_bps", "none")])
    swide.columns = [c if isinstance(c, str) else f"{c[0]}_{c[1]}".rstrip("_") for c in swide.columns]
    h3_frame = swide.reset_index().merge(
        sensitivity[["sensitivity_group", "dealer_share"]].drop_duplicates(), on="sensitivity_group"
    )
    h3_test = stats.spearmanr(h3_frame["dealer_share"], h3_frame["vol_difference"])
    rho = float(h3_test.statistic)
    rho_ci = stratified_spearman_ci(h3_frame)

    raw_p = [float(h1_test.pvalue), float(h2_test.pvalue), float(h3_test.pvalue)]
    adjusted = holm_adjust(raw_p)
    tests = {
        "alpha": 0.05,
        "correction": "Holm across H1-H3",
        "H1": {
            "test": h1_name,
            "n_pairs": len(d_vol),
            "shapiro_W": float(shapiro.statistic),
            "shapiro_p": float(shapiro.pvalue),
            "statistic": float(h1_test.statistic),
            "p_raw": raw_p[0],
            "p_holm": float(adjusted[0]),
            "effect": "Mean paired difference in annualised realised volatility (Delta - No hedge)",
            **h1_summary,
            "cohen_dz": dz,
            "conclusion": "reject" if adjusted[0] < 0.05 else "fail_to_reject",
        },
        "H2": {
            "test": "Wilcoxon signed-rank",
            "n_pairs": len(d_spread),
            "statistic": float(h2_test.statistic),
            "p_raw": raw_p[1],
            "p_holm": float(adjusted[1]),
            "effect": "Median paired difference in mean quoted spread, bps (Delta - No hedge)",
            "median_difference": h2_median,
            "ci_low": h2_low,
            "ci_high": h2_high,
            "rank_biserial": rank_biserial_paired(d_spread),
            "difference_skewness": float(stats.skew(d_spread, bias=False)),
            "sign_test_positive": positive_spread,
            "sign_test_n": len(nonzero_spread),
            "sign_test_p_raw": float(sign_test.pvalue),
            "sign_test_role": "Post-audit diagnostic; primary preregistered Wilcoxon test retained",
            "conclusion": "reject" if adjusted[1] < 0.05 else "fail_to_reject",
        },
        "H3": {
            "test": "Spearman rank correlation",
            "n_pairs": len(h3_frame),
            "statistic": rho,
            "p_raw": raw_p[2],
            "p_holm": float(adjusted[2]),
            "effect": "Spearman rho: market-maker share versus paired volatility difference",
            "rho": rho,
            "ci_low": float(rho_ci[0]),
            "ci_high": float(rho_ci[1]),
            "ci_method": "Post-audit stratified percentile bootstrap, 10,000 resamples within each of five share groups",
            "conclusion": "reject" if adjusted[2] < 0.05 else "fail_to_reject",
        },
    }
    (RESULTS / "statistical_tests.json").write_text(json.dumps(tests, indent=2), encoding="utf-8")
    h3_frame.to_csv(RESULTS / "sensitivity_paired_differences.csv", index=False)

    metric_names = [
        "realised_volatility", "mean_quoted_spread_bps", "mean_amihud_illiquidity", "es95",
        "max_drawdown", "excess_kurtosis", "acf_abs_1", "dealer_turnover_shares_per_day",
        "spread_execution_cost_total", "mean_abs_dealer_inventory", "mean_option_premium_at_roll",
    ]
    baseline.groupby("strategy")[metric_names].agg(["mean", "std"]).to_csv(RESULTS / "baseline_summary.csv")
    sensitivity.groupby(["dealer_share", "strategy"])[metric_names].mean().to_csv(RESULTS / "sensitivity_summary.csv")
    effect_rows = []
    for share, group in sensitivity.groupby("dealer_share"):
        gv = group.pivot(index="seed", columns="strategy", values="realised_volatility")
        gs = group.pivot(index="seed", columns="strategy", values="mean_quoted_spread_bps")
        dv = (gv["delta"] - gv["none"]).to_numpy()
        ds = (gs["delta"] - gs["none"]).to_numpy()
        vol_ci = paired_mean_ci(dv)
        spread_ci = paired_mean_ci(ds)
        effect_rows.append({
            "dealer_share": share,
            "vol_effect": vol_ci["mean"], "vol_ci_low": vol_ci["ci_low"], "vol_ci_high": vol_ci["ci_high"],
            "spread_effect": spread_ci["mean"], "spread_ci_low": spread_ci["ci_low"], "spread_ci_high": spread_ci["ci_high"],
        })
    effects = pd.DataFrame(effect_rows)
    effects.to_csv(RESULTS / "sensitivity_effects.csv", index=False)

    spread_effect_rows = []
    for coefficient, group in spread_robustness.groupby("inventory_half_spread"):
        values = ["realised_volatility", "mean_quoted_spread_bps",
                  "mean_hedge_volatility", "mean_dealer_inventory_ratio"]
        paired = group.pivot(index="seed", columns="strategy", values=values)
        ds = (paired[("mean_quoted_spread_bps", "delta")]
              - paired[("mean_quoted_spread_bps", "none")]).to_numpy()
        dv = (paired[("realised_volatility", "delta")]
              - paired[("realised_volatility", "none")]).to_numpy()
        sigma_delta = paired[("mean_hedge_volatility", "delta")].to_numpy()
        sigma_none = paired[("mean_hedge_volatility", "none")].to_numpy()
        ratio_delta = paired[("mean_dealer_inventory_ratio", "delta")].to_numpy()
        ratio_none = paired[("mean_dealer_inventory_ratio", "none")].to_numpy()
        spread_ci = paired_mean_ci(ds)
        direct = 20000.0 * coefficient * (ratio_delta - ratio_none)
        via_volatility = 20000.0 * 0.0020 * (sigma_delta - sigma_none)
        nz = ds[ds != 0]
        robust_sign = stats.binomtest(int(np.sum(nz > 0)), len(nz), 0.5)
        spread_effect_rows.append({
            "inventory_half_spread": coefficient,
            "spread_effect": spread_ci["mean"],
            "spread_ci_low": spread_ci["ci_low"],
            "spread_ci_high": spread_ci["ci_high"],
            "spread_median": float(np.median(ds)),
            "positive_pairs": int(np.sum(ds > 0)),
            "sign_test_p": float(robust_sign.pvalue),
            "direct_inventory_component": float(np.mean(direct)),
            "volatility_component": float(np.mean(via_volatility)),
            "decomposition_error": float(np.max(np.abs(ds - direct - via_volatility))),
            "vol_effect": float(np.mean(dv)),
        })
    spread_effects = pd.DataFrame(spread_effect_rows)
    spread_effects.to_csv(RESULTS / "spread_robustness_effects.csv", index=False)

    # Figure 1: actual calibration series.
    raw = pd.read_csv(ROOT / "data" / "stockdata.csv", parse_dates=["Date"]).set_index("Date").sort_index()
    sp = raw["GSPC"].dropna()
    empirical_returns = np.log(sp).diff().dropna()
    empirical_vol = empirical_returns.rolling(63).std() * np.sqrt(252)
    fig, axes = plt.subplots(3, 1, figsize=(8.2, 7.0), sharex=True,
                             gridspec_kw={"height_ratios": [1.25, 1, 1]})
    axes[0].plot(sp.index, sp.values, color=INK, lw=1.2)
    axes[0].set_title("S&P 500: calibration sample")
    axes[0].set_ylabel("Index level")
    axes[1].plot(empirical_returns.index, 100 * empirical_returns.values, color=GREEN, lw=0.65)
    axes[1].axhline(0, color=GREY, lw=0.6)
    axes[1].set_ylabel("Daily log return, %")
    axes[2].plot(empirical_vol.index, empirical_vol.values, color=VERMILION, lw=0.9)
    axes[2].set_ylabel("63-day annualised volatility")
    axes[2].set_xlabel("Date")
    fig.tight_layout()
    save_figure(fig, "01_empirical_sp500")

    # Figure 2: common-shock representative paths and endogenous spreads.
    fig, axes = plt.subplots(2, 1, figsize=(8.2, 5.8), sharex=True)
    for strategy in strategies:
        p = paths[paths.strategy == strategy]
        axes[0].plot(p.t, p.price, color=COLORS[strategy], lw=1.0, label=LABELS[strategy])
        axes[1].plot(p.t, p.spread_bps, color=COLORS[strategy], lw=0.9, label=LABELS[strategy])
    for ax in axes:
        ax.axvline(250, color=INK, ls="--", lw=0.8)
    axes[0].set_title("Representative paths under common exogenous shocks (seed 20260000)")
    axes[0].set_ylabel("Spot price")
    axes[0].legend(ncol=3, fontsize=8)
    axes[1].set_ylabel("Quoted spread, bps")
    axes[1].set_xlabel("Simulation step (trading day)")
    fig.tight_layout()
    save_figure(fig, "02_representative_paths")

    # Figure 3: replication-level volatility and liquidity metrics.
    fig, axes = plt.subplots(2, 2, figsize=(8.2, 6.4))
    panels = [
        (axes[0, 0], "realised_volatility", "H1: realised volatility", "Annualised volatility"),
        (axes[0, 1], "mean_quoted_spread_bps", "H2: quoted liquidity", "Mean spread, bps"),
        (axes[1, 0], "mean_amihud_illiquidity", "Secondary: Amihud-style illiquidity", "Return / traded value"),
        (axes[1, 1], "dealer_turnover_shares_per_day", "Gross hedging activity", "Mean gross shares per day"),
    ]
    for ax, metric, title, ylabel in panels:
        data = [baseline.loc[baseline.strategy == s, metric] for s in strategies]
        box = ax.boxplot(data, tick_labels=[LABELS[s] for s in strategies], patch_artist=True, showfliers=True)
        for patch, s in zip(box["boxes"], strategies):
            patch.set_facecolor(COLORS[s])
            patch.set_alpha(0.70)
        for median in box["medians"]:
            median.set_color(INK)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.tick_params(axis="x", rotation=18)
    fig.tight_layout()
    save_figure(fig, "03_baseline_distributions")

    # Figure 4: sensitivity across five market-maker shares.
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.7))
    x = 100 * effects.dealer_share.to_numpy()
    yv = effects.vol_effect.to_numpy()
    errv = np.vstack([yv - effects.vol_ci_low.to_numpy(), effects.vol_ci_high.to_numpy() - yv])
    axes[0].errorbar(x, yv, yerr=errv, fmt="o-", color=VERMILION, capsize=4)
    axes[0].axhline(0, color=INK, lw=0.8)
    axes[0].set_title("Paired Delta - No hedge volatility effect")
    axes[0].set_xlabel("Option market makers, % of population")
    axes[0].set_ylabel("Volatility difference (95% CI)")
    ys = effects.spread_effect.to_numpy()
    errs = np.vstack([ys - effects.spread_ci_low.to_numpy(), effects.spread_ci_high.to_numpy() - ys])
    axes[1].errorbar(x, ys, yerr=errs, fmt="o-", color=GREEN, capsize=4)
    axes[1].axhline(0, color=INK, lw=0.8)
    axes[1].set_title("Paired spread effect")
    axes[1].set_xlabel("Option market makers, % of population")
    axes[1].set_ylabel("Spread difference, bps (95% CI)")
    fig.tight_layout()
    save_figure(fig, "04_sensitivity")

    # Figure 5: stylised facts, with empirical benchmark.
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.6))
    sim_means = baseline.groupby("strategy")[["acf_abs_1", "excess_kurtosis"]].mean()
    sim_stds = baseline.groupby("strategy")[["acf_abs_1", "excess_kurtosis"]].std()
    xpos = np.arange(4)
    labels = ["S&P 500", "No hedge", "BS Delta", "Leland"]
    for ax, metric, title, ylabel in [
        (axes[0], "acf_abs_1", "Volatility clustering", "Lag-1 autocorrelation of |returns|"),
        (axes[1], "excess_kurtosis", "Heavy tails", "Excess kurtosis"),
    ]:
        empirical = calibration[metric]
        vals = [empirical] + [sim_means.loc[s, metric] for s in strategies]
        errs = [0] + [sim_stds.loc[s, metric] for s in strategies]
        ax.bar(xpos, vals, yerr=errs, color=[INK, GREY, VERMILION, GREEN], width=0.65, capsize=4)
        ax.set_xticks(xpos, labels, rotation=15, ha="right")
        ax.set_title(title)
        ax.set_ylabel(ylabel)
    fig.tight_layout()
    save_figure(fig, "05_stylized_facts")

    # Figure 6: inventory feedback and spread response.
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.6))
    for strategy in ["none", "delta", "leland"]:
        p = paths[paths.strategy == strategy]
        axes[0].plot(p.t, p.dealer_inventory, color=COLORS[strategy], lw=1.0, label=LABELS[strategy])
    axes[0].axvline(250, color=INK, ls="--", lw=0.8)
    axes[0].set_title("Market-maker stock inventory: representative run")
    axes[0].set_xlabel("Simulation step")
    axes[0].set_ylabel("Shares")
    axes[0].legend(fontsize=8)
    scat = axes[1].scatter(baseline.mean_abs_dealer_inventory, baseline.mean_quoted_spread_bps,
                           c=baseline.strategy.map(COLORS), s=20, alpha=0.75)
    axes[1].set_title("Inventory risk and quoted spread across replications")
    axes[1].set_xlabel("Mean absolute dealer inventory, shares")
    axes[1].set_ylabel("Mean quoted spread, bps")
    fig.tight_layout()
    save_figure(fig, "06_dealer_activity")

    # Figure 7: H2 robustness and exact linear spread decomposition.
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.7))
    xr = 10000 * spread_effects.inventory_half_spread.to_numpy()
    yr = spread_effects.spread_effect.to_numpy()
    errr = np.vstack([yr - spread_effects.spread_ci_low.to_numpy(),
                      spread_effects.spread_ci_high.to_numpy() - yr])
    axes[0].errorbar(xr, yr, yerr=errr, fmt="o-", color=VERMILION, capsize=4)
    axes[0].axhline(0, color=INK, lw=0.8)
    axes[0].set_title("H2 sensitivity to the inventory-spread coefficient")
    axes[0].set_xlabel("inventory_half_spread × 10,000")
    axes[0].set_ylabel("Paired spread effect, bps (95% CI)")
    axes[1].plot(xr, spread_effects.direct_inventory_component, "o-", color=GREEN,
                 label="Direct inventory component")
    axes[1].plot(xr, spread_effects.volatility_component, "o-", color=OCHRE,
                 label="Through measured volatility")
    axes[1].axhline(0, color=INK, lw=0.8)
    axes[1].set_title("Exact decomposition of the mean spread effect")
    axes[1].set_xlabel("inventory_half_spread × 10,000")
    axes[1].set_ylabel("Component, bps")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    save_figure(fig, "07_spread_robustness")

    # Run manifest binds reported figures to exact configurations and seeds.
    manifest = {
        "baseline_runs": len(baseline),
        "sensitivity_runs": len(sensitivity),
        "spread_robustness_runs": len(spread_robustness),
        "total_runs": len(baseline) + len(sensitivity) + len(spread_robustness),
        "replications_per_configuration": 30,
        "steps_per_run": 1500,
        "burn_in": 250,
        "analysed_steps": 1250,
        "baseline_seed_range": [20260000, 20260029],
        "sensitivity_seed_ranges": [[20300000 + g * 1000, 20300029 + g * 1000] for g in range(5)],
        "spread_robustness_coefficients": [0.0, 0.0006, 0.0012, 0.0018, 0.0024],
        "spread_robustness_seed_range": [20260000, 20260029],
        "figures": [f"{i:02d}_{name}.png" for i, name in enumerate([
            "empirical_sp500", "representative_paths", "baseline_distributions",
            "sensitivity", "stylized_facts", "dealer_activity", "spread_robustness"], start=1)],
    }
    (RESULTS / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(tests, indent=2))


if __name__ == "__main__":
    main()
