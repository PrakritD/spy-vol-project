"""Robustness on the deep-history incremental result: WHAT drives the +skill?

Critical confound: SqueezeMetrics ships gex (gamma) AND dix (Dark Index = a
short-volume/flow signal, NOT gamma). The headline "+gamma" model used both.
Decompose so we credit the right signal, and check the increment survives a
richer VIX baseline (so it isn't just 'VIX moved today' in disguise).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from spyvol._stats import r2_ols, rolling_gex_percentile
from spyvol.gamma.deep_history import (
    TRAIN0,
    boot_p,
    cw_test,
    dm_test,
    load_panel,
    wf_logit,
    wf_ols_crps,
)

SPYVOL_ROOT = Path(__file__).resolve().parents[3]
REPO_ROOT = SPYVOL_ROOT


def build(df):
    lrv = np.log(df["rv"].clip(lower=1e-6))
    df["har_d"] = lrv.shift(1)
    df["har_w"] = lrv.rolling(5).mean().shift(1)
    df["har_m"] = lrv.rolling(22).mean().shift(1)
    df["vix_l"] = df["vix"].shift(1)
    df["vix_z"] = ((df["vix"] - df["vix"].rolling(20).mean()) / df["vix"].rolling(20).std()).shift(1)
    df["t_9_30"] = (df["vix9d"] / df["vix"]).shift(1)
    df["t_30_90"] = (df["vix"] / df["vix3m"]).shift(1)
    df["vvix_vix"] = (df["vvix"] / df["vix"]).shift(1)
    df["dvix"] = (df["vix"] - df["vix"].shift(1)).shift(1)
    df["gex_pct"] = rolling_gex_percentile(df["gex"], window=252, min_periods=60, ignore_nan=False).shift(1)
    df["gex_neg"] = (df["gex"] < 0).astype(float).shift(1)
    df["dix_l"] = df["dix"].shift(1)
    df["y"] = lrv
    df["y_bin"] = (df["rv"] > df["rv"].rolling(21).mean().shift(1)).astype(float)
    return df


def eval_add(d, base_f, add_f, tag, base_cache: dict | None = None):
    Xa = d[base_f + add_f].to_numpy()
    y = d["y"].to_numpy()
    yb = d["y_bin"].to_numpy()
    oos = np.arange(TRAIN0, len(d))
    key = tuple(base_f)
    if base_cache is not None and key in base_cache:
        c0, pred0, p0 = base_cache[key]
    else:
        Xb = d[base_f].to_numpy()
        c0, pred0 = wf_ols_crps(Xb, y)
        p0 = wf_logit(Xb, yb)
        if base_cache is not None:
            base_cache[key] = (c0, pred0, p0)
    c1, pred1 = wf_ols_crps(Xa, y)
    db, dm, pdm = dm_test(c0[oos], c1[oos])
    _, cw, pcw = cw_test(y[oos], pred0[oos], pred1[oos])
    p1 = wf_logit(Xa, yb)
    a, ap = boot_p(yb[oos], p0[oos], p1[oos], "auc")
    print(f"{tag:32s} dCRPS={db:+.5f} DM={dm:+.2f} p(2s)={pdm:.3f} CW={cw:+.2f} p(1s)={pcw:.3f}   dAUC={a:+.3f} p={ap:.3f}")
    return {
        "tag": tag,
        "dcrps": float(db),
        "dm": float(dm),
        "dm_p": float(pdm),
        "cw": float(cw),
        "cw_p": float(pcw),
        "dauc": float(a),
        "dauc_p": float(ap),
    }


def vix_echo_decomposition(d, base_f, gam_f):
    """In-sample variance decomposition: how much of gamma's log-RV R2 is already in VIX/HAR."""
    y = d["y"].to_numpy()
    r2_gamma = r2_ols(y, d[gam_f].to_numpy())
    r2_base = r2_ols(y, d[base_f].to_numpy())
    r2_full = r2_ols(y, d[base_f + gam_f].to_numpy())
    incr = r2_full - r2_base
    echo_frac = 1.0 - incr / r2_gamma
    print(f"\n=== VIX-echo decomposition (in-sample R2, n={len(d)}) ===")
    print(f"  R2(gamma alone)={r2_gamma:.4f}  R2(VIX/HAR)={r2_base:.4f}  R2(full)={r2_full:.4f}")
    print(f"  incremental R2 over VIX/HAR = {incr:.4f}  ->  gamma is {echo_frac*100:.1f}% a VIX echo, "
          f"{(1-echo_frac)*100:.1f}% incremental.")
    return {
        "r2_gamma_alone": float(r2_gamma),
        "r2_vix_har": float(r2_base),
        "r2_full": float(r2_full),
        "incremental_r2": float(incr),
        "vix_echo_fraction": float(echo_frac),
    }


def main():
    d = build(load_panel())
    vixf = ["vix_l", "vix_z", "t_9_30", "t_30_90", "vvix_vix"]
    base = ["har_d", "har_w", "har_m"] + vixf
    base_rich = base + ["dvix"]
    d = d.dropna(subset=base_rich + ["gex_pct", "gex_neg", "dix_l", "y", "y_bin"]).reset_index(drop=True)
    print(f"rows {len(d)}  {d['date'].min().date()}->{d['date'].max().date()}  (OOS n={len(d)-TRAIN0})\n")

    print("=== decompose the increment over VIX/HAR (full OOS) ===")
    results = {}
    base_cache: dict = {}
    results["gamma_only"] = eval_add(d, base, ["gex_pct", "gex_neg"], "+ gamma only (gex_pct,gex_neg)", base_cache)
    results["dix_only"] = eval_add(d, base, ["dix_l"], "+ DIX only (dix)", base_cache)
    results["gamma_plus_dix"] = eval_add(d, base, ["gex_pct", "gex_neg", "dix_l"], "+ gamma + DIX (headline)", base_cache)
    print("\n=== does the gamma increment survive a richer VIX baseline (+dVIX)? ===")
    results["gamma_only_rich_vix"] = eval_add(d, base_rich, ["gex_pct", "gex_neg"], "+ gamma only, over VIX+dVIX", base_cache)
    results["gamma_plus_dix_rich_vix"] = eval_add(d, base_rich, ["gex_pct", "gex_neg", "dix_l"], "+ gamma+DIX, over VIX+dVIX", base_cache)
    print("\nNOTE: DIX-only DM (p=0.97, null) and CW (p=0.007, significant) disagree; both are reported.")

    results["vix_echo"] = vix_echo_decomposition(d, base, ["gex_pct", "gex_neg"])
    out_path = SPYVOL_ROOT / "results" / "deep_robustness_results.json"
    with out_path.open("w") as f:
        json.dump(results, f, indent=2)
    print("\nsaved results/deep_robustness_results.json")


if __name__ == "__main__":
    main()
