"""Phase 2 (growth): is the gamma edge nonlinear/threshold, or just the small linear bit?

Test: regime-switching HAR (HAR dynamics interacted with the gamma-sign flip) vs the
linear-gamma model, OOS, DM-on-CRPS, plus residual log-RV by gamma percentile decile.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from spyvol.gamma.deep_history import TRAIN0, dm_test, load_panel, wf_ols_crps
from spyvol.gamma.deep_robustness import build


def main() -> None:
    d = build(load_panel())
    for c in ["har_d", "har_w", "har_m"]:
        d["sw_" + c] = d["gex_neg"] * d[c]
    vixf = ["vix_l", "vix_z", "t_9_30", "t_30_90", "vvix_vix"]
    base = ["har_d", "har_w", "har_m"] + vixf
    lin = base + ["gex_pct", "gex_neg"]
    nonlin = lin + ["sw_har_d", "sw_har_w", "sw_har_m"]
    d = d.dropna(subset=nonlin + ["y"]).reset_index(drop=True)
    y = d["y"].to_numpy()
    oos = np.arange(TRAIN0, len(d))
    print(f"rows {len(d)}  {d['date'].min().date()}->{d['date'].max().date()}  OOS n={len(oos)}  %short-g={d['gex_neg'].mean()*100:.1f}%\n")

    cB, _ = wf_ols_crps(d[base].to_numpy(), y)
    cL, _ = wf_ols_crps(d[lin].to_numpy(), y)
    cN, _ = wf_ols_crps(d[nonlin].to_numpy(), y)

    def show(tag, a, b):
        db, dm, p = dm_test(a[oos], b[oos])
        print(f"{tag:34s} dCRPS={db:+.5f} DM={dm:+.2f} p={p:.3f}")

    print("=== OOS CRPS comparisons (positive dCRPS => second model better) ===")
    show("linear gamma  vs  VIX/HAR", cB, cL)
    show("threshold     vs  VIX/HAR", cB, cN)
    show("threshold     vs  linear gamma  (KEY)", cL, cN)

    print("\n=== shape of gamma -> log-RV (residual after VIX/HAR), by gamma percentile decile ===")
    X = np.column_stack([np.ones(len(d))] + [d[c].to_numpy() for c in base])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    d["_resid"] = y - X @ beta
    d["_dec"] = pd.qcut(d["gex_pct"], 10, labels=False, duplicates="drop")
    for dec, v in d.groupby("_dec")["_resid"].mean().items():
        bar = "#" * int(abs(v) * 200)
        print(f"  gex_pct decile {int(dec)+1:2d} (low=short-g): resid={v:+.4f} {bar}")

    print("\n=== VERDICT ===")
    db, _, p = dm_test(cL[oos], cN[oos])
    if db > 0 and p < 0.05:
        print(f"NONLINEAR adds value: regime-switching beats linear gamma (dCRPS={db:+.5f}, p={p:.3f}).")
    elif db <= 0 and p < 0.05:
        print(f"Threshold model is WORSE than linear (overfit; dCRPS={db:+.5f}, p={p:.3f}).")
    else:
        print(f"No significant difference (dCRPS={db:+.5f}, p={p:.3f}) on daily deep data.")


if __name__ == "__main__":
    main()
