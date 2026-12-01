"""RQ2 H<->R patching 분석: 위치별·층별 transfer 요약 + 7B vs 8B 그림.

사용 (Mac, 레포 루트):
  python scripts/mi/analyze_rq2.py --r7 results/job-223308 --r8 results/job-223309 \
      --rq1-7 results/job-220724/patching_summary.csv --rq1-8 results/job-220871/patching.csv \
      --out results/job-223309
출력: rq2_summary_<model>.csv (방향·위치·층별 중앙값/사분위/y1 비율), rq2_transitions.csv, rq2_7b_vs_8b.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SETS = ["ref_end", "qrest", "post_ref", "last"]
COL = {"ref_end": "#f47230", "qrest": "#00b894", "post_ref": "#257de0", "last": "#6a4ce2"}
RQ1_BAND = {"7B": (15, 19), "8B": (16, 22)}
MIN_DEN = 1.0  # |Δ_Y − Δ_X| < 1 이면 transfer 불안정 → 제외


def load(d: Path) -> pd.DataFrame:
    df = pd.read_csv(d / "rq2_patching.csv")
    df["den"] = df.delta_y - df.delta_x
    df["h_correct"] = np.where(df.direction == "R->H", df.x_correct, df.y_correct)
    return df


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    k = df[df.den.abs() >= MIN_DEN]
    g = k.groupby(["direction", "patch_set", "layer"])
    s = g.transfer.agg(n="count", median="median",
                       q25=lambda x: x.quantile(.25), q75=lambda x: x.quantile(.75)).reset_index()
    s["pred_y1"] = g.pred_is_y1.mean().values
    return s


def first_layer(s, direction, ps, thr):
    c = s[(s.direction == direction) & (s.patch_set == ps)].sort_values("layer")
    hit = c[c["median"] >= thr]
    return int(hit.layer.iloc[0]) if len(hit) else None


def rq1_curve(path: Path) -> pd.Series:
    t = pd.read_csv(path)
    if "transfer_median" in t.columns:
        return t[t.patch_set == "qspan"].set_index("layer").transfer_median
    return t[t.patch_set == "qspan"].groupby("layer").transfer.median()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--r7", required=True)
    ap.add_argument("--r8", required=True)
    ap.add_argument("--rq1-7", required=True)
    ap.add_argument("--rq1-8", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    models = {"7B": (load(Path(a.r7)), rq1_curve(Path(a.rq1_7)), 28),
              "8B": (load(Path(a.r8)), rq1_curve(Path(a.rq1_8)), 36)}
    rows = []
    sums = {}
    for m, (df, rq1, nl) in models.items():
        p = df.drop_duplicates("pair")
        print(f"[{m}] pairs={len(p)} kept={(p.den.abs() >= MIN_DEN).sum()} "
              f"H acc={p.h_correct.mean():.3f}")
        s = summarize(df)
        s.to_csv(out / f"rq2_summary_{m.lower()}.csv", index=False)
        sums[m] = s
        r50 = rq1[rq1 >= .5].index.min()
        r90 = rq1[rq1 >= .9].index.min()
        for dr in ["R->H", "H->R"]:
            for ps in SETS:
                rows.append({"model": m, "direction": dr, "patch_set": ps,
                             "L50": first_layer(s, dr, ps, .5), "L90": first_layer(s, dr, ps, .9),
                             "peak_layer": int(s[(s.direction == dr) & (s.patch_set == ps)]
                                               .set_index("layer")["median"].idxmax()),
                             "peak": round(s[(s.direction == dr) & (s.patch_set == ps)]["median"].max(), 3),
                             "rq1_qspan_L50": int(r50), "rq1_qspan_L90": int(r90), "n_layers": nl})
    tr = pd.DataFrame(rows)
    tr.to_csv(out / "rq2_transitions.csv", index=False)
    print(tr[tr.patch_set.isin(["post_ref", "last"])].to_string(index=False))

    fig, axes = plt.subplots(2, 2, figsize=(12, 7.6), sharey=True)
    titles = {"R->H": "R → H  (patch R's states into H)", "H->R": "H → R  (patch H's states into R)"}
    for i, (m, (df, rq1, nl)) in enumerate(models.items()):
        s = sums[m]
        for j, dr in enumerate(["R->H", "H->R"]):
            ax = axes[i, j]
            lo, hi = RQ1_BAND[m]
            ax.axvspan(lo - .5, hi + .5, color="#999999", alpha=.13, lw=0)
            ax.plot(rq1.index, rq1.values, color="#777777", lw=1.5, ls="--", label="RQ1 qspan (swap info)")
            for ps in SETS:
                c = s[(s.direction == dr) & (s.patch_set == ps)].sort_values("layer")
                ax.fill_between(c.layer, c.q25, c.q75, color=COL[ps], alpha=.12, lw=0)
                ax.plot(c.layer, c["median"], color=COL[ps], lw=2, label=ps, marker="o", ms=3)
            ax.axhline(0, color="#bbbbbb", lw=.8)
            ax.axhline(1, color="#bbbbbb", lw=.8, ls=":")
            ax.set_xlim(-.5, nl - .5)
            ax.set_ylim(-1.8, 2.0)
            ax.set_title(f"Qwen{'2.5-VL-7B' if m == '7B' else '3-VL-8B'} · {titles[dr]}", fontsize=10.5)
            ax.grid(axis="y", color="#eeeeee", lw=.6)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            if j == 0:
                ax.set_ylabel("transfer (median, IQR band)")
            if i == 1:
                ax.set_xlabel("layer")
            ax.text((lo + hi) / 2, -1.72, f"RQ1 swap-info move\nL{lo}–{hi}", fontsize=8, color="#666666", ha="center", va="bottom")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=5, frameon=False, fontsize=9.5, bbox_to_anchor=(.5, 1.0))
    fig.suptitle("RQ2: H/R reference choice reaches post-ref tokens 3–7 layers before the RQ1 swap info, done no later than it",
                 y=1.045, fontsize=12)
    fig.tight_layout()
    fig.savefig(out / "rq2_7b_vs_8b.png", dpi=160, bbox_inches="tight")
    print("saved", out / "rq2_7b_vs_8b.png")


if __name__ == "__main__":
    main()
