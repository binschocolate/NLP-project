"""attn_knockout.py 결과 분석 (CPU).

각 문항에서 차단 효과 = Δ_variant − Δ_none (Δ = logit(y1) − logit(y0), 같은 배치 경로 기준선 대비)
  음수: y0 쪽으로 밀림 (y1 정보를 끊었다)   양수: y1 쪽으로 밀림 (y0 정보를 끊었다)
또한 6색 중 y1을 고른 비율(acc_y1), y0을 고른 비율(acc_y0)을 기록.

출력: knockout_summary.csv (group × query_span × key_set × window), 그림 knockout_qwen25_7b.png
사용: python analyze_knockout.py <knockout.csv> [--out <dir>]
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

GROUP_ORDER = ["V", "R", "H_full", "H_second_only_second", "H_second_only_first",
               "H_first_only_first", "H_first_only_second", "H_none"]
GROUP_LABEL = {"V": "V: swapped image", "R": "R: original-scene question",
               "H_full": "H full-swap scenes", "H_second_only_second": "H second_only, answered y1",
               "H_second_only_first": "H second_only, answered y0",
               "H_first_only_first": "H first_only, answered y1", "H_first_only_second": "H first_only, answered y0",
               "H_none": "H no-swap scenes"}
KEY_ORDER = ["img_src", "img_q", "img_other", "hyp", "img_all"]
KEY_LABEL = {"img_src": "image: source object (arrives at query pos.)", "img_q": "image: object at query pos. (y0)",
             "img_other": "image: third object", "hyp": "hypothesis sentence", "img_all": "image: all tokens"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--out", default=None)
    ap.add_argument("--title", default="Qwen2.5-VL-7B")
    ap.add_argument("--tag", default="qwen25_7b")
    a = ap.parse_args()
    out = Path(a.out) if a.out else Path(a.csv).parent
    out.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(a.csv)))
    base = {}
    for r in rows:
        if r["key_set"] == "none":
            base[r["sample_id"]] = r
    agg = defaultdict(list)
    for r in rows:
        if r["key_set"] == "none":
            agg[(r["group"], "none", "none", 0, 0)].append((0.0, r["pred"] == r["y1"], r["pred"] == r["y0"]))
            continue
        b = base[r["sample_id"]]
        eff = float(r["delta"]) - float(b["delta"])
        agg[(r["group"], r["query_span"], r["key_set"], int(r["win_start"]), int(r["win_end"]))].append(
            (eff, r["pred"] == r["y1"], r["pred"] == r["y0"]))

    with open(out / "knockout_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group", "query_span", "key_set", "win_start", "win_end", "n", "effect_mean", "effect_sem",
                    "acc_y1", "acc_y0"])
        for k in sorted(agg, key=lambda k: (GROUP_ORDER.index(k[0]) if k[0] in GROUP_ORDER else 99,) + k[1:]):
            v = np.array(agg[k], dtype=float)
            sem = v[:, 0].std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0
            w.writerow(list(k) + [len(v), f"{v[:, 0].mean():.3f}", f"{sem:.3f}", f"{v[:, 1].mean():.3f}",
                                  f"{v[:, 2].mean():.3f}"])

    # 콘솔 요약: 전체 층 차단(0~28) 결과
    groups = [g for g in GROUP_ORDER if any(k[0] == g for k in agg)]
    print(f"{'group':<26}{'span':<7}{'key':<11}{'effect':>8}{'acc_y1':>8}{'acc_y0':>8}   (전체 층 차단; 기준선 acc_y1/acc_y0)")
    for g in groups:
        bv = np.array(agg[(g, "none", "none", 0, 0)], dtype=float)
        print(f"{g:<26}{'-':<7}{'none':<11}{0:>8.2f}{bv[:, 1].mean():>8.2f}{bv[:, 2].mean():>8.2f}")
        full = [k for k in agg if k[0] == g and k[1] != "none" and k[3] == 0 and k[4] >= 28]
        for k in sorted(full, key=lambda k: (k[1], KEY_ORDER.index(k[2]))):
            v = np.array(agg[k], dtype=float)
            print(f"{'':<26}{k[1]:<7}{k[2]:<11}{v[:, 0].mean():>8.2f}{v[:, 1].mean():>8.2f}{v[:, 2].mean():>8.2f}")

    # 그림: 그룹별 패널, x = 차단 창 시작 층, y = 효과 (질문 구간 전체 차단)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    C = {"img_src": "#2a78d6", "img_q": "#eb6834", "img_other": "#1baf7a", "hyp": "#e87ba4", "img_all": "#52514e"}
    TXT, SEC, GRID = "#0b0b0b", "#52514e", "#e6e5e0"
    plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": SEC, "axes.labelcolor": SEC,
                         "xtick.color": SEC, "ytick.color": SEC})
    n = len(groups)
    fig, axes = plt.subplots(1, n, figsize=(3.3 * n, 3.8), sharey=True, facecolor="#fcfcfb")
    axes = np.atleast_1d(axes)
    for ax, g in zip(axes, groups):
        ax.set_facecolor("#fcfcfb")
        for ks in KEY_ORDER:
            ks_keys = sorted([k for k in agg if k[0] == g and k[1] == "qspan" and k[2] == ks and k[4] - k[3] < 28],
                             key=lambda k: k[3])
            if not ks_keys:
                continue
            xs = [(k[3] + k[4] - 1) / 2 for k in ks_keys]
            m = [np.mean([e[0] for e in agg[k]]) for k in ks_keys]
            se = [np.std([e[0] for e in agg[k]], ddof=1) / np.sqrt(len(agg[k])) for k in ks_keys]
            ls = "--" if ks == "img_all" else "-"
            ax.plot(xs, m, ls, color=C[ks], lw=2 if ks != "img_all" else 1.3, marker="o", ms=3.5,
                    label=KEY_LABEL[ks])
            ax.fill_between(xs, np.array(m) - se, np.array(m) + se, color=C[ks], alpha=0.12, lw=0)
        ax.axhline(0, color=SEC, lw=0.8)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.set_title(GROUP_LABEL.get(g, g), loc="left", color=TXT, fontsize=9.5)
        ax.set_xlabel("blocked layers (window center)")
    axes[0].set_ylabel("effect on Δ = logit(y1) − logit(y0)")
    handles, labels = axes[0].get_legend_handles_labels()
    for ax in axes[1:]:
        h, l = ax.get_legend_handles_labels()
        for hh, ll in zip(h, l):
            if ll not in labels:
                handles.append(hh)
                labels.append(ll)
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False, fontsize=8.5, labelcolor=TXT)
    fig.suptitle(f"{a.title} attention knockout: question span → key set, 5-layer windows",
                 x=0.01, ha="left", color=TXT, fontsize=11)
    fig.tight_layout(rect=(0, 0.08, 1, 0.94))
    fig.savefig(out / f"knockout_{a.tag}.png", dpi=170, facecolor="#fcfcfb")
    print(f"[out] {out}")


if __name__ == "__main__":
    main()
