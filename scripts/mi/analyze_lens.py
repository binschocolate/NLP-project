"""logit_lens.py 결과 분석 (CPU).

Δ(l) = logit_l(y1) − logit_l(y0), 마지막 토큰, 층 l = 0(임베딩) … L
  y0 = 원래 장면의 답(observed_answer), y1 = 교환 후 답(hypothetical_answer)
  V(실제 교환 이미지)·H(가정 교환)는 y1이 정답 → 끝에서 Δ>0이어야 정답
  R(원래 장면 질문)은 y0이 정답 → 끝에서 Δ<0이어야 정답

그룹 (답이 바뀌는 위치만)
  V, R
  H 장면 패턴 (analyze_run.py와 같은 정의, (장면, 연산)의 두 변경 위치 답으로 판정)
    full        두 위치 모두 y1
    none        두 위치 모두 y0
    second_only 나중 언급 객체가 도착한 위치만 y1 → 문항을 'arrive2nd'(y1)·'arrive1st'(y0)로 나눔
    first_only

출력: summary.csv (그룹 × 층 평균 Δ, 순위), decision_layer.csv, items_delta.csv
사용: python analyze_lens.py <lens_dir> <scenes.jsonl> [--out <dir>]
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def load_jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def scene_patterns(items, color_of):
    """(scene_id, op) → 패턴, 문항 sample_id → 도착 객체 지칭 순서."""
    H = [r for r in items if r["condition"] == "H" and r["answer_changes"]]
    units = defaultdict(list)
    arrive = {}
    for r in H:
        shape_by_color = {c: s for s, c in color_of[r["scene_id"]].items()}
        shp = shape_by_color[r["hypothetical_answer"]]
        arrive[r["sample_id"]] = "first" if shp == r["hypothesis_shapes"][0] else "second"
        units[(r["scene_id"], r["operation_id"])].append(r)
    pat = {}
    for key, rs in units.items():
        st = {}
        for r in rs:
            a = r["parsed_answer"] if r["parse_status"] == "valid" else None
            st[arrive[r["sample_id"]]] = "y1" if a == r["hypothetical_answer"] else \
                "y0" if a == r["observed_answer"] else "x"
        f, s = st.get("first"), st.get("second")
        pat[key] = ("full" if f == s == "y1" else "none" if f == s == "y0" else
                    "first_only" if (f, s) == ("y1", "y0") else
                    "second_only" if (f, s) == ("y0", "y1") else "other")
    return pat, arrive


def decision_layer(d):
    """마지막 층의 부호가 그 층부터 끝까지 유지되는 첫 층."""
    s = np.sign(d)
    final = s[-1]
    l = len(d) - 1
    while l > 0 and s[l - 1] == final:
        l -= 1
    return l


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("lens_dir")
    ap.add_argument("scenes")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    ld = Path(a.lens_dir)
    out = Path(a.out) if a.out else ld / "analysis"
    out.mkdir(parents=True, exist_ok=True)

    meta = json.load(open(ld / "meta.json"))
    colors = meta["colors"]
    ci = {c: i for i, c in enumerate(colors)}
    z = np.load(ld / "lens.npz")
    cl, cr = z["color_logit"], z["color_rank"]                 # [U, L+1, 6]
    items = load_jsonl(ld / "items.jsonl")
    color_of = {s["scene_id"]: {o["shape"]: o["color"] for o in s["objects"]} for s in load_jsonl(a.scenes)}
    pat, arrive = scene_patterns(items, color_of)

    rows = []
    for r in items:
        if not r.get("answer_changes") or r["condition"] not in ("H", "R", "V"):
            continue
        u, y0, y1 = r["u"], ci[r["observed_answer"]], ci[r["hypothetical_answer"]]
        d = cl[u, :, y1] - cl[u, :, y0]
        g = [r["condition"]]
        if r["condition"] == "H":
            p = pat[(r["scene_id"], r["operation_id"])]
            g.append(f"H_{p}")
            if p == "second_only":
                g.append(f"H_second_only_arrive{arrive[r['sample_id']]}")
            g.append("H_correct" if r["is_correct"] else "H_wrong")
        rows.append({"r": r, "d": d, "rank_y0": cr[u, :, y0], "rank_y1": cr[u, :, y1], "groups": g,
                     "dl": decision_layer(d)})

    groups = defaultdict(list)
    for x in rows:
        for g in x["groups"]:
            groups[g].append(x)
    order = ["V", "R", "H", "H_correct", "H_wrong", "H_full", "H_none", "H_second_only",
             "H_second_only_arrivesecond", "H_second_only_arrivefirst", "H_first_only", "H_other"]
    order = [g for g in order if g in groups] + sorted(set(groups) - set(order))
    L1 = cl.shape[1]

    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group", "n", "layer", "delta_mean", "delta_sem", "frac_delta_pos",
                    "rank_y0_median", "rank_y1_median"])
        for g in order:
            D = np.stack([x["d"] for x in groups[g]])
            R0 = np.stack([x["rank_y0"] for x in groups[g]])
            R1 = np.stack([x["rank_y1"] for x in groups[g]])
            for l in range(L1):
                w.writerow([g, len(D), l, f"{D[:, l].mean():.4f}",
                            f"{D[:, l].std(ddof=1) / np.sqrt(len(D)) if len(D) > 1 else 0:.4f}",
                            f"{(D[:, l] > 0).mean():.4f}", int(np.median(R0[:, l])), int(np.median(R1[:, l]))])

    with open(out / "decision_layer.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group", "n", "final_delta_pos_frac", "decision_layer_median", "q25", "q75"])
        for g in order:
            dls = np.array([x["dl"] for x in groups[g]])
            fp = np.mean([x["d"][-1] > 0 for x in groups[g]])
            w.writerow([g, len(dls), f"{fp:.3f}", int(np.median(dls)),
                        int(np.percentile(dls, 25)), int(np.percentile(dls, 75))])

    with open(out / "items_delta.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sample_id", "condition", "groups", "is_correct", "decision_layer"] +
                   [f"d{l}" for l in range(L1)])
        for x in rows:
            w.writerow([x["r"]["sample_id"], x["r"]["condition"], "|".join(x["groups"]),
                        x["r"]["is_correct"], x["dl"]] + [f"{v:.3f}" for v in x["d"]])

    print(f"[pattern] {dict(sorted(__import__('collections').Counter(pat.values()).items()))}")
    print(f"{'group':<30}{'n':>5}  " + "  ".join(f"L{l:>2}" for l in range(0, L1, 4)) + "  final  dec.layer")
    for g in order:
        D = np.stack([x["d"] for x in groups[g]]).mean(0)
        dls = np.median([x["dl"] for x in groups[g]])
        print(f"{g:<30}{len(groups[g]):>5}  " + "  ".join(f"{D[l]:>4.1f}" for l in range(0, L1, 4)) +
              f"  {D[-1]:>5.1f}  {dls:>5.0f}")
    print(f"[out] {out}")


if __name__ == "__main__":
    main()
