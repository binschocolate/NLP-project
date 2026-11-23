"""Linear probing on cached residual streams (logit_lens.py --save-hidden 결과).

목적 (RQ1): 가설 (A) modified-scene representation vs (B) question transformation 의 1차 판별.
Qwen2.5-VL은 이미지 토큰이 텍스트보다 앞이고 causal이라, 가정 교환 정보는 텍스트 토큰에만 있을 수 있다.

프로브 (모두 H 조건, 다항 로지스틱 회귀, family 단위 5-fold CV)
  [unit = (장면, 연산) 360개, 위치 = hyp_end (질문이 나오기 전, 가정 문장 끝 '.')]
    pair_pos         교환되는 두 위치 {LM, MR, LR}              ← 언급된 두 객체의 위치를 찾았나
    orig_color_<p>   위치 p의 원래 색 (6)                        ← 원래 장면 (대조)
    post_color_<p>   위치 p의 교환 후 색 (6)                     ← (A) 바뀐 장면 표현
      * orig/post는 p가 교환 대상인 unit만 사용 (둘이 다른 경우만, 240개)
  [unit = H 문항 1080개, 위치 = pos_word / last]
    query_pos        질문 위치 (3)                               ← 대조
    src_pos          교환 후 질문 위치에 오는 객체의 원래 위치 (3) ← (B) 참조할 원본 위치
                     변경 위치 문항(720)만 평가 (비변경은 src = query라 자명)
    answer_y1        교환 후 정답 색 (6), 변경 위치 문항만
    answer_y0        원래 답 색 (6), 변경 위치 문항만

각 (프로브, 토큰 위치, 층)에 대해 held-out 정확도, 다수 클래스 기준선, 라벨 셔플 대조(control),
그리고 장면 패턴(full / none / second_only / first_only)별 held-out 정확도를 기록한다.

사용: python probe_hidden.py --lens-dir <job-220464> --scenes <scenes.jsonl> --out <csv 경로> [--device cuda:0]
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

POS = ("left", "middle", "right")
PAIRS = {frozenset(("left", "middle")): 0, frozenset(("middle", "right")): 1, frozenset(("left", "right")): 2}


def load_jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def scene_patterns(items, shape_of_color):
    H = [r for r in items if r["condition"] == "H" and r["answer_changes"]]
    units, arrive = defaultdict(list), {}
    for r in H:
        shp = shape_of_color[r["scene_id"]][r["hypothetical_answer"]]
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
    return pat


def fit_predict(Xtr, ytr, Xte, n_cls, l2, device, iters=100):
    mu, sd = Xtr.mean(0, keepdim=True), Xtr.std(0, keepdim=True) + 1e-4
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    W = torch.zeros(Xtr.shape[1], n_cls, device=device, requires_grad=True)
    b = torch.zeros(n_cls, device=device, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], lr=1, max_iter=iters, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(Xtr @ W + b, ytr) + l2 * (W ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    with torch.no_grad():
        return (Xte @ W + b).argmax(1)


def cv_probe(X, y, groups, n_cls, l2, device, n_folds=5, seed=0):
    """family 단위 fold. held-out 예측 벡터 반환."""
    fam = np.array(sorted(set(groups)))
    rng = np.random.default_rng(seed)
    rng.shuffle(fam)
    fold_of = {f: i % n_folds for i, f in enumerate(fam)}
    folds = np.array([fold_of[g] for g in groups])
    pred = np.full(len(y), -1)
    Xt = torch.tensor(X, dtype=torch.float32, device=device)
    yt = torch.tensor(y, dtype=torch.long, device=device)
    for k in range(n_folds):
        tr, te = np.where(folds != k)[0], np.where(folds == k)[0]
        if len(te) == 0:
            continue
        pred[te] = fit_predict(Xt[tr], yt[tr], Xt[te], n_cls, l2, device).cpu().numpy()
    return pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lens-dir", required=True)
    ap.add_argument("--scenes", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--l2", type=float, default=1e-3)
    ap.add_argument("--layers", default="all")
    a = ap.parse_args()
    ld = Path(a.lens_dir)
    dev = a.device if torch.cuda.is_available() else "cpu"

    meta = json.load(open(ld / "meta.json"))
    colors = meta["colors"]
    cidx = {c: i for i, c in enumerate(colors)}
    pnames = meta["position_names"]
    P = {n: i for i, n in enumerate(pnames)}
    print(f"[load] hidden.npy …", flush=True)
    hidden = np.load(ld / "hidden.npy", mmap_mode="r")
    hmask = np.load(ld / "hidden_mask.npy")
    U, _, L1, D = hidden.shape
    layers = range(L1) if a.layers == "all" else [int(x) for x in a.layers.split(",")]
    items = load_jsonl(ld / "items.jsonl")
    scenes = {s["scene_id"]: s for s in load_jsonl(a.scenes)}
    pos_of_shape = {k: {o["shape"]: o["position"] for o in s["objects"]} for k, s in scenes.items()}
    color_at = {k: {o["position"]: o["color"] for o in s["objects"]} for k, s in scenes.items()}
    shape_of_color = {k: {o["color"]: o["shape"] for o in s["objects"]} for k, s in scenes.items()}
    pat = scene_patterns(items, shape_of_color)

    H = [r for r in items if r["condition"] == "H"]
    for r in H:
        sid = r["scene_id"]
        pa, pb = (pos_of_shape[sid][s] for s in r["hypothesis_shapes"])
        post = dict(color_at[sid])
        post[pa], post[pb] = color_at[sid][pb], color_at[sid][pa]
        q = r["query_position_or_object"]
        r["_pair"] = PAIRS[frozenset((pa, pb))]
        r["_pair_pos"] = (pa, pb)
        r["_post"] = post
        r["_src"] = pb if q == pa else pa if q == pb else q
        r["_pat"] = pat.get((sid, r["operation_id"]), "unaffected")

    # ── 프로브 정의: (이름, 토큰 위치, rows, 라벨 함수, 클래스 수, unit 패턴 함수) ──
    units = {}
    for r in H:
        units.setdefault((r["scene_id"], r["operation_id"]), r)
    unit_rows = list(units.values())
    probes = [("pair_pos", "hyp_end", unit_rows, lambda r: r["_pair"], 3)]
    for p in POS:
        sub = [r for r in unit_rows if p in r["_pair_pos"]]
        probes.append((f"orig_color_{p}", "hyp_end", sub, lambda r, p=p: cidx[color_at[r["scene_id"]][p]], 6))
        probes.append((f"post_color_{p}", "hyp_end", sub, lambda r, p=p: cidx[r["_post"][p]], 6))
    ch = [r for r in H if r["answer_changes"]]
    for tok in ("pos_word", "last"):
        probes.append(("query_pos", tok, H, lambda r: POS.index(r["query_position_or_object"]), 3))
        probes.append(("src_pos", tok, ch, lambda r: POS.index(r["_src"]), 3))
        probes.append(("answer_y1", tok, ch, lambda r: cidx[r["hypothetical_answer"]], 6))
        probes.append(("answer_y0", tok, ch, lambda r: cidx[r["observed_answer"]], 6))

    # 위치별로 필요한 행만 메모리에 올림
    need = defaultdict(set)
    for name, tok, rows, _, _ in probes:
        need[tok].update(r["u"] for r in rows)
    cache = {}
    for tok, us in need.items():
        us = sorted(us)
        assert hmask[us, P[tok]].all(), f"{tok} 위치 hidden이 없는 입력이 있음"
        cache[tok] = (np.asarray(hidden[us, P[tok]], dtype=np.float32), {u: i for i, u in enumerate(us)})
        print(f"[load] {tok}: {len(us)} × {L1} × {D}", flush=True)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pat_names = ("full", "none", "second_only", "first_only")
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["probe", "token", "layer", "n", "n_classes", "acc", "majority", "control_acc"] +
                   [f"acc_{g}" for g in pat_names] + [f"n_{g}" for g in pat_names])
        for name, tok, rows, lab, ncls in probes:
            arr, idx = cache[tok]
            ri = np.array([idx[r["u"]] for r in rows])
            y = np.array([lab(r) for r in rows])
            groups = [r["family_id"] for r in rows]
            pats = np.array([r["_pat"] for r in rows])
            maj = np.bincount(y, minlength=ncls).max() / len(y)
            y_perm = np.random.default_rng(1).permutation(y)
            accs = {}
            for l in layers:
                X = arr[ri, l]
                pred = cv_probe(X, y, groups, ncls, a.l2, dev)
                acc = (pred == y).mean()
                accs[l] = acc
                ctrl = (cv_probe(X, y_perm, groups, ncls, a.l2, dev) == y_perm).mean()
                by = [((pred == y)[pats == g].mean() if (pats == g).any() else "") for g in pat_names]
                ns = [int((pats == g).sum()) for g in pat_names]
                w.writerow([name, tok, l, len(y), ncls, f"{acc:.4f}", f"{maj:.4f}", f"{ctrl:.4f}"] +
                           [f"{v:.4f}" if v != "" else "" for v in by] + ns)
                f.flush()
            print(f"[probe] {name:<18} @{tok:<8} n={len(y):<5} maj={maj:.2f}  acc: " +
                  " ".join(f"L{l}={accs[l]:.2f}" for l in (0, 8, 16, 20, 22, 24, 26, 28) if l in accs), flush=True)
    print(f"[out] {out}")


if __name__ == "__main__":
    main()
