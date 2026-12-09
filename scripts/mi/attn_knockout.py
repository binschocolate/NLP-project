"""Attention knockout (Qwen2.5-VL-7B): 마지막 토큰은 답 색을 어디서 읽어오나?

RQ1 가설
  (A) modified-scene: 가정 문장을 처리하면서 텍스트 쪽에 교환 후 장면을 만들어 두고, 답은 거기서 읽는다
      → 질문 구간(또는 마지막 토큰)이 '가정 문장' 토큰을 못 보게 막으면 y1이 무너진다
  (B) question transformation: 질문 시점에 '원본에서 읽을 위치'(src)를 계산해 이미지에서 직접 읽는다
      → 질문 구간이 이미지의 src 객체 영역을 못 보게 막으면 y1이 무너진다
         (질문 위치 영역 = y0 객체를 막으면 오히려 y1 쪽으로 기울 수 있음)

방법 (Geva et al. 2023식 attention knockout)
  층 창 [s, s+W) 에서, 지정한 query 토큰들이 지정한 key 토큰들에 주는 attention을 0으로 만든다
  (각 언어모델 layer의 self_attn에 forward_pre_hook으로 4D bool mask 주입, 다른 경로는 그대로).
  지표: Δ = logit(y1) − logit(y0) (마지막 토큰, 대문자 색 토큰), 6색 softmax의 p(y1), p(y0), 예측 색.

query 구간
  last   마지막 토큰 하나
  qspan  질문 문장 시작('After'/'In'/'What') ~ 마지막 토큰 (질문 토큰을 거쳐 우회하는 경로까지 차단)
key 집합
  img_src    이미지에서 src 위치 객체 영역 (교환 후 질문 위치로 오는 객체의 원래 자리)
  img_q      이미지에서 질문 위치 영역 (원래 답 y0 객체)
  img_other  나머지 한 객체 영역
  img_all    이미지 토큰 전체
  hyp        가정 문장 토큰 전체 ('Imagine' ~ 'unchanged.')
조건
  H  (가정 교환)          변경 위치 문항, 장면 패턴별 층화 표본
  V  (실제 교환 이미지)    대조: 답은 이미지의 질문 위치에서 읽어야 함 (img_q가 정답 객체)
  R  (원래 장면 질문)      대조: 답 y0은 이미지의 질문 위치 (img_q)

검증: 차단 없는 hook 경로(모든 층 명시적 causal mask)의 색 logit ≈ 일반 forward (bf16 오차 < 1.0, 예측 색 동일),
      일반 forward 예측 == behavior 첫 토큰. 효과는 같은 배치 경로의 기준선(variant none)과 비교.

사용: python attn_knockout.py --model-path M --lens-dir <job-220464> --pilot-dir <pilot-220358> --scenes S --out-dir O [--per-group 60] [--limit-items N]
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

POS = ("left", "middle", "right")
COLORS = ("red", "green", "blue", "yellow", "purple", "orange")


def model_class_name(run_cfg):
    b = run_cfg["payload"]["model"]["backend"]
    return {"qwen2_5_vl": "Qwen2_5_VLForConditionalGeneration", "qwen3_vl": "Qwen3VLForConditionalGeneration"}[b]


def processor_kwargs(run_cfg):
    kw = dict(run_cfg["payload"]["model"].get("processor") or {})
    expected = kw.pop("expected_image_grid", None)
    kw.pop("resolution_policy", None)
    return kw, expected


def color_token_ids(tok, colors, observed):
    """행동 실험의 첫 토큰(observed: color → {token id})과 맞는 단일 토큰 형태를 고른다 (Qwen2.5 'Red', Qwen3 'red')."""
    ids = []
    for c in colors:
        cands = []
        for form in (c, c.capitalize(), " " + c, " " + c.capitalize()):
            t = tok.encode(form, add_special_tokens=False)
            if len(t) == 1:
                cands.append(t[0])
        obs = observed.get(c, set())
        hit = [t for t in cands if t in obs]
        assert hit or not obs, f"색 {c}: 후보 {cands} 중 관측 토큰 {obs} 없음"
        ids.append(hit[0] if hit else cands[0])
    return ids


def load_jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--lens-dir", required=True, help="logit_lens 결과 폴더 (items.jsonl, inputs.jsonl)")
    ap.add_argument("--pilot-dir", required=True, help="pilot 압축 해제 폴더 (이미지)")
    ap.add_argument("--scenes", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--per-group", type=int, default=60, help="H 패턴 그룹·V·R별 표본 수")
    ap.add_argument("--window", type=int, default=5)
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--limit-items", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=0)
    modes = ap.add_mutually_exclusive_group()
    modes.add_argument("--report-cohort", action="store_true", help="Use the complete O and changed H/R/V cohorts, with last-token image masks.")
    modes.add_argument("--failure-recovery", action="store_true", help="Test q, src and matched joint masks on original-color H errors.")
    args = ap.parse_args()
    if args.failure_recovery and args.batch < 6:
        ap.error("Failure recovery compares all six conditions in one forward batch.")
    return args


def token_at(offsets, c):
    for i, (s, e) in enumerate(offsets):
        if s <= c < e:
            return i
    raise ValueError(c)


def span_tokens(offsets, c0, c1):
    """char [c0, c1) 와 겹치는 토큰 index."""
    return [i for i, (s, e) in enumerate(offsets) if e > c0 and s < c1 and e > s]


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
    return pat, arrive


def select_items(items, scenes, per_group, seed):
    shape_of_color = {k: {o["color"]: o["shape"] for o in s["objects"]} for k, s in scenes.items()}
    pat, arrive = scene_patterns(items, shape_of_color)
    rng = random.Random(seed)
    groups = defaultdict(list)
    for r in items:
        if not r.get("answer_changes"):
            continue
        if r["condition"] == "H":
            p = pat[(r["scene_id"], r["operation_id"])]
            g = f"H_{p}" + (f"_{arrive[r['sample_id']]}" if p in ("second_only", "first_only") else "")
        elif r["condition"] in ("V", "R"):
            g = r["condition"]
        else:
            continue
        groups[g].append(r)
    sel = []
    for g in ("H_full", "H_none", "H_second_only_second", "H_second_only_first",
              "H_first_only_first", "H_first_only_second", "V", "R"):
        rs = sorted(groups.get(g, []), key=lambda r: r["sample_id"])
        rng.shuffle(rs)
        for r in rs[:per_group]:
            r["_group"] = g
            sel.append(r)
    return sel


def report_items(items, limit):
    groups = defaultdict(list)
    for row in items:
        condition = row["condition"]
        if condition == "O" or (condition in ("H", "R", "V") and row["answer_changes"]):
            groups[condition].append(dict(row, _group=condition))
    expected = dict(O=360, H=720, R=720, V=720)
    if {condition: len(rows) for condition, rows in groups.items()} != expected:
        raise ValueError("Unexpected counts for the full behavior cohort.")
    return [row for condition in expected for row in groups[condition][:limit or None]]


def failure_items(items, limit):
    def key(row):
        return row["scene_id"], row["operation_id"], row["query_position_or_object"]

    controls = {
        condition: {key(row) for row in items if row["condition"] == condition and row["is_correct"]}
        for condition in ("R", "V")
    }
    eligible = controls["R"] & controls["V"]
    cases = [dict(row, _group="H_original_color") for row in items
             if row["condition"] == "H" and row["answer_changes"] and row["parse_status"] == "valid"
             and row["parsed_answer"] == row["observed_answer"] and key(row) in eligible]
    if not cases:
        raise ValueError("No original-color H errors with correct R and V controls.")
    return sorted(cases, key=lambda row: row["sample_id"])[:limit or None]


def failure_masks(q_tokens, src_tokens, background_tokens, seed):
    candidates = tuple(map(set, (q_tokens, src_tokens, background_tokens)))
    if any(not tokens for tokens in candidates) or any(
        left & right for i, left in enumerate(candidates) for right in candidates[i + 1:]
    ):
        raise ValueError("q, src and background must be nonempty disjoint image regions.")
    size = min(map(len, candidates))
    rng = random.Random(seed)
    q, src, background = [sorted(rng.sample(sorted(tokens), size)) for tokens in candidates]
    return {"img_q": q, "img_src": src, "img_background": background,
            "img_q_src": sorted(q + src), "img_q_background": sorted(q + background)}


def recovery_summary(path, seed):
    from collections import Counter

    samples = defaultdict(dict)
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            samples[row["sample_id"]][row["key_set"]] = row
    conditions = ("none", "img_q", "img_src", "img_background", "img_q_src", "img_q_background")
    contrasts = (("img_q", "none"), ("img_q", "img_q_src"),
                 ("img_q", "img_q_background"), ("img_q_background", "img_q_src"))
    summary = {"selected": len(samples)}
    for metric in ("greedy_first", "pred"):
        rates = defaultdict(Counter)
        paired = defaultdict(lambda: [0, 0, 0, 0, 0])
        recovered = Counter()
        for group in samples.values():
            if set(group) != set(conditions):
                raise ValueError("Each recovery item must have all six masks.")
            baseline = group["none"]
            if baseline["baseline_matches_pilot"] != "True" or baseline[metric] != baseline["y0"]:
                continue
            correct = {key: row[metric] == row["y1"] for key, row in group.items()}
            for key, row in group.items():
                label = "correct" if correct[key] else "original" if row[metric] == row["y0"] else "other"
                rates[key][label] += 1
            totals = paired[baseline["family_id"]]
            totals[0] += 1
            for i, (left, right) in enumerate(contrasts, 1):
                totals[i] += int(correct[left]) - int(correct[right])
            if correct["img_q"]:
                recovered["n"] += 1
                for key in ("img_q_src", "img_q_background"):
                    recovered[f"lost_after_{key}"] += not correct[key]
        results = dict(n=sum(v[0] for v in paired.values()), n_family=len(paired),
                       counts=dict(rates), q_recovered=dict(recovered), contrasts={})
        if paired:
            counts = np.asarray(list(paired.values()))
            totals = counts.sum(axis=0)
            rng = np.random.default_rng(seed)
            boot = counts[rng.integers(len(counts), size=(5000, len(counts)))].sum(axis=1)
            for i, (left, right) in enumerate(contrasts, 1):
                results["contrasts"][f"{left}_minus_{right}"] = {
                    "difference": float(totals[i] / totals[0]),
                    "family_bootstrap_95_ci": np.quantile(boot[:, i] / boot[:, 0], [.025, .975]).tolist()
                    if len(counts) >= 5 else None,
                }
        summary[metric] = results
    return summary


def main():
    a = parse_args()
    import torch
    import transformers
    from PIL import Image
    from transformers import AutoProcessor

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ld = Path(a.lens_dir)
    items = load_jsonl(ld / "items.jsonl")
    inputs = {r["u"]: r for r in load_jsonl(ld / "inputs.jsonl")}
    scenes = {s["scene_id"]: s for s in load_jsonl(a.scenes)}
    run_id = json.loads((ld / "meta.json").read_text())["run_id"]
    run_path = Path(a.pilot_dir) / "artifacts/behavior/runs" / run_id / "run_config.json"
    run_cfg = json.loads(run_path.read_text())
    ds_root = Path(a.pilot_dir) / "artifacts/datasets" / run_cfg["payload"]["dataset_id"]
    if a.report_cohort:
        sel = report_items(items, a.limit_items)
    elif a.failure_recovery:
        sel = failure_items(items, a.limit_items)
    else:
        sel = select_items(items, scenes, a.per_group, a.seed)
        if a.limit_items:
            sel = sel[:a.limit_items]
    print(f"[data] {len(sel)} items: " +
          str({g: sum(r['_group'] == g for r in sel) for g in dict.fromkeys(r['_group'] for r in sel)}), flush=True)

    proc_cfg, _ = processor_kwargs(run_cfg)
    processor = AutoProcessor.from_pretrained(a.model_path, local_files_only=True, **proc_cfg)
    tok = processor.tokenizer
    ip = processor.image_processor
    merge, merged_px = int(ip.merge_size), int(ip.patch_size) * int(ip.merge_size)
    model = getattr(transformers, model_class_name(run_cfg)).from_pretrained(
        a.model_path, local_files_only=True, attn_implementation="sdpa", dtype=torch.bfloat16).to(a.device)
    model.eval()
    lm = getattr(model.model, "language_model", model.model)
    layers = lm.layers
    NL = len(layers)
    img_tok = model.config.image_token_id
    observed = defaultdict(set)
    for r in items:
        if r.get("parse_status") == "valid":
            observed[r["parsed_answer"]].add(r["first_token"])
    cids = color_token_ids(tok, COLORS, observed)
    cid_t = torch.tensor(cids, device=a.device)
    ci = {c: i for i, c in enumerate(COLORS)}

    # ── hook: 층별 4D bool mask (True = attend) ──
    state = {"masks": None}

    def make_hook(li):
        def hook(mod, args, kwargs):
            m = state["masks"]
            if m is None or m[li] is None:
                return None
            kwargs["attention_mask"] = m[li]
            return args, kwargs
        return hook
    handles = [layers[i].self_attn.register_forward_pre_hook(make_hook(i), with_kwargs=True) for i in range(NL)]

    windows = [(s, min(s + a.window, NL)) for s in range(0, NL - a.window + 1, a.stride)]
    if windows[-1][1] != NL:
        windows.append((NL - a.window, NL))
    windows.append((0, NL))
    if a.failure_recovery:
        windows = [(0, NL)]
    print(f"[windows] {windows}", flush=True)

    fields = ["sample_id", "condition", "group", "scene_id", "operation_id", "query_pos", "y0", "y1",
              "query_span", "key_set", "win_start", "win_end", "n_keys", "delta", "p_y1", "p_y0", "pred"]
    report_greedy = a.report_cohort or a.failure_recovery
    if report_greedy:
        fields += ["gold", "greedy_first", "greedy_first_correct", "baseline_matches_pilot"]
    if a.failure_recovery:
        fields.append("family_id")
    fcsv = open(out / "knockout.csv", "w", newline="")
    w = csv.writer(fcsv)
    w.writerow(fields)
    n_mismatch, max_hook_diff, n_base_flip = 0, 0.0, 0
    t0 = time.time()

    with torch.inference_mode():
        for k, r in enumerate(sel):
            inp = inputs[r["u"]]
            prompt = inp["prompt_text"]
            with Image.open(ds_root / inp["image_path"]) as im:
                img = im.convert("RGB")
            msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
            text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            enc = processor(text=[text], images=[img], return_tensors="pt")
            ids = enc["input_ids"][0]
            T = ids.shape[0]
            n_img = int((ids == img_tok).sum())
            expanded = text.replace("<|image_pad|>", "<|image_pad|>" * n_img)
            tenc = tok(expanded, return_offsets_mapping=True, add_special_tokens=False)
            assert tenc["input_ids"] == ids.tolist(), "재토큰화 불일치"
            offs = tenc["offset_mapping"]
            base = expanded.find(prompt)

            # 토큰 집합
            img_idx = (ids == img_tok).nonzero().flatten().tolist()
            grid = enc["image_grid_thw"][0].tolist()
            gw = grid[2] // merge
            scene = scenes[inp["image_scene_id"]]
            region = {}
            for ob in scene["objects"]:
                x0, y0, x1, y1 = ob["bbox"]
                region[ob["position"]] = [ti for kk, ti in enumerate(img_idx)
                                          if x0 <= (kk % gw + .5) * merged_px <= x1
                                          and y0 <= (kk // gw + .5) * merged_px <= y1]
            q = r["query_position_or_object"]
            if r["condition"] == "O":
                src = q
            elif r["condition"] == "V" and not a.report_cohort:
                src = q                                     # 교환된 이미지: 정답 객체가 질문 위치에 있음
            else:
                pos_of_shape = {o["shape"]: o["position"] for o in scenes[r["scene_id"]]["objects"]}
                pa, pb = (pos_of_shape[s] for s in r["hypothesis_shapes"])
                src = pb if q == pa else pa if q == pb else q
            other = [p for p in POS if p not in (q, src)]
            keys = {"img_src": region[src] if src != q else [], "img_q": region[q],
                    "img_other": sum((region[p] for p in other), []) if src != q else [],
                    "img_all": img_idx}
            he = prompt.find("unchanged.")
            if he >= 0:
                keys["hyp"] = span_tokens(offs, base, base + he + len("unchanged."))
                qs = base + he + len("unchanged.") + 1
            else:
                qs = base
            qspan = list(range(token_at(offs, qs), T))
            spans = {"last": [T - 1], "qspan": qspan}
            if a.report_cohort or a.failure_recovery:
                background = sorted(set(img_idx) - {token for values in region.values() for token in values})
            if a.failure_recovery:
                keys = failure_masks(keys["img_q"], keys["img_src"], background, f"{a.seed}:{r['sample_id']}")
                spans = {"last": [T - 1]}
            elif a.report_cohort:
                # Fix the mask size so differing patch grids and boxes do not change the comparison.
                masks = {"img_q": keys["img_q"], "img_src": keys["img_src"],
                         "img_other": keys["img_other"], "img_background": background}
                if r["condition"] == "O":
                    masks["img_other"] = region[other[0]]
                size = min(len(values) for values in masks.values() if values)
                rng = random.Random(f"{a.seed}:{r['sample_id']}")
                keys = {name: sorted(rng.sample(values, size)) for name, values in masks.items() if values}
                spans = {"last": [T - 1]}

            variants = [("none", "none", (0, 0), [])]
            for sp in spans:
                for ks, kidx in keys.items():
                    if not kidx:
                        continue
                    for wdw in windows:
                        variants.append((sp, ks, wdw, kidx))

            y0 = r["observed_answer"]
            y1 = r["hypothetical_answer"] or r["ground_truth"]
            y0i, y1i = ci[y0], ci[y1]
            ref = model(**enc.to(a.device), use_cache=False).logits[0, -1].float()     # hook 없는 forward
            causal = torch.ones(T, T, dtype=torch.bool, device=a.device).tril()
            res = []
            for b0 in range(0, len(variants), a.batch):
                chunk = variants[b0:b0 + a.batch]
                B = len(chunk)
                masks = [None] * NL
                for li in range(NL):     # 모든 층에 명시적 mask → 기준선과 차단 변형이 같은 커널로 계산됨
                    m = causal.expand(B, 1, T, T).clone()
                    for bi, (sp, ks, (s0, s1), kidx) in enumerate(chunk):
                        if s0 <= li < s1:
                            qi = torch.tensor(spans[sp], device=a.device)
                            kk = torch.tensor(kidx, device=a.device)
                            m[bi, 0, qi[:, None], kk[None, :]] = False
                    masks[li] = m
                state["masks"] = masks
                bat = {kk2: (v.repeat(B, *([1] * (v.dim() - 1))) if kk2 != "pixel_values" else v.repeat(B, 1))
                       for kk2, v in enc.items()}
                lg = model(**bat, use_cache=False).logits[:, -1].float()
                state["masks"] = None
                res.append(lg)
            lg = torch.cat(res)                                                        # [n_var, V]
            # 기준선(차단 없음, 명시적 causal mask) vs 일반 forward: bf16 커널 차이만 허용
            diff = (lg[0, cid_t] - ref[cid_t]).abs().max().item()
            max_hook_diff = max(max_hook_diff, diff)
            # Qwen3는 logit 크기가 커서 bf16 커널 차이가 1 단위를 넘기도 함. mask 구현 오류면 수~수십 단위로 벌어짐
            assert diff < 4.0, f"hook 경로 기준선이 일반 forward와 다름: color logit diff {diff}"
            if int(lg[0, cid_t].argmax()) != int(ref[cid_t].argmax()):
                n_base_flip += 1      # y0·y1 logit이 거의 같은 문항에서 bf16 커널 차이로 뒤집힘 (효과는 같은 경로 기준선 대비라 무관)
            if int(ref.argmax()) != r["first_token"]:
                n_mismatch += 1
            cl = lg[:, cid_t]
            p = cl.softmax(-1)
            delta = (cl[:, y1i] - cl[:, y0i]).cpu().numpy()
            py1, py0 = p[:, y1i].cpu().numpy(), p[:, y0i].cpu().numpy()
            pred = cl.argmax(-1).cpu().numpy()
            greedy = lg.argmax(-1).tolist() if report_greedy else None
            greedy_colors = dict(zip(cids, COLORS)) if report_greedy else None
            for vi, (sp, ks, (s0, s1), kidx) in enumerate(variants):
                row = [r["sample_id"], r["condition"], r["_group"], r["scene_id"], r["operation_id"], q,
                       y0, y1, sp, ks, s0, s1, len(kidx), f"{delta[vi]:.4f}",
                       f"{py1[vi]:.4f}", f"{py0[vi]:.4f}", COLORS[pred[vi]]]
                if report_greedy:
                    answer = greedy_colors.get(greedy[vi])
                    row += [r["ground_truth"], answer, answer == r["ground_truth"], greedy[0] == r["first_token"]]
                if a.failure_recovery:
                    row.append(r["family_id"])
                w.writerow(row)
            if k % 20 == 0 or k == len(sel) - 1:
                fcsv.flush()
                print(f"[run] {k + 1}/{len(sel)} {time.time() - t0:.0f}s  vars/item={len(variants)} "
                      f"hook_diff={max_hook_diff:.3g} mismatch={n_mismatch} base_flip={n_base_flip}", flush=True)
    fcsv.close()
    for h in handles:
        h.remove()
    meta = {"model_class": model_class_name(run_cfg), "n_items": len(sel), "windows": windows, "per_group": a.per_group, "n_layers": NL,
            "report_cohort": a.report_cohort,
            "max_hook_baseline_diff": max_hook_diff, "argmax_mismatch_vs_behavior": n_mismatch,
            "baseline_argmax_flip_bf16": n_base_flip,
            "elapsed_sec": round(time.time() - t0, 1),
            "versions": {"torch": torch.__version__, "transformers": transformers.__version__}}
    json.dump(meta, open(out / "knockout_meta.json", "w"), indent=2)
    if a.failure_recovery:
        summary = recovery_summary(out / "knockout.csv", a.seed)
        (out / "recovery_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
