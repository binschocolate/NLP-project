"""Activation patching (Qwen2.5-VL-7B): 질문 토큰이 '원본에서 읽을 객체(src)'를 가리키는가?

knockout 결론 (B: question transformation)을 '바꿔 넣기'로 확인한다.

설계
  같은 장면(이미지)·같은 질문 위치 q에서 교환 쌍만 다른 H 프롬프트 3개가 있다.
    q를 포함하는 쌍 2개 → src = 쌍의 다른 위치 / q를 포함하지 않는 쌍 1개 → src = q
  즉 세 프롬프트의 src가 left·middle·right로 모두 다르고, 이미지·질문 문장·토큰 길이는 같다.
  순서쌍 (X = clean, Y = source)마다 Y의 residual stream(층 l 출력)을 X의 같은 토큰 위치에 덮어쓴다.
  지표: c_X = X의 src 객체 색, c_Y = Y의 src 객체 색
    transfer = (Δ_patched − Δ_X) / (Δ_Y − Δ_X),  Δ = logit(c_Y) − logit(c_X)   (0 = 효과 없음, 1 = Y의 답으로 완전 전환)
    pred_Y   = 패치 후 예측이 c_Y 인 비율

덮어쓰는 토큰 집합
  hyp    가정 문장 토큰 ('Imagine' ~ 'unchanged.')  — 교환 정보의 원천 (X와 Y에서 다른 유일한 부분)
  qspan  질문 문장 토큰 ~ 마지막 토큰              — (B)라면 중간 층부터 src 포인터를 담음
  last   마지막 토큰만
예측 (B): hyp 패치는 질문 토큰이 가정 문장을 읽기 전(앞쪽 층)에서만 효과, 이후 사라짐.
          qspan 패치는 중간 층(~12–23)부터 효과 → 질문 토큰에 포인터가 있음.
          last 패치는 마지막 토큰이 포인터를 받은 뒤(후반)부터 효과.

사용: python act_patching.py --model-path M --lens-dir <job-220464> --pilot-dir <pilot-220358> --scenes S --out-dir O [--n-pairs 300]
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import time
from collections import defaultdict
from pathlib import Path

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
    ap.add_argument("--lens-dir", required=True)
    ap.add_argument("--pilot-dir", required=True)
    ap.add_argument("--scenes", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-pairs", type=int, default=300)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args()


def span_tokens(offsets, c0, c1):
    return [i for i, (s, e) in enumerate(offsets) if e > c0 and s < c1 and e > s]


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
    run_cfg = json.load(open(next(Path(a.pilot_dir).glob("artifacts/behavior/runs/*/run_config.json"))))
    ds_root = Path(a.pilot_dir) / "artifacts/datasets" / run_cfg["payload"]["dataset_id"]

    # (장면, 질문 위치)별 H 프롬프트 3개 → 순서쌍
    groups = defaultdict(list)
    for r in items:
        if r["condition"] != "H":
            continue
        sc = scenes[r["scene_id"]]
        pos_of = {o["shape"]: o["position"] for o in sc["objects"]}
        color_at = {o["position"]: o["color"] for o in sc["objects"]}
        pa, pb = (pos_of[s] for s in r["hypothesis_shapes"])
        q = r["query_position_or_object"]
        src = pb if q == pa else pa if q == pb else q
        r["_src"], r["_c"] = src, color_at[src]
        r["_correct"] = (r["parsed_answer"] == r["hypothetical_answer"])
        groups[(r["scene_id"], q)].append(r)
    pairs = []
    for key, rs in groups.items():
        assert len({x["_src"] for x in rs}) == 3, key
        for x in rs:
            for y in rs:
                if x is not y:
                    pairs.append((x, y))
    rng = random.Random(a.seed)
    rng.shuffle(pairs)
    pairs = pairs[:a.n_pairs]
    print(f"[data] {len(groups)} (scene, q) groups → {len(pairs)} ordered pairs", flush=True)

    proc_cfg, _ = processor_kwargs(run_cfg)
    processor = AutoProcessor.from_pretrained(a.model_path, local_files_only=True, **proc_cfg)
    tok = processor.tokenizer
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
    cid = dict(zip(COLORS, color_token_ids(tok, COLORS, observed)))

    # ── hooks: (1) 캡처 (2) 패치 ──
    state = {"mode": None, "cap": None, "plan": None}

    def make_hook(li):
        def hook(mod, args, output):
            h = output[0] if isinstance(output, tuple) else output
            if state["mode"] == "capture":
                state["cap"][li] = h[0].detach().clone()                    # [T, D]
            elif state["mode"] == "patch":
                for bi, (pl, toks, src_h) in enumerate(state["plan"]):
                    if pl == li:
                        h[bi, toks] = src_h[li][toks].to(h.dtype)
            return output
        return hook
    handles = [layers[i].register_forward_hook(make_hook(i)) for i in range(NL)]

    def encode(r):
        inp = inputs[r["u"]]
        with Image.open(ds_root / inp["image_path"]) as im:
            img = im.convert("RGB")
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": inp["prompt_text"]}]}]
        text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        enc = processor(text=[text], images=[img], return_tensors="pt")
        ids = enc["input_ids"][0]
        n_img = int((ids == img_tok).sum())
        expanded = text.replace("<|image_pad|>", "<|image_pad|>" * n_img)
        tenc = tok(expanded, return_offsets_mapping=True, add_special_tokens=False)
        assert tenc["input_ids"] == ids.tolist()
        offs, base, p = tenc["offset_mapping"], expanded.find(inp["prompt_text"]), inp["prompt_text"]
        he = p.find("unchanged.") + len("unchanged.")
        T = ids.shape[0]
        hyp = span_tokens(offs, base, base + he)
        qstart = min(i for i, (s, e) in enumerate(offs) if s >= base + he + 1 and e > s)
        sets = {"hyp": hyp, "qspan": list(range(qstart, T)), "last": [T - 1]}
        return enc, ids, sets

    fields = ["pair", "scene_id", "query_pos", "x_op", "y_op", "x_src", "y_src", "c_x", "c_y", "x_correct",
              "y_correct", "patch_set", "layer", "delta", "transfer", "pred", "pred_is_cy", "pred_is_cx"]
    fcsv = open(out / "patching.csv", "w", newline="")
    w = csv.writer(fcsv)
    w.writerow(fields)
    t0 = time.time()
    n_skip = 0
    with torch.inference_mode():
        for k, (x, y) in enumerate(pairs):
            ex, idx, sx = encode(x)
            ey, idy, sy = encode(y)
            if idx.shape != idy.shape or sx["qspan"] != sy["qspan"] or len(sx["hyp"]) != len(sy["hyp"]) \
                    or not torch.equal(ex["pixel_values"], ey["pixel_values"]):
                n_skip += 1
                continue
            # 캡처: Y의 층별 출력 / 기준: X, Y의 logits
            state["mode"], state["cap"] = "capture", {}
            ly = model(**ey.to(a.device), use_cache=False).logits[0, -1].float()
            cap_y = state["cap"]
            state["mode"] = None
            exd = ex.to(a.device)
            lx = model(**exd, use_cache=False).logits[0, -1].float()
            cx, cy = cid[x["_c"]], cid[y["_c"]]
            dX, dY = (lx[cy] - lx[cx]).item(), (ly[cy] - ly[cx]).item()
            variants = [(ps, l) for ps in ("hyp", "qspan", "last") for l in range(NL)]
            for b0 in range(0, len(variants), a.batch):
                chunk = variants[b0:b0 + a.batch]
                B = len(chunk)
                state["mode"] = "patch"
                state["plan"] = [(l, torch.tensor(sx[ps], device=a.device), cap_y) for ps, l in chunk]
                bat = {kk: (v.repeat(B, *([1] * (v.dim() - 1))) if kk != "pixel_values" else v.repeat(B, 1))
                       for kk, v in exd.items()}
                lg = model(**bat, use_cache=False).logits[:, -1].float()
                state["mode"] = None
                col_ids = torch.tensor([cid[c] for c in COLORS], device=a.device)
                for bi, (ps, l) in enumerate(chunk):
                    d = (lg[bi, cy] - lg[bi, cx]).item()
                    tr = (d - dX) / (dY - dX) if abs(dY - dX) > 1e-3 else float("nan")
                    pred = COLORS[int(lg[bi, col_ids].argmax())]
                    w.writerow([k, x["scene_id"], x["query_position_or_object"], x["operation_id"],
                                y["operation_id"], x["_src"], y["_src"], x["_c"], y["_c"], x["_correct"],
                                y["_correct"], ps, l, f"{d:.4f}", f"{tr:.4f}", pred, pred == y["_c"],
                                pred == x["_c"]])
            if k % 20 == 0 or k == len(pairs) - 1:
                fcsv.flush()
                print(f"[run] {k + 1}/{len(pairs)} {time.time() - t0:.0f}s skip={n_skip}", flush=True)
    fcsv.close()
    for h in handles:
        h.remove()
    meta = {"model_class": model_class_name(run_cfg), "n_pairs": len(pairs), "n_skipped": n_skip, "n_layers": NL, "elapsed_sec": round(time.time() - t0, 1),
            "versions": {"torch": torch.__version__, "transformers": transformers.__version__}}
    json.dump(meta, open(out / "patching_meta.json", "w"), indent=2)
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
