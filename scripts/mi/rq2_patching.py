"""RQ2 activation patching: H(가정 장면 질문) ↔ R(원래 장면 질문) — 참조 장면 선택은 어디서 정해지나?

H: "Imagine swapping ... unchanged.\nAfter the imagined swap, what color is the object at the <q> position?\nAnswer ..."
R: "Imagine swapping ... unchanged.\nIn the original image, before the imagined swap, what color is ...?\nAnswer ..."
  같은 이미지·같은 가정 문장·같은 질문 위치. 다른 것은 참조 문구(ref)뿐. H 정답 y1, R 정답 y0.

순서쌍 (X, Y) ∈ {(H, R), (R, H)}: Y의 층 l 출력을 X의 대응 토큰에 덮어쓴다.
  ref 문구 뒤 토큰은 두 프롬프트에서 같으므로 끝에서부터 정렬해 1:1 대응.
덮어쓰는 토큰 집합
  ref_end   참조 문구의 마지막 토큰 (',' — 'what' 직전)
  qrest     질문 본문 'what color ... position?'
  post_ref  참조 문구 뒤 전체 (qrest + 'Answer ...' 지시문 + 채팅 접미사, 마지막 토큰 포함)
  last      마지막 토큰
지표: Δ = logit(y1) − logit(y0),  transfer = (Δ_patched − Δ_X) / (Δ_Y − Δ_X)  (0 = 효과 없음, 1 = Y의 답으로 전환)
예측 (RQ1 결론 B와 일관): 참조 선택 = '어느 객체를 읽을지(src vs q)' 포인터 →
  중간 층에서 ref → 질문 토큰(qrest)으로 이동, 이후 last. 20층대 이후 qrest/post_ref 패치는 transfer≈1.

사용: python rq2_patching.py --model-path M --lens-dir L --pilot-dir P --out-dir O [--n-per-dir 200]
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import time
from collections import defaultdict
from pathlib import Path

from act_patching import COLORS, color_token_ids, load_jsonl, model_class_name, processor_kwargs, span_tokens


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--lens-dir", required=True)
    ap.add_argument("--pilot-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-per-dir", type=int, default=200)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args()


QMARK = "what color"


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
    run_cfg = json.load(open(next(Path(a.pilot_dir).glob("artifacts/behavior/runs/*/run_config.json"))))
    ds_root = Path(a.pilot_dir) / "artifacts/datasets" / run_cfg["payload"]["dataset_id"]

    # (장면, 연산, 질문 위치) → {H, R}, 답이 바뀌는 위치만
    units = defaultdict(dict)
    for r in items:
        if r["condition"] in ("H", "R") and r.get("answer_changes"):
            units[(r["scene_id"], r["operation_id"], r["query_position_or_object"])][r["condition"]] = r
    units = [u for u in units.values() if "H" in u and "R" in u]
    rng = random.Random(a.seed)
    rng.shuffle(units)
    pairs = [(u["H"], u["R"], "R->H") for u in units[:a.n_per_dir]] + \
            [(u["R"], u["H"], "H->R") for u in units[a.n_per_dir:2 * a.n_per_dir]]
    print(f"[data] {len(units)} H/R units → {len(pairs)} ordered pairs", flush=True)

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

    state = {"mode": None, "cap": None, "plan": None}

    def make_hook(li):
        def hook(mod, args, output):
            h = output[0] if isinstance(output, tuple) else output
            if state["mode"] == "capture":
                state["cap"][li] = h[0].detach().clone()
            elif state["mode"] == "patch":
                for bi, (pl, xi, yi, src_h) in enumerate(state["plan"]):
                    if pl == li:
                        h[bi, xi] = src_h[li][yi].to(h.dtype)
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
        pad = "<|image_pad|>"
        expanded = text.replace(pad, pad * n_img)
        tenc = tok(expanded, return_offsets_mapping=True, add_special_tokens=False)
        assert tenc["input_ids"] == ids.tolist()
        offs, base, p = tenc["offset_mapping"], expanded.find(inp["prompt_text"]), inp["prompt_text"]
        he = p.find("unchanged.") + len("unchanged.")
        qs = p.find(QMARK)
        qe = p.find("?", qs) + 1
        assert he > 0 and qs > he and qe > qs
        T = ids.shape[0]
        ref = span_tokens(offs, base + he + 1, base + qs)        # 참조 문구 (줄바꿈 다음 ~ 'what' 앞)
        qrest = span_tokens(offs, base + qs, base + qe)
        q0 = min(qrest)
        ref = [i for i in ref if i < q0]                         # ' what'처럼 공백이 붙은 토큰은 qrest 쪽
        assert ref, "참조 문구 토큰 없음"
        sets = {"ref_end": [max(ref)], "qrest": qrest, "post_ref": list(range(q0, T)), "last": [T - 1]}
        if not state.get("shown"):
            state["shown"] = True
            print("[tokens] ref:", repr(tok.decode(ids[ref])), "| ref_end:", repr(tok.decode(ids[[max(ref)]])),
                  "| qrest:", repr(tok.decode(ids[qrest])), "| last:", repr(tok.decode(ids[[T - 1]])), flush=True)
        return enc, ids, sets, T

    fields = ["pair", "direction", "scene_id", "op", "query_pos", "y0", "y1", "x_cond", "x_correct", "y_correct",
              "delta_x", "delta_y", "patch_set", "layer", "delta", "transfer", "pred", "pred_is_y0", "pred_is_y1"]
    fcsv = open(out / "rq2_patching.csv", "w", newline="")
    w = csv.writer(fcsv)
    w.writerow(fields)
    t0 = time.time()
    n_skip = 0
    SETS = ("ref_end", "qrest", "post_ref", "last")
    with torch.inference_mode():
        for k, (x, y, direction) in enumerate(pairs):
            ex, idx, sx, Tx = encode(x)
            ey, idy, sy, Ty = encode(y)
            # 참조 문구 뒤 토큰이 같고, 이미지가 같아야 함
            if not torch.equal(idx[min(sx["qrest"]):], idy[min(sy["qrest"]):]) \
                    or not torch.equal(ex["pixel_values"], ey["pixel_values"]):
                n_skip += 1
                continue
            shift = Ty - Tx
            state["mode"], state["cap"] = "capture", {}
            ly = model(**ey.to(a.device), use_cache=False).logits[0, -1].float()
            cap_y = state["cap"]
            state["mode"] = None
            exd = ex.to(a.device)
            lx = model(**exd, use_cache=False).logits[0, -1].float()
            c0, c1 = cid[x["observed_answer"]], cid[x["hypothetical_answer"]]
            dX, dY = (lx[c1] - lx[c0]).item(), (ly[c1] - ly[c0]).item()
            variants = [(ps, l) for ps in SETS for l in range(NL)]
            col_ids = torch.tensor([cid[c] for c in COLORS], device=a.device)
            for b0 in range(0, len(variants), a.batch):
                chunk = variants[b0:b0 + a.batch]
                B = len(chunk)
                plan = []
                for ps, l in chunk:
                    xi = sx[ps] if ps != "ref_end" else sx["ref_end"]
                    yi = [i + shift for i in xi] if ps != "ref_end" else sy["ref_end"]
                    plan.append((l, torch.tensor(xi, device=a.device), torch.tensor(yi, device=a.device), cap_y))
                state["mode"], state["plan"] = "patch", plan
                bat = {kk: (v.repeat(B, *([1] * (v.dim() - 1))) if kk != "pixel_values" else v.repeat(B, 1))
                       for kk, v in exd.items()}
                lg = model(**bat, use_cache=False).logits[:, -1].float()
                state["mode"] = None
                for bi, (ps, l) in enumerate(chunk):
                    d = (lg[bi, c1] - lg[bi, c0]).item()
                    tr = (d - dX) / (dY - dX) if abs(dY - dX) > 1e-3 else float("nan")
                    pred = COLORS[int(lg[bi, col_ids].argmax())]
                    w.writerow([k, direction, x["scene_id"], x["operation_id"], x["query_position_or_object"],
                                x["observed_answer"], x["hypothetical_answer"], x["condition"], x["is_correct"],
                                y["is_correct"], f"{dX:.4f}", f"{dY:.4f}", ps, l, f"{d:.4f}", f"{tr:.4f}", pred,
                                pred == x["observed_answer"], pred == x["hypothetical_answer"]])
            if k % 20 == 0 or k == len(pairs) - 1:
                fcsv.flush()
                print(f"[run] {k + 1}/{len(pairs)} {time.time() - t0:.0f}s skip={n_skip}", flush=True)
    fcsv.close()
    for h in handles:
        h.remove()
    meta = {"model_class": model_class_name(run_cfg), "n_pairs": len(pairs), "n_skipped": n_skip, "n_layers": NL,
            "sets": SETS, "elapsed_sec": round(time.time() - t0, 1),
            "versions": {"torch": torch.__version__, "transformers": transformers.__version__}}
    json.dump(meta, open(out / "rq2_meta.json", "w"), indent=2)
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
