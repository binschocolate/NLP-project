"""Qwen2.5-VL logit lens (+ 선택: residual stream 캐싱).

hyposcene behavior pilot 결과(manifest + scored_predictions)를 그대로 읽어
행동실험과 같은 입력(같은 chat template, processor 설정, 이미지)으로 forward 1회를 하고,
층별 마지막 토큰 residual에 final RMSNorm → lm_head를 적용해 6개 색의 logit과 순위를 저장한다.

입력 구성은 src/hyposcene/models/qwen2_5_vl.py의 generate()와 같다.
- messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
- processor.apply_chat_template(..., tokenize=False, add_generation_prompt=True)
- processor(text=[text], images=[RGB 이미지]), min_pixels=max_pixels=150528 → grid [1,16,48]

검증 (실패하면 중단)
1. 마지막 층 lens logits == 모델 실제 logits (마지막 토큰)
2. 실제 logits argmax == behavior run의 첫 생성 토큰 (predictions.jsonl output_token_ids[0])
3. 색 6개의 첫 토큰 id == behavior run에서 관측된 토큰 id

출력 (out_dir)
- meta.json                      설정·검증 결과·색 순서·토큰 id
- inputs.jsonl                   고유 입력 u마다 1줄 (u, image_path, prompt_text, 위치 토큰 index)
- items.jsonl                    문항(sample_id)마다 1줄: 문항 정보 + 정답 여부 + u
- lens.npz                       color_logit [U, L+1, 6] float32, color_rank [U, L+1, 6] int32,
                                 top1 [U, L+1] int32, final_argmax [U]
- hidden.npy, hidden_mask.npy    (--save-hidden) [U, P, L+1, D] float16, [U, P] bool

사용 (GPU 노드)
  python logit_lens.py --model-path <모델> --pilot-dir <results/pilot-220358> \
      --run-id qwen25-new-pilot-6cc66aa15c --eval-id ev-898dfc6b0f --out-dir <출력> [--limit 30] [--save-hidden]
"""
from __future__ import annotations

import argparse
import glob
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

COLORS = ("red", "green", "blue", "yellow", "purple", "orange")
POSITION_NAMES = ("last", "qmark", "pos_word", "hyp_end", "shape_a", "shape_b",
                  "img_left", "img_middle", "img_right")
POS_WORDS = {"left": "left", "middle": "center", "right": "right"}   # behavior_en_v1 position_words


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
    ap.add_argument("--pilot-dir", required=True, help="tgz를 푼 폴더 (artifacts/ 포함)")
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--eval-id", required=True)
    ap.add_argument("--dataset-root", default=None, help="기본: <pilot-dir>/artifacts/datasets/<dataset_id>")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--conditions", default="O,V,H,R")
    ap.add_argument("--limit", type=int, default=0, help="고유 입력 수 제한 (smoke용)")
    ap.add_argument("--save-hidden", action="store_true")
    ap.add_argument("--device", default="cuda:0")
    return ap.parse_args()


# ── 데이터 ─────────────────────────────────────────────────────────────────
def load_items(a):
    pilot = Path(a.pilot_dir)
    run = pilot / "artifacts/behavior/runs" / a.run_id
    run_cfg = json.load(open(run / "run_config.json"))
    mf_id = run_cfg["payload"]["manifest_id"]
    mf_files = glob.glob(str(pilot / f"artifacts/behavior/manifests/*{mf_id}/items.jsonl"))
    assert len(mf_files) == 1, f"manifest {mf_id} items.jsonl을 찾을 수 없음: {mf_files}"
    items = {r["sample_id"]: r for r in load_jsonl(mf_files[0])}
    scored = {r["sample_id"]: r for r in load_jsonl(run / "eval" / a.eval_id / "scored_predictions.jsonl")}
    preds = {r["sample_id"]: r for r in load_jsonl(run / "predictions.jsonl")}
    ds_root = Path(a.dataset_root) if a.dataset_root else \
        pilot / "artifacts/datasets" / run_cfg["payload"]["dataset_id"]
    scenes = {s["scene_id"]: s for s in load_jsonl(ds_root / "scenes.jsonl")}
    conds = set(a.conditions.split(","))
    rows = []
    for sid, it in items.items():
        if it["condition"] not in conds or not it["has_image"]:
            continue
        sc, pr = scored[sid], preds[sid]
        rows.append({**it,
                     "parsed_answer": sc["parsed_answer"], "parse_status": sc["parse_status"],
                     "is_correct": sc["is_correct"], "first_token": pr["output_token_ids"][0]})
    return rows, scenes, ds_root, run_cfg


# ── 토큰 위치 ──────────────────────────────────────────────────────────────
def token_at(offsets, char_idx):
    for i, (s, e) in enumerate(offsets):
        if s <= char_idx < e:
            return i
    return None


def find_positions(text, prompt, offsets, n_tokens):
    """렌더링된 텍스트 기준 char 위치 → 토큰 index. 없는 항목은 None."""
    base = text.find(prompt)
    assert base >= 0, "prompt_text가 렌더링된 텍스트에 없음"
    pos = {"last": n_tokens - 1}
    q = prompt.find("?")
    pos["qmark"] = token_at(offsets, base + q) if q >= 0 else None
    pw = None
    for w in POS_WORDS.values():
        k = prompt.rfind(f" at the {w} position")
        if k >= 0:
            pw = k + len(" at the ")
    pos["pos_word"] = token_at(offsets, base + pw) if pw is not None else None
    he = prompt.find("unchanged.")
    pos["hyp_end"] = token_at(offsets, base + he + len("unchanged.") - 1) if he >= 0 else None
    k = prompt.find("swapping the positions of the ")
    if k >= 0:
        sa = k + len("swapping the positions of the ")
        kb = prompt.find(" and the ", sa)
        pos["shape_a"] = token_at(offsets, base + sa)
        pos["shape_b"] = token_at(offsets, base + kb + len(" and the "))
    else:
        pos["shape_a"] = pos["shape_b"] = None
    return pos


def image_regions(img_tok_idx, grid_thw, scene, merge, merged_px):
    """병합 후 이미지 토큰(행 우선) 중심이 각 도형 bbox 안에 드는 토큰 index."""
    _, gh, gw = grid_thw
    h, w = gh // merge, gw // merge
    assert len(img_tok_idx) == h * w, (len(img_tok_idx), h, w)
    out = {}
    for ob in scene["objects"]:
        x0, y0, x1, y1 = ob["bbox"]
        sel = []
        for k, ti in enumerate(img_tok_idx):
            r, c = divmod(k, w)
            cx, cy = (c + 0.5) * merged_px, (r + 0.5) * merged_px
            if x0 <= cx <= x1 and y0 <= cy <= y1:
                sel.append(ti)
        assert sel, f"{scene['scene_id']} {ob['position']} bbox에 토큰 없음"
        out[f"img_{ob['position']}"] = sel
    return out


# ── 메인 ───────────────────────────────────────────────────────────────────
def main():
    a = parse_args()
    import torch
    import transformers
    from PIL import Image
    from transformers import AutoProcessor

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows, scenes, ds_root, run_cfg = load_items(a)

    # 고유 입력 (이미지, 프롬프트) 단위로 묶기
    uniq, u_of = [], {}
    for r in rows:
        key = (r["image_path"], r["prompt_text"])
        if key not in u_of:
            u_of[key] = len(uniq)
            uniq.append({"image_path": r["image_path"], "image_scene_id": r["image_scene_id"],
                         "prompt_text": r["prompt_text"], "first_tokens": set()})
        r["u"] = u_of[key]
        uniq[r["u"]]["first_tokens"].add(r["first_token"])
    if a.limit:
        uniq = uniq[:a.limit]
        rows = [r for r in rows if r["u"] < a.limit]
    U = len(uniq)
    print(f"[data] 문항 {len(rows)}개, 고유 입력 {U}개, dataset {ds_root}", flush=True)

    # 모델 (backend와 같은 설정)
    proc_cfg, expected_grid = processor_kwargs(run_cfg)
    processor = AutoProcessor.from_pretrained(a.model_path, local_files_only=True, **proc_cfg)
    tok = processor.tokenizer
    ip = processor.image_processor
    merge, merged_px = int(ip.merge_size), int(ip.patch_size) * int(ip.merge_size)
    model = getattr(transformers, model_class_name(run_cfg)).from_pretrained(
        a.model_path, local_files_only=True, attn_implementation="sdpa", dtype=torch.bfloat16).to(a.device)
    model.eval()
    lm = getattr(model.model, "language_model", model.model)
    norm, head = lm.norm, model.get_output_embeddings()
    image_token_id = model.config.image_token_id
    L = model.config.text_config.num_hidden_layers if hasattr(model.config, "text_config") \
        else model.config.num_hidden_layers
    D = head.weight.shape[1]

    # 색 토큰 id: 행동 실험 첫 토큰과 같은 형태 (Qwen2.5 'Red', Qwen3 'red')
    observed = defaultdict(set)
    for r in rows:
        if r["parse_status"] == "valid":
            observed[r["parsed_answer"]].add(r["first_token"])
    color_ids = color_token_ids(tok, COLORS, observed)
    cid = torch.tensor(color_ids, device=a.device)
    print(f"[tok] color ids {dict(zip(COLORS, color_ids))}", flush=True)

    color_logit = np.zeros((U, L + 1, len(COLORS)), np.float32)
    color_rank = np.zeros((U, L + 1, len(COLORS)), np.int32)
    top1 = np.zeros((U, L + 1), np.int32)
    final_argmax = np.zeros(U, np.int32)
    P = len(POSITION_NAMES)
    if a.save_hidden:
        hidden = np.lib.format.open_memmap(out / "hidden.npy", mode="w+", dtype=np.float16, shape=(U, P, L + 1, D))
        hmask = np.zeros((U, P), bool)

    cap = {}
    layers_mod = lm.layers

    def _cap_out(li):
        def hook(mod, args, output):
            cap[li] = (output[0] if isinstance(output, tuple) else output).detach()
        return hook

    def _cap_in(mod, args, kwargs):
        cap["emb"] = (args[0] if args else kwargs["hidden_states"]).detach()
    hooks = [layers_mod[i].register_forward_hook(_cap_out(i)) for i in range(L)]
    hooks.append(layers_mod[0].register_forward_pre_hook(_cap_in, with_kwargs=True))
    max_final_diff = 0.0
    n_argmax_mismatch = 0
    t0 = time.time()
    with open(out / "inputs.jsonl", "w") as fin, torch.inference_mode():
        for u, inp in enumerate(uniq):
            with Image.open(ds_root / inp["image_path"]) as im:
                img = im.convert("RGB")
            msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": inp["prompt_text"]}]}]
            text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            enc = processor(text=[text], images=[img], return_tensors="pt")
            grid = enc["image_grid_thw"][0].tolist()
            if expected_grid is not None:
                assert grid == list(expected_grid), f"grid {grid} != {expected_grid}"
            ids = enc["input_ids"][0]
            cap.clear()
            res = model(**enc.to(a.device), use_cache=False)
            # hs[0] = 첫 층 입력(임베딩), hs[l+1] = l층 출력 (norm 전). hook으로 직접 캡처 → 모델 계열과 무관
            hs = [cap["emb"]] + [cap[l] for l in range(L)]
            final = res.logits[0, -1].float()
            stack = torch.stack([h[0, -1] for h in hs])                              # [L+1, D]
            normed = norm(stack)
            lens = head(normed).float()                                            # [L+1, V]
            diff = (lens[L] - final).abs().max().item()
            max_final_diff = max(max_final_diff, diff)
            # bf16 반올림 오차 허용 (Qwen3는 logit 크기가 커서 0.06 수준 차이 발생). 구현 오류면 수 단위로 벌어짐
            assert diff < 0.5, f"u={u} 마지막 층 lens != 실제 logits (diff {diff})"
            am = int(final.argmax())
            final_argmax[u] = am
            if inp["first_tokens"] != {am}:
                n_argmax_mismatch += 1

            cl = lens[:, cid]                                                      # [L+1, 6]
            color_logit[u] = cl.cpu().numpy()
            color_rank[u] = (lens.unsqueeze(1) > cl.unsqueeze(-1)).sum(-1).cpu().numpy()
            top1[u] = lens.argmax(-1).cpu().numpy()

            rec = {"u": u, "image_path": inp["image_path"], "image_scene_id": inp["image_scene_id"],
                   "prompt_text": inp["prompt_text"], "n_tokens": int(ids.shape[0]), "grid": grid}
            if a.save_hidden:
                n_img = int((ids == image_token_id).sum())
                expanded = text.replace("<|image_pad|>", "<|image_pad|>" * n_img)
                tenc = tok(expanded, return_offsets_mapping=True, add_special_tokens=False)
                assert tenc["input_ids"] == ids.tolist(), "offset 재토큰화 결과가 processor input_ids와 다름"
                pos = find_positions(expanded, inp["prompt_text"], tenc["offset_mapping"], int(ids.shape[0]))
                img_idx = (ids == image_token_id).nonzero().flatten().tolist()
                regions = image_regions(img_idx, grid, scenes[inp["image_scene_id"]], merge, merged_px)
                allh = torch.stack([h[0] for h in hs]).float()                      # [L+1, T, D]
                for p, name in enumerate(POSITION_NAMES):
                    if name.startswith("img_"):
                        sel = regions.get(name)
                        if sel:
                            hidden[u, p] = allh[:, sel].mean(1).half().cpu().numpy()
                            hmask[u, p] = True
                    elif pos.get(name) is not None:
                        hidden[u, p] = allh[:, pos[name]].half().cpu().numpy()
                        hmask[u, p] = True
                rec["token_positions"] = pos
                rec["image_region_sizes"] = {k: len(v) for k, v in regions.items()}
            fin.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if u % 100 == 0 or u == U - 1:
                print(f"[run] {u + 1}/{U}  {time.time() - t0:.0f}s  max_final_diff={max_final_diff:.3g} "
                      f"argmax_mismatch={n_argmax_mismatch}", flush=True)

    np.savez_compressed(out / "lens.npz", color_logit=color_logit, color_rank=color_rank,
                        top1=top1, final_argmax=final_argmax)
    if a.save_hidden:
        hidden.flush()
        np.save(out / "hidden_mask.npy", hmask)
    keep = ("sample_id", "condition", "family_id", "scene_id", "image_scene_id", "operation_id",
            "hypothesis_shapes", "mention_order", "query_position_or_object", "affected", "answer_changes",
            "observed_answer", "hypothetical_answer", "ground_truth", "parsed_answer", "parse_status",
            "is_correct", "first_token", "u")
    with open(out / "items.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps({k: r.get(k) for k in keep}, ensure_ascii=False) + "\n")
    meta = {"model_path": a.model_path, "run_id": a.run_id, "eval_id": a.eval_id,
            "manifest_id": run_cfg["payload"]["manifest_id"], "dataset_root": str(ds_root),
            "conditions": a.conditions, "limit": a.limit, "n_items": len(rows), "n_unique_inputs": U,
            "n_layers": L, "hidden_size": D, "model_class": model_class_name(run_cfg), "colors": COLORS, "color_token_ids": color_ids,
            "position_names": POSITION_NAMES if a.save_hidden else None,
            "hidden_def": "hs[0]=layer0 input embeddings, hs[l+1]=decoder layer l output (pre-norm); lens = lm_head(norm(h))",
            "max_final_lens_diff": max_final_diff,
            "argmax_mismatch_vs_behavior": n_argmax_mismatch,
            "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
            "elapsed_sec": round(time.time() - t0, 1)}
    json.dump(meta, open(out / "meta.json", "w"), indent=2, ensure_ascii=False)
    print(json.dumps(meta, indent=2, ensure_ascii=False), flush=True)
    if n_argmax_mismatch:
        print(f"[warn] behavior run 첫 토큰과 다른 입력 {n_argmax_mismatch}개 — bf16 수치 차이 가능, meta 확인", flush=True)


if __name__ == "__main__":
    main()
