"""Small-model extensions of the team report's RQ1 Steps 5 and 6."""

from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from act_patching import COLORS, color_token_ids, model_class_name, processor_kwargs, span_tokens
from rq3_behavior import POSITIONS, pilot_tables, read_rows, write_row

CELLS = ("same_image", "same_both", "position_only", "shape_only", "both")


def source_of(palette, color):
    return POSITIONS[palette.index(color)]


def load_cases(lens):
    inputs, observed, hypothetical, transitions, scenes = pilot_tables(lens, "full")
    rows = read_rows(lens / "items.jsonl")
    references = {(r["scene_id"], r["operation_id"], r["query_position_or_object"]): r
                  for r in rows if r["condition"] == "R"}
    palettes = {s: tuple(observed[s, p]["ground_truth"] for p in POSITIONS) for s in scenes}
    groups = defaultdict(list)
    trials = {}
    for (scene, op, pos), row in sorted(hypothetical.items()):
        palette = palettes[scene]
        color = row["ground_truth"]
        src = source_of(palette, color)
        expected = palettes[transitions[scene][op]][POSITIONS.index(pos)]
        if color != expected or row["answer_changes"] != (src != pos):
            raise ValueError(f"Pilot labels disagree with image transitions: {row['sample_id']}")
        trial = dict(scene=scene, family=row["family_id"], op=op, position=pos, src=src, gold=color,
                     r_gold=references[scene, op, pos]["ground_truth"],
                     h=inputs[row["u"]], r=inputs[references[scene, op, pos]["u"]],
                     first_token_h=row["first_token"], first_token_r=references[scene, op, pos]["first_token"])
        trials[scene, op, pos] = trial
        groups[row["family_id"], pos].append(trial)
    for pool in groups.values():
        if len({frozenset(palettes[r["scene"]]) for r in pool}) != 1:
            raise ValueError("Each family must have a fixed color palette.")
    return trials, groups, palettes


def prepare_step5(trials, groups, palettes, mode):
    rng = random.Random(20261206)
    cases = []
    group_limit = 2 if mode == "full" else 1
    smoke_families = set(sorted({r["family"] for r in trials.values()})[:2])
    for (family, pos), pool in sorted(groups.items()):
        if mode == "smoke" and family not in smoke_families:
            continue
        receivers = [r for r in pool if r["src"] != pos]
        rng.shuffle(receivers)
        complete = 0
        for receiver in receivers:
            palette = palettes[receiver["scene"]]
            donors = defaultdict(list)
            for donor in pool:
                predicted_position = palette[POSITIONS.index(donor["src"])]
                predicted_shape = donor["gold"]  # Within a family, each shape has its own fixed color.
                position_changed = receiver["src"] != donor["src"]
                shape_changed = receiver["gold"] != predicted_shape
                if donor["scene"] == receiver["scene"]:
                    # A same-image positive control with distinct receiver and donor answers.
                    if position_changed and shape_changed and donor["src"] != pos:
                        donors["same_image"].append((donor, predicted_position, predicted_shape))
                    continue
                # If both vary, the two candidate colors must differ so the outcome diagnoses the route.
                if position_changed and shape_changed and predicted_position == predicted_shape:
                    continue
                cell = {(False, False): "same_both", (True, False): "position_only",
                        (False, True): "shape_only", (True, True): "both"}[position_changed, shape_changed]
                donors[cell].append((donor, predicted_position, predicted_shape))
            if any(not donors[cell] for cell in CELLS):
                continue
            for cell in CELLS:
                donor, source_color, shape_color = rng.choice(donors[cell])
                cases.append(dict(cell=cell, receiver=receiver, donor=donor,
                                  position_color=source_color, shape_color=shape_color))
            complete += 1
            if complete == group_limit:
                break
        if complete != group_limit:
            raise ValueError(f"Could not make {group_limit} matched recipients in {family}/{pos}.")
    return cases


def prepare_step6(trials, mode):
    rng = random.Random(20261206)
    by_family = defaultdict(set)
    for row in trials.values():
        by_family[row["family"]].add(row["scene"])
    families = sorted(by_family)
    if mode == "smoke":
        families = families[:2]
    cases = []
    for (scene, op, pos), left in sorted(trials.items()):
        if pos != POSITIONS[0] or left["family"] not in families:
            continue
        a_rows = [trials[scene, op, q] for q in POSITIONS]
        candidates = []
        for donor in sorted(by_family[left["family"]] - {scene}):
            block = []
            for a, q in zip(a_rows, POSITIONS):
                b = trials[donor, op, q]
                b_src = trials[donor, op, a["src"]]["r_gold"]
                predictions = dict(S=a["gold"], P=b_src, B_tau=b["gold"])
                if len(set(predictions.values())) != 3:
                    break
                block.append(dict(a=a, b=b, predictions=predictions, query_changes=a["src"] != q,
                                  distance=abs(POSITIONS.index(a["src"]) - POSITIONS.index(q))))
            if len(block) == len(POSITIONS):
                candidates.append(block)
        if not candidates:
            raise ValueError(f"No B image with three distinct predictions at every position: {scene}/{op}")
        cases.extend(rng.choice(candidates))
    return cases


class Model:
    def __init__(self, args, config, items):
        import torch
        import transformers
        from transformers import AutoProcessor

        self.torch = torch
        self.config = config
        self.device = args.device
        kwargs, self.expected_grid = processor_kwargs(config)
        self.processor = AutoProcessor.from_pretrained(args.model_path, local_files_only=True, **kwargs)
        self.tokenizer = self.processor.tokenizer
        self.model = getattr(transformers, model_class_name(config)).from_pretrained(
            args.model_path, local_files_only=True, attn_implementation="sdpa", dtype=torch.bfloat16,
        ).to(self.device).eval()
        self.layers = getattr(self.model.model, "language_model", self.model.model).layers
        observed = defaultdict(set)
        for r in items:
            if r["parse_status"] == "valid":
                observed[r["parsed_answer"]].add(r["first_token"])
        ids = color_token_ids(self.tokenizer, COLORS, observed)
        self.colors_by_id = dict(zip(ids, COLORS))
        self.color_ids = torch.tensor(ids, device=self.device)
        self.data_dir = args.model_path.parent / "dataset"

    def encode(self, definition, *, include_layout=False):
        from PIL import Image

        path = self.data_dir / definition["image_path"]
        with Image.open(path) as source:
            image = source.convert("RGB")
        prompt = definition["prompt_text"]
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        rendered = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        enc = self.processor(text=[rendered], images=[image], return_tensors="pt")
        if self.expected_grid is not None and tuple(enc["image_grid_thw"][0].tolist()) != tuple(self.expected_grid):
            raise ValueError(f"Unexpected image grid in {path.name}")
        ids = enc["input_ids"][0]
        visual = (ids == self.model.config.image_token_id).nonzero(as_tuple=True)[0]
        if len(visual) == 0:
            raise ValueError("Image token range is empty.")
        expanded = rendered.replace("<|image_pad|>", "<|image_pad|>" * len(visual), 1)
        offsets = self.tokenizer(expanded, return_offsets_mapping=True, add_special_tokens=False)
        if offsets["input_ids"] != ids.tolist():
            raise ValueError("Tokenizer offsets disagree with processor input.")
        start = expanded.index(prompt)
        first_line = prompt.index("\n")
        question_start = start + prompt.index("what color", first_line)
        question_end = start + prompt.index("?", first_line) + 1
        q = span_tokens(offsets["offset_mapping"], question_start, question_end)
        reference = span_tokens(offsets["offset_mapping"], start + first_line + 1, question_end)
        if not q or not reference or not (int(visual[-1]) < reference[0] < q[0] < len(ids)):
            raise ValueError(f"Could not isolate image, hypothesis and question in {prompt}")
        encoded = dict(enc=enc.to(self.device), visual=visual.to(self.device), cut=reference[0], q=q,
                       tail=list(range(q[0], len(ids))))
        if include_layout:
            encoded["layout"] = dict(offsets=offsets["offset_mapping"], start=start,
                                     question_end=question_end, first_line=first_line)
        return encoded

    def score(self, logits):
        token = int(logits.argmax())
        values = logits[self.color_ids].float().tolist()
        return dict(token=token, prediction=self.colors_by_id.get(token), scores=dict(zip(COLORS, values)))

    def forward(self, encoded):
        out = self.model(**encoded["enc"], use_cache=False, logits_to_keep=1)
        return self.score(out.logits[0, -1])

    def prefill(self, encoded):
        cut = encoded["cut"]
        enc = encoded["enc"]
        prefix = dict(enc, input_ids=enc["input_ids"][:, :cut], attention_mask=enc["attention_mask"][:, :cut])
        if "mm_token_type_ids" in prefix:
            prefix["mm_token_type_ids"] = prefix["mm_token_type_ids"][:, :cut]
        out = self.model(**prefix, use_cache=True, logits_to_keep=1)
        if out.past_key_values.get_seq_length() != cut or out.rope_deltas is None:
            raise ValueError("The cached prefix length or mRoPE metadata is invalid.")
        return out.past_key_values, out.rope_deltas.clone()

    def continue_prefix(self, encoded, prefix):
        cache, rope = prefix
        cut = encoded["cut"]
        enc = encoded["enc"]
        if cache.get_seq_length() != cut:
            raise ValueError("The prefix cache was mutated or belongs to a different prompt length.")
        self.model.model.rope_deltas = rope
        positions = self.torch.arange(cut, enc["input_ids"].shape[1], device=self.device)
        result = self.model(input_ids=enc["input_ids"][:, cut:], attention_mask=enc["attention_mask"],
                            past_key_values=cache, cache_position=positions, use_cache=True, logits_to_keep=1)
        return self.score(result.logits[0, -1])


def copy_dataset(cases, stage, source, dest):
    records = [r for case in cases for r in ((case["receiver"], case["donor"]) if stage == "step5"
                                           else (case["a"], case["b"]))]
    for path in sorted({Path(r["h"]["image_path"]) for r in records}):
        if path.is_absolute() or ".." in path.parts:
            raise ValueError(f"Unsafe dataset path: {path}")
        target = dest / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / path, target)


def row_id(row):
    return f"{row['scene']}|{row['op']}|{row['position']}"


def replace_image(prompt, image_definition):
    return dict(prompt, image_path=image_definition["image_path"])


def layer_choice(n_layers):
    return tuple(sorted({round((n_layers - 1) * fraction) for fraction in (0.61, 0.69, 0.76)}))


def pair_case_fields(case, idx):
    receiver, donor = case["receiver"], case["donor"]
    return dict(case=idx, family=receiver["family"], position=receiver["position"],
                cell=case["cell"], receiver=row_id(receiver), donor=row_id(donor),
                receiver_src=receiver["src"], donor_src=donor["src"],
                receiver_gold=receiver["gold"], donor_gold=donor["gold"],
                position_color=case["position_color"], shape_color=case["shape_color"])


def run_step5(model, cases, output):
    torch = model.torch
    layers = layer_choice(len(model.layers))
    spans = ("q", "tail")
    states = {}
    captures = {}
    patch = {}

    def hook_at(layer):
        def hook(_layer, _inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            if states:
                captures[layer] = {span: hidden[0, indices].detach().clone()
                                   for span, indices in states.items()}
            for i, indices, values in patch.get(layer, ()):
                hidden[i, indices] = values
            return output
        return hook

    def capture(encoded):
        states.update({span: encoded[span] for span in spans})
        try:
            score = model.forward(encoded)
            result = dict(captures)
            return score, result
        finally:
            states.clear()
            captures.clear()

    qa = Counter(baseline_disagreements=0, batch_baseline_disagreements=0, self_patch_disagreements=0)
    handles = [model.layers[l].register_forward_hook(hook_at(l)) for l in layers]
    rows = []
    receiver_id = None
    try:
        for idx, case in enumerate(cases):
            receiver, donor = case["receiver"], case["donor"]
            if row_id(receiver) != receiver_id:
                receiver_id = row_id(receiver)
                target = model.encode(receiver["h"])
                base, base_vectors = capture(target)
                qa["baseline_disagreements"] += int(base["token"] != receiver["first_token_h"])
            source = model.encode(donor["h"])
            source_base, source_vectors = capture(source)
            for span in spans:
                if not torch.equal(target["enc"]["input_ids"][0, target[span]],
                                   source["enc"]["input_ids"][0, source[span]]):
                    raise ValueError(f"Question tokens do not align for {receiver_id}/{row_id(donor)}/{span}")
            tiled = {k: v.repeat(5, *([1] * (v.ndim - 1))) for k, v in target["enc"].items()}
            for layer in layers:
                patch[layer] = [(row, target[span], values[layer][span])
                                for row, (span, values) in enumerate(
                                    ((span, values) for span in spans for values in (source_vectors, base_vectors)), 1)]
                try:
                    output_scores = model.model(**tiled, use_cache=False, logits_to_keep=1).logits[:, -1]
                    scores = [model.score(value) for value in output_scores]
                finally:
                    patch.clear()
                qa["batch_baseline_disagreements"] += scores[0]["token"] != base["token"]
                for j, span in enumerate(spans):
                    edited, own = scores[2*j + 1:2*j + 3]
                    qa["self_patch_disagreements"] += own["token"] != scores[0]["token"]
                    baseline, pred = scores[0]["prediction"], edited["prediction"]
                    pos_color, shape_color = case["position_color"], case["shape_color"]
                    gold = receiver["gold"]
                    def shift(color):
                        return (edited["scores"][color] - edited["scores"][gold]) - (
                            scores[0]["scores"][color] - scores[0]["scores"][gold])
                    rows.append(dict(**pair_case_fields(case, idx), layer=layer, span=span,
                                     baseline=baseline, patched=pred, self_prediction=own["prediction"],
                                     baseline_stable=(scores[0]["token"] == base["token"] == receiver["first_token_h"]
                                                      and own["token"] == scores[0]["token"]
                                                      and source_base["token"] == donor["first_token_h"]),
                                     both_clean_correct=baseline == gold and source_base["prediction"] == donor["gold"],
                                     changed=edited["token"] != scores[0]["token"],
                                     position_hit=pred == pos_color, shape_hit=pred == shape_color,
                                     position_flip=pos_color != gold and baseline == gold and pred == pos_color,
                                     shape_flip=shape_color != gold and baseline == gold and pred == shape_color,
                                     original_hit=pred == gold, position_margin_shift=shift(pos_color),
                                     shape_margin_shift=shift(shape_color)))
            if (idx + 1) % 50 == 0 or idx + 1 == len(cases):
                save_csv(output, rows)
                print(f"[step5] {idx + 1}/{len(cases)} matched conditions", flush=True)
    finally:
        for handle in handles:
            handle.remove()
    return rows, qa


def fork_prefix(prefix, source=None, visual=None):
    from transformers.cache_utils import DynamicCache

    cache, rope = prefix
    other_cache, other_rope = source if source is not None else prefix
    if not rope.equal(other_rope) or len(cache.layers) != len(other_cache.layers):
        raise ValueError("The two image prefixes do not have aligned mRoPE/layer layouts.")
    length = cache.get_seq_length()
    pairs = []
    for a, b in zip(cache.layers, other_cache.layers):
        if a.keys.shape != b.keys.shape or a.values.shape != b.values.shape or a.keys.shape[-2] != length:
            raise ValueError("K/V transplant requires equal-size full attention cache layers.")
        if visual is None:
            pairs.append((a.keys, a.values))
            continue
        keys, values = a.keys.clone(), a.values.clone()
        keys.index_copy_(-2, visual, b.keys.index_select(-2, visual))
        values.index_copy_(-2, visual, b.values.index_select(-2, visual))
        pairs.append((keys, values))
    return DynamicCache.from_legacy_cache(tuple(pairs)), rope


def same_prefix(a, b):
    return a["cut"] == b["cut"] and a["enc"]["input_ids"][0, :a["cut"]].equal(
        b["enc"]["input_ids"][0, :b["cut"]])


def run_step6(model, cases, output):
    rows = []
    qa = Counter(a_pilot_mismatches=0, b_pilot_mismatches=0, r_pilot_mismatches=0,
                 a_split_mismatches=0, b_split_mismatches=0, r_split_mismatches=0,
                 self_kv_mismatches=0, r_prefill_reencoded=0, b_pilot_comparable=0)
    current = None
    for idx, case in enumerate(cases):
        a, b = case["a"], case["b"]
        h_a, h_b, r_a = (model.encode(row) for row in
                         (a["h"], replace_image(a["h"], b["h"]), a["r"]))
        if not h_a["enc"]["input_ids"].equal(h_b["enc"]["input_ids"]) or not h_a["visual"].equal(h_b["visual"]):
            raise ValueError("A and B differ in token/vision layout.")
        full_a, full_b, full_r = (model.forward(encoding) for encoding in (h_a, h_b, r_a))
        pair = a["scene"], b["scene"], a["op"]
        if pair != current:
            current = pair
            anchor_h = h_a
            prefix_a, prefix_b = (model.prefill(encoding) for encoding in (h_a, h_b))
            if same_prefix(h_a, r_a):
                r_prefix_a, r_prefix_b = prefix_a, prefix_b
            else:
                qa["r_prefill_reencoded"] += 1
                r_b = model.encode(replace_image(a["r"], b["r"]))
                if not same_prefix(r_a, r_b) or not r_a["visual"].equal(r_b["visual"]):
                    raise ValueError("The R control prefixes have mismatched layouts.")
                r_prefix_a, r_prefix_b = model.prefill(r_a), model.prefill(r_b)
            anchor_r = r_a
        elif not same_prefix(anchor_h, h_a) or not same_prefix(anchor_r, r_a):
            raise ValueError("Position questions do not share a cached hypothesis prefix.")
        clean_a = model.continue_prefix(h_a, fork_prefix(prefix_a))
        early_b = model.continue_prefix(h_b, fork_prefix(prefix_b))
        self_kv = model.continue_prefix(h_a, fork_prefix(prefix_a, prefix_a, h_a["visual"]))
        late_b = model.continue_prefix(h_a, fork_prefix(prefix_a, prefix_b, h_a["visual"]))
        clean_r = model.continue_prefix(r_a, fork_prefix(r_prefix_a))
        late_r = model.continue_prefix(r_a, fork_prefix(r_prefix_a, r_prefix_b, r_a["visual"]))
        compare_b = a["h"]["prompt_text"] == b["h"]["prompt_text"]
        qa["b_pilot_comparable"] += int(compare_b)
        checks = dict(a_pilot_mismatches=full_a["token"] != a["first_token_h"],
                      b_pilot_mismatches=compare_b and full_b["token"] != b["first_token_h"],
                      r_pilot_mismatches=full_r["token"] != a["first_token_r"],
                      a_split_mismatches=full_a["token"] != clean_a["token"],
                      b_split_mismatches=full_b["token"] != early_b["token"],
                      r_split_mismatches=full_r["token"] != clean_r["token"],
                      self_kv_mismatches=clean_a["token"] != self_kv["token"])
        qa.update({name: int(value) for name, value in checks.items()})
        predictions = case["predictions"]
        r_b_color = b["r_gold"]
        max_diff = max(abs(full["scores"][color] - split["scores"][color])
                       for full, split in ((full_a, clean_a), (full_b, early_b), (full_r, clean_r))
                       for color in COLORS)
        for condition, score in (("clean_a", clean_a), ("self_kv", self_kv), ("early_b", early_b),
                                 ("late_b", late_b), ("clean_r", clean_r), ("late_r", late_r)):
            gold_mapping = dict(A_site=a["r_gold"], B_site=r_b_color) if condition.endswith("_r") else predictions
            # In R, the observer can give identical A/B colors on some layouts. Report them separately.
            match = "|".join(label for label, color in gold_mapping.items() if color == score["prediction"])
            rows.append(dict(case=idx, family=a["family"], a=row_id(a), b=row_id(b),
                             position=a["position"], a_src=a["src"], distance=case["distance"],
                             query_changes=case["query_changes"],
                             a_gold=predictions["S"], a_location_in_b=predictions["P"],
                             b_gold=predictions["B_tau"], r_a_gold=a["r_gold"], r_b_gold=r_b_color,
                             r_discriminates=a["r_gold"] != r_b_color, visual_tokens=len(h_a["visual"]),
                             condition=condition, first_token=score["token"], prediction=score["prediction"],
                             prediction_matches=match, score_P_minus_S=score["scores"][predictions["P"]] -
                             score["scores"][predictions["S"]], stable=not any(checks.values()),
                             max_split_color_logit_difference=max_diff,
                             clean_a_correct=clean_a["prediction"] == predictions["S"],
                             early_b_correct=early_b["prediction"] == predictions["B_tau"]))
        if (idx + 1) % 40 == 0 or idx + 1 == len(cases):
            save_csv(output, rows)
            print(f"[step6] {idx + 1}/{len(cases)} diagnostic questions", flush=True)
    return rows, qa


def save_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def summarize(stage, rows, qa):
    from statistics import median

    groups = defaultdict(list)
    for row in rows:
        if stage == "step5":
            key = row["cell"], row["layer"], row["span"]
            eligible = row["baseline_stable"]
        else:
            key = (row["condition"],)
            eligible = row["stable"]
        groups[("all", *key)].append(row)
        if eligible:
            groups[("stable", *key)].append(row)
        if stage == "step5" and eligible and row["both_clean_correct"]:
            groups[("both_clean_correct", *key)].append(row)
        if stage == "step6" and eligible:
            if row["query_changes"] and not row["condition"].endswith("_r"):
                groups[("changed_position", *key)].append(row)
            if not row["condition"].endswith("_r") and row["clean_a_correct"]:
                groups[("clean_a_correct", *key)].append(row)
            if row["condition"].endswith("_r") and row["r_discriminates"]:
                groups[("r_distinct_gold", *key)].append(row)
    summary = dict(n_rows=len(rows), qa=dict(qa), cells=[])
    for key, group in sorted(groups.items()):
        if stage == "step5":
            values = dict(split=key[0], cell=key[1], layer=key[2], span=key[3], n=len(group),
                          changed=sum(r["changed"] for r in group),
                          position_hits=sum(r["position_hit"] for r in group),
                          shape_hits=sum(r["shape_hit"] for r in group),
                          position_flips=sum(r["position_flip"] for r in group),
                          shape_flips=sum(r["shape_flip"] for r in group),
                          original_hits=sum(r["original_hit"] for r in group),
                          median_position_margin_shift=median(r["position_margin_shift"] for r in group),
                          median_shape_margin_shift=median(r["shape_margin_shift"] for r in group))
        else:
            values = dict(split=key[0], condition=key[1], n=len(group),
                          matches=dict(Counter(r["prediction_matches"] or "other" for r in group)),
                          median_p_minus_s=median(r["score_P_minus_S"] for r in group))
        summary["cells"].append(values)
    if stage == "step6":
        scene_blocks = defaultdict(list)
        for r in rows:
            if not r["condition"].endswith("_r"):
                scene_blocks[r["condition"], r["a"].rsplit("|", 1)[0]].append(r)
        all_positions = defaultdict(Counter)
        for (condition, _), block in scene_blocks.items():
            if {r["position"] for r in block} != set(POSITIONS) or len(block) != len(POSITIONS):
                raise ValueError("An A/B scene pair is missing a position question.")
            if all(r["stable"] for r in block):
                all_positions[condition]["n"] += 1
                for label in ("S", "P", "B_tau"):
                    all_positions[condition][label] += all(r["prediction_matches"] == label for r in block)
        summary["all_three_positions"] = dict(all_positions)
        pairs = defaultdict(dict)
        for r in rows:
            if r["stable"] and r["condition"] in ("clean_a", "late_b"):
                pairs[r["case"]][r["condition"]] = r
        totals = defaultdict(lambda: [0, 0])
        for pair in pairs.values():
            a, b = pair["clean_a"], pair["late_b"]
            family = totals[a["family"]]
            family[0] += int(b["prediction_matches"] == "P") - int(a["prediction_matches"] == "P")
            family[1] += 1
        if totals:
            import numpy as np
            rng = np.random.default_rng(20261206)
            counts = np.asarray(list(totals.values()))
            sample = counts[rng.integers(len(counts), size=(2000, len(counts)))].sum(axis=1)
            summary["paired_late_minus_clean_p_rate"] = dict(
                n=int(counts[:, 1].sum()), n_family=len(counts),
                estimate=float(counts[:, 0].sum() / counts[:, 1].sum()),
                interval_95=np.quantile(sample[:, 0] / sample[:, 1], [0.025, 0.975]).tolist()
                if len(counts) >= 5 else None)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("step5", "step6"), required=True)
    parser.add_argument("--mode", choices=("smoke", "full"), default="full")
    parser.add_argument("--lens-dir", type=Path, required=True)
    parser.add_argument("--pilot-dir", type=Path)
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if not args.prepare_only and (args.pilot_dir is None or args.model_path is None):
        parser.error("Inference requires --pilot-dir and --model-path.")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    trials, groups, palettes = load_cases(args.lens_dir)
    cases = (prepare_step5(trials, groups, palettes, args.mode) if args.stage == "step5"
             else prepare_step6(trials, args.mode))
    with (args.out_dir / "manifest.jsonl").open("w", encoding="utf-8") as output:
        for case in cases:
            write_row(output, case)
    print(f"[manifest] {args.stage} | {len(cases)} cases", flush=True)
    if args.prepare_only:
        return
    metadata = json.loads((args.lens_dir / "meta.json").read_text())
    config = json.loads((args.pilot_dir / "artifacts/behavior/runs" /
                         metadata["run_id"] / "run_config.json").read_text())
    payload = config["payload"]
    if payload["dataset_id"] != Path(metadata["dataset_root"]).name or payload["manifest_id"] != metadata["manifest_id"]:
        raise ValueError("Pilot and lens metadata disagree.")
    source = args.pilot_dir / "artifacts/datasets" / payload["dataset_id"]
    copy_dataset(cases, args.stage, source, args.model_path.parent / "dataset")
    model = Model(args, config, read_rows(args.lens_dir / "items.jsonl"))
    run = run_step5 if args.stage == "step5" else run_step6
    with model.torch.inference_mode():
        rows, qa = run(model, cases, args.out_dir / "predictions.csv")
    summary = dict(stage=args.stage, mode=args.mode, model=payload["model"]["model_id"], case_count=len(cases),
                   answer_metric="full-vocabulary greedy first token", **summarize(args.stage, rows, qa))
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
