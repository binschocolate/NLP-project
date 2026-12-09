"""RQ3 matched single, sequential, reverse, and rendered-final questions."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

POSITIONS = ("left", "middle", "right")
COLORS = ("red", "green", "blue", "yellow", "purple", "orange")
CONDITIONS = ("single", "sequential", "reverse", "visual")
SINGLE_REFERENCE = "After the imagined swap,"
SECOND_SWAP = "Then imagine swapping the positions of the {} and the {}, while keeping each object's color and shape unchanged."


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def write_row(stream, row):
    stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def pilot_tables(lens_dir, mode):
    items = read_rows(lens_dir / "items.jsonl")
    inputs = {row["u"]: row for row in read_rows(lens_dir / "inputs.jsonl")}
    observed = {}
    hypothetical = {}
    transitions = defaultdict(dict)
    for row in items:
        scene, op, pos = row["scene_id"], row["operation_id"], row["query_position_or_object"]
        if row["condition"] == "O":
            observed[scene, pos] = row
        elif row["condition"] == "H":
            hypothetical[scene, op, pos] = row
        elif row["condition"] == "V":
            target = row["image_scene_id"]
            if transitions[scene].get(op, target) != target:
                raise ValueError(f"Inconsistent visual target: {scene}/{op}")
            transitions[scene][op] = target

    families = sorted({row["family_id"] for row in observed.values()})
    scenes = sorted(transitions)
    if len(scenes) != 120 or len(families) != 20:
        raise ValueError("RQ3 expects the full discovery pilot (120 scenes, 20 families).")
    if mode == "smoke":
        scenes = [next(scene for scene in scenes if observed[scene, "left"]["family_id"] == family)
                  for family in families[:2]]
    return inputs, observed, hypothetical, transitions, scenes


def build_manifest(inputs, observed, hypothetical, transitions, scenes):
    manifest = []
    for scene in scenes:
        ops = transitions[scene]
        if len(ops) != 3:
            raise ValueError(f"Expected three swaps for {scene}.")
        for first, mid in sorted(ops.items()):
            if transitions[mid][first] != scene:
                raise ValueError(f"Applying {first} twice did not restore {scene}.")
            for second in sorted(ops.keys() - {first}):
                final = transitions[mid][second]
                states = {pos: tuple(observed[s, pos]["ground_truth"] for s in (scene, mid, final))
                          for pos in POSITIONS}
                diagnostic = [pos for pos, colors in states.items() if len(set(colors)) == 3]
                if len(diagnostic) != 1:
                    raise ValueError(f"Expected one diagnostic position: {scene}/{first}/{second}")
                pos = diagnostic[0]
                original_color, first_color, final_color = states[pos]
                h = hypothetical[scene, first, pos]
                if (h["observed_answer"], h["ground_truth"]) != (original_color, first_color):
                    raise ValueError(f"Pilot labels disagree with the transitions: {h['sample_id']}")
                second_only_color = observed[ops[second], pos]["ground_truth"]
                if second_only_color != original_color:
                    raise ValueError(f"Unexpected second-only answer: {scene}/{first}/{second}/{pos}")
                original_image = inputs[h["u"]]["image_path"]
                visual = inputs[observed[final, pos]["u"]]
                single = inputs[h["u"]]["prompt_text"]
                hypothesis, question, answer_instruction = single.splitlines()
                if not question.startswith(SINGLE_REFERENCE):
                    raise ValueError(f"Unexpected single-swap reference: {h['sample_id']}")
                question = question.replace(SINGLE_REFERENCE, "After both imagined swaps,", 1)
                seq_shapes = hypothetical[mid, second, pos]["hypothesis_shapes"]
                reverse_shapes = hypothetical[mid, first, pos]["hypothesis_shapes"]
                seq = "\n".join((hypothesis, SECOND_SWAP.format(*seq_shapes), question, answer_instruction))
                rev = "\n".join((hypothesis, SECOND_SWAP.format(*reverse_shapes), question, answer_instruction))
                common = {
                    "group_id": f"{scene}|{first}|{second}|{pos}", "scene_id": scene,
                    "family_id": h["family_id"], "position": pos, "first_swap": first,
                    "sequential_second_swap": second, "sequential_final_scene_id": final,
                    "original_color": original_color, "first_color": first_color,
                    "sequential_color": final_color, "second_only_color": second_only_color,
                }
                variants = (
                    ("single", original_image, single, first_color, h["sample_id"]),
                    ("sequential", original_image, seq, final_color, None),
                    ("reverse", original_image, rev, original_color, None),
                    ("visual", visual["image_path"], visual["prompt_text"], final_color,
                     observed[final, pos]["sample_id"]),
                )
                for condition, image, prompt, answer, pilot_id in variants:
                    manifest.append(dict(common, condition=condition, image_path=image, prompt_text=prompt,
                                         ground_truth=answer, pilot_sample_id=pilot_id))
    counts = Counter((row["condition"], row["position"]) for row in manifest)
    expected = {(condition, pos): 2 * len(scenes) for condition in CONDITIONS for pos in POSITIONS}
    unique = {(row["group_id"], row["condition"]) for row in manifest}
    if counts != expected or len(unique) != len(manifest):
        raise ValueError(f"Unbalanced or duplicate manifest: {counts}")
    return manifest


def prepare(lens_dir, mode, output, experiment):
    if experiment == "order":
        from rq3_order import build_manifest as build_order_manifest
        manifest = build_order_manifest(*pilot_tables(lens_dir, mode))
    else:
        manifest = build_manifest(*pilot_tables(lens_dir, mode))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as stream:
        for row in manifest:
            write_row(stream, row)
    n_unique = len({(row["image_path"], row["prompt_text"]) for row in manifest})
    n_groups = len({row["group_id"] for row in manifest})
    print(f"[manifest] {n_groups} groups, {len(manifest)} rows, "
          f"{n_unique} distinct image/prompt inputs → {output}")


def summarize(rows, n_generated, manifest_hash, mode, model_cfg, identity):
    groups = defaultdict(dict)
    for row in rows:
        groups[row["group_id"]][row["condition"]] = row
    if any(set(group) != set(CONDITIONS) for group in groups.values()):
        raise ValueError("An experimental group is missing conditions.")
    families = defaultdict(list)
    for group in groups.values():
        family = group["single"]["family_id"]
        families[family].append(int(group["single"]["is_correct"]) - int(group["sequential"]["is_correct"]))
    totals = [(sum(family), len(family)) for family in families.values()]
    rng = random.Random(20261202)
    bootstrap = []
    for _ in range(2000 if mode == "full" else 0):
        sample = rng.choices(totals, k=len(totals))
        bootstrap.append(sum(s for s, _ in sample) / sum(n for _, n in sample))
    bootstrap.sort()
    summary = {
        "mode": mode, "model": model_cfg["model_id"], "backend_identity": identity,
        "manifest_sha256": manifest_hash, "n_groups": len(groups), "n_rows": len(rows),
        "n_families": len(families), "n_generated": n_generated,
        "step0_mismatches": sum(row["step0_matches_raw"] is False for row in rows),
        "step0_unavailable": sum(row["step0_matches_raw"] is None for row in rows),
        "single_minus_sequential": {
            "point": sum(s for s, _ in totals) / len(groups),
            "family_bootstrap_95_ci": [bootstrap[50], bootstrap[1949]] if bootstrap else None,
        },
        "sequential_error_types": dict(Counter(row["answer_type"] for row in rows
                                               if row["condition"] == "sequential" and not row["is_correct"])),
        "sequential_and_reverse_correct": sum(g["sequential"]["is_correct"] and g["reverse"]["is_correct"]
                                              for g in groups.values()),
        "all_three_h_correct": sum(all(g[c]["is_correct"] for c in CONDITIONS[:3]) for g in groups.values()),
        "conditions": {},
    }
    for condition in CONDITIONS:
        part = [row for row in rows if row["condition"] == condition]
        pilot = [row for row in part if row["pilot_sample_id"] is not None]
        summary["conditions"][condition] = {
            "n": len(part), "correct": sum(row["is_correct"] for row in part),
            "invalid": sum(row["parse_status"] != "valid" for row in part),
            "pilot_reference_n": len(pilot),
            "pilot_parsed_mismatches": sum(not row["pilot_parsed_match"] for row in pilot),
            "pilot_first_token_mismatches": sum(not row["pilot_first_token_match"] for row in pilot),
            "by_position": {
                pos: {"n": sum(row["position"] == pos for row in part),
                      "correct": sum(row["position"] == pos and row["is_correct"] for row in part)}
                for pos in POSITIONS
            },
        }
    single = summary["conditions"]["single"]
    visual = summary["conditions"]["visual"]
    baseline_ok = single["pilot_parsed_mismatches"] / single["n"] <= 0.01
    visual_ok = visual["correct"] / visual["n"] >= 0.95
    generation_ok = not (summary["step0_mismatches"] or summary["step0_unavailable"])
    summary["quality"] = {"pilot_single_at_least_99_percent_match": baseline_ok,
                          "visual_at_least_95_percent_correct": visual_ok,
                          "all_generation_step0_checks_passed": generation_ok}
    if mode == "full":
        low, high = summary["single_minus_sequential"]["family_bootstrap_95_ci"]
        if not (baseline_ok and visual_ok and generation_ok):
            verdict = "quality_check_failed"
        elif low > 0:
            verdict = "supported"
        elif high < 0:
            verdict = "contradicted"
        else:
            verdict = "inconclusive"
        summary["sequential_accuracy_drop_hypothesis"] = verdict
    return summary


def run(args):
    from PIL import Image
    from hyposcene.behavior.parse import parse_answer

    rows = read_rows(args.manifest)
    experiment = args.experiment
    expected = {"complexity": {"smoke": 48, "full": 2880},
                "order": {"smoke": 72, "full": 4320}}[experiment][args.mode]
    if len(rows) != expected:
        raise ValueError(f"Expected {expected} manifest rows, got {len(rows)}.")
    pilot_meta = json.loads((args.lens_dir / "meta.json").read_text())
    pilot_items = {row["sample_id"]: row for row in read_rows(args.lens_dir / "items.jsonl")}
    payload = json.loads((args.pilot_dir / "artifacts/behavior/runs" / pilot_meta["run_id"]
                          / "run_config.json").read_text())["payload"]
    if (payload["manifest_id"] != pilot_meta["manifest_id"] or
            payload["dataset_id"] != Path(pilot_meta["dataset_root"]).name or
            payload["prompt_set_id"] != "behavior_en_v1" or
            payload["generation"]["max_new_tokens"] != 16):
        raise ValueError("Pilot run config does not match lens metadata or the expected protocol.")
    source = args.pilot_dir / "artifacts/datasets" / payload["dataset_id"]
    dataset = args.model_path.parent / "dataset"
    for path in sorted({Path(row["image_path"]) for row in rows}):
        if path.is_absolute() or ".." in path.parts:
            raise ValueError(f"Unexpected image path: {path}")
        dst = dataset / path
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / path, dst)

    model_cfg = dict(payload["model"], model_path=str(args.model_path), device="cuda:0")
    if model_cfg["backend"] == "qwen2_5_vl":
        from hyposcene.models.qwen2_5_vl import Qwen25VLBackend as Backend
    elif model_cfg["backend"] == "qwen3_vl":
        from hyposcene.models.qwen3_vl import Qwen3VLBackend as Backend
    else:
        raise ValueError(f"Unexpected pilot backend: {model_cfg['backend']}")
    backend = Backend(model_cfg, seed=int(payload["seed"]), max_new_tokens=16)
    identity = backend.identity()
    predictions = {}
    result = []
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "predictions.jsonl").open("w", encoding="utf-8") as stream:
        for idx, row in enumerate(rows, 1):
            key = row["image_path"], row["prompt_text"]
            if key not in predictions:
                with Image.open(dataset / key[0]) as image:
                    generated = backend.generate(key[1], image.convert("RGB"))
                parsed, status = parse_answer(generated.raw_response, COLORS)
                predictions[key] = {
                    "parsed_answer": parsed, "parse_status": status, "raw_response": generated.raw_response,
                    "first_token": next(iter(generated.output_token_ids), None),
                    "stop_reason": generated.stop_reason, "image_grid": generated.image_grid,
                    "step0_matches_raw": generated.step0_processed_equals_raw,
                }
            prediction = predictions[key]
            answer = prediction["parsed_answer"]
            previous = pilot_items.get(row["pilot_sample_id"])
            record = dict(row, **prediction, is_correct=answer == row["ground_truth"])
            if experiment == "complexity":
                record["answer_type"] = {
                    row["original_color"]: "original_or_second_only",
                    row["first_color"]: "first_swap",
                    row["sequential_color"]: "sequential_final",
                    None: "invalid",
                }.get(answer, "other_color")
            if row["pilot_sample_id"] is not None:
                if previous is None:
                    raise ValueError(f"Missing pilot reference: {row['pilot_sample_id']}")
                record["pilot_parsed_match"] = answer == previous["parsed_answer"]
                record["pilot_first_token_match"] = prediction["first_token"] == previous["first_token"]
            write_row(stream, record)
            result.append(record)
            if idx % 100 == 0 or idx == len(rows):
                stream.flush()
                print(f"[run] {idx}/{len(rows)} rows, {len(predictions)} generated", flush=True)
    digest = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    if experiment == "order":
        from rq3_order import summarize as summarize_order
        summary, candidates = summarize_order(result)
        with (args.out_dir / "mi_candidates.jsonl").open("w", encoding="utf-8") as stream:
            for candidate in candidates:
                write_row(stream, candidate)
        step0_mismatches = sum(row["step0_matches_raw"] is False for row in result)
        step0_unavailable = sum(row["step0_matches_raw"] is None for row in result)
        visual = summary["visual_accuracy"]
        summary.update(
            experiment=experiment, mode=args.mode, model=model_cfg["model_id"], backend_identity=identity,
            manifest_sha256=digest, n_rows=len(result), n_generated=len(predictions),
            step0_mismatches=step0_mismatches, step0_unavailable=step0_unavailable,
            quality={"visual_at_least_95_percent_correct": visual["correct"] / visual["n"] >= 0.95,
                     "all_generation_step0_checks_passed": not (step0_mismatches or step0_unavailable)},
        )
    else:
        summary = summarize(result, len(predictions), digest, args.mode, model_cfg, identity)
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if summary["step0_mismatches"] or summary["step0_unavailable"]:
        raise RuntimeError("Generation logits check failed. See summary.json.")
    if args.mode == "smoke" and not all(summary["quality"].values()):
        raise RuntimeError("Smoke baseline checks failed. See summary.json.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_subparsers(dest="command", required=True)
    prep = command.add_parser("prepare")
    prep.add_argument("--lens-dir", type=Path, required=True)
    prep.add_argument("--mode", choices=("smoke", "full"), default="full")
    prep.add_argument("--output", type=Path, required=True)
    execute = command.add_parser("run")
    execute.add_argument("--mode", choices=("smoke", "full"), required=True)
    for subcommand in (prep, execute):
        subcommand.add_argument("--experiment", choices=("complexity", "order"), default="complexity")
    for path in ("lens-dir", "pilot-dir", "model-path", "manifest", "out-dir"):
        execute.add_argument(f"--{path}", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.lens_dir, args.mode, args.output, args.experiment)
    else:
        run(args)


if __name__ == "__main__":
    main()
