"""Paired RQ3 order contrast on the same image and all three query positions."""

from collections import Counter, defaultdict
from itertools import combinations

POSITIONS = ("left", "middle", "right")
ORDERS = ("a_then_b", "b_then_a")


def build_manifest(inputs, observed, hypothetical, transitions, scenes):
    rows = []
    for scene in scenes:
        operations = sorted(transitions[scene])
        if len(operations) != 3:
            raise ValueError(f"Expected three swaps for {scene}.")
        for a, b in combinations(operations, 2):
            gold_by_order = {}
            for order, (first, second) in zip(ORDERS, ((a, b), (b, a))):
                mid = transitions[scene][first]
                final = transitions[mid][second]
                colors = {p: tuple(observed[s, p]["ground_truth"] for s in (scene, mid, final))
                          for p in POSITIONS}
                novel_colors = [end for start, middle, end in colors.values() if len({start, middle, end}) == 3]
                if len(novel_colors) != 1:
                    raise ValueError(f"Expected one novel-shape destination: {scene}/{first}/{second}")
                novel_color = novel_colors[0]
                gold_by_order[order] = tuple(colors[p][2] for p in POSITIONS)
                for pos in POSITIONS:
                    h_first = hypothetical[scene, first, pos]
                    h_second = hypothetical[scene, second, pos]
                    initial = inputs[h_first["u"]]
                    first_clause, question, answer_instruction = initial["prompt_text"].splitlines()
                    second_clause, other_question, other_instruction = inputs[h_second["u"]]["prompt_text"].splitlines()
                    prefix = "After the imagined swap,"
                    if question != other_question or answer_instruction != other_instruction or not question.startswith(prefix):
                        raise ValueError(f"Single-swap prompts disagree: {scene}/{first}/{second}/{pos}")
                    # Use the original-scene wording for both operations in both orders.
                    # Only the order of the two clauses changes in each prompt pair.
                    prompt = "\n".join((
                        "Apply the following two swaps in the order listed.",
                        first_clause, second_clause, question.replace(prefix, "After both imagined swaps,", 1),
                        answer_instruction,
                    ))
                    visual = observed[final, pos]
                    original_color, first_color, correct = colors[pos]
                    common = dict(
                        group_id=f"{scene}|{a}|{b}", scene_id=scene, family_id=h_first["family_id"],
                        position=pos, order=order, first_swap=first, second_swap=second,
                        final_scene_id=final, original_color=original_color, first_color=first_color,
                        novel_color=novel_color, ground_truth=correct,
                    )
                    rows.append(dict(common, condition="order", image_path=initial["image_path"],
                                     prompt_text=prompt, pilot_sample_id=None))
                    visual_input = inputs[visual["u"]]
                    rows.append(dict(common, condition="visual", image_path=visual_input["image_path"],
                                     prompt_text=visual_input["prompt_text"], pilot_sample_id=visual["sample_id"]))
            if any(x == y for x, y in zip(*gold_by_order.values())):
                raise ValueError(f"Reversing the order must change every position: {scene}/{a}/{b}")
    if len(rows) != 36 * len(scenes):
        raise ValueError("Unexpected number of order questions.")
    return rows


def summarize(rows):
    groups = defaultdict(dict)
    visuals = []
    for row in rows:
        if row["condition"] == "visual":
            visuals.append(row)
            continue
        key = row["order"], row["position"]
        block = groups[row["group_id"]]
        if key in block:
            raise ValueError(f"Duplicate order question: {row['group_id']}/{key}")
        block[key] = row
    expected = {(order, pos) for order in ORDERS for pos in POSITIONS}
    if not groups or len(visuals) != len(groups) * len(expected) or any(set(g) != expected for g in groups.values()):
        raise ValueError("Incomplete order comparison.")

    h = [r for block in groups.values() for r in block.values()]
    both_orders_all_positions = 0
    by_position = {p: Counter() for p in POSITIONS}
    candidates = []
    for block in groups.values():
        both_orders_all_positions += all(row["is_correct"] for row in block.values())
        for pos, stats in by_position.items():
            ab, ba = (block[order, pos] for order in ORDERS)
            stats["n"] += 1
            stats["both_correct"] += ab["is_correct"] and ba["is_correct"]
            stats["answer_changed"] += (
                ab["parsed_answer"] is not None and ba["parsed_answer"] is not None
                and ab["parsed_answer"] != ba["parsed_answer"]
            )
            diagnostic = any(r["ground_truth"] not in (r["first_color"], r["novel_color"]) for r in (ab, ba))
            if diagnostic:
                stats["diagnostic_n"] += 1
                if ab["is_correct"] and ba["is_correct"]:
                    stats["diagnostic_both_correct"] += 1
                    candidates.append(dict(
                        group_id=ab["group_id"], scene_id=ab["scene_id"], family_id=ab["family_id"],
                        position=pos, image_path=ab["image_path"],
                        a_then_b_prompt=ab["prompt_text"], b_then_a_prompt=ba["prompt_text"],
                        a_then_b_color=ab["ground_truth"], b_then_a_color=ba["ground_truth"],
                    ))

    escaping = [r for r in h if r["ground_truth"] not in (r["first_color"], r["novel_color"])]
    summary = {
        "n_groups": len(groups), "n_families": len({r["family_id"] for r in h}),
        "order_accuracy": {"correct": sum(r["is_correct"] for r in h), "n": len(h)},
        "visual_accuracy": {"correct": sum(r["is_correct"] for r in visuals), "n": len(visuals)},
        "invalid_order_answers": sum(r["parse_status"] != "valid" for r in h),
        "both_orders_all_positions_correct": {"correct": both_orders_all_positions, "n": len(groups)},
        "first_swap_only_baseline": {"correct": sum(r["ground_truth"] == r["first_color"] for r in h), "n": len(h)},
        "novel_shape_only_baseline": {"correct": sum(r["ground_truth"] == r["novel_color"] for r in h), "n": len(h)},
        "neither_shortcut_matches_gold": {"correct": sum(r["is_correct"] for r in escaping), "n": len(escaping)},
        "by_position": {pos: {k: count[k] for k in ("n", "both_correct", "answer_changed", "diagnostic_n",
                                                   "diagnostic_both_correct")}
                        for pos, count in by_position.items()},
        "mi_candidate_pairs": len(candidates),
        "mi_candidate_families": len({r["family_id"] for r in candidates}),
        "visual_pilot_parsed_mismatches": sum(not r["pilot_parsed_match"] for r in visuals),
    }
    return summary, candidates
