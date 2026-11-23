"""Synthetic scene + QA generation (Controlled Scenes, following Cui et al. 2026).

한 assignment = 도형 3개(square, circle, triangle)에 색 하나씩 배정.
각 assignment마다 L/M/R 배치 순열 3! = 6장의 이미지를 만든다.

조건별 QA (assignment 1개 기준):
  O : 원본 이미지, 각 위치의 색                             6 x 3       = 18
  V : 실제로 swap된 이미지(= 다른 순열 이미지), 각 위치의 색  6 x 3 x 3   = 54
  H : 원본 이미지 + "swap을 상상해봐", swap 후 각 위치의 색    6 x 3 x 3   = 54
  R : 원본 이미지 + swap 지시, 원본(swap 전) 각 위치의 색     6 x 3 x 3   = 54
                                                              total     = 180
H/V의 `affected` 필드: 질문 위치가 swap 대상 위치인지 (True 36개 / False 18개).
→ 제안 발표 평가 분모 36 = H 중 affected=True.

Usage:
  python -m src.data.generate_scenes --config configs/default.yaml
  python -m src.data.generate_scenes --config configs/default.yaml --fixed-only
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import random
from pathlib import Path

import yaml
from PIL import Image, ImageDraw

COLOR_RGB = {
    "red": (220, 40, 40),
    "green": (40, 170, 70),
    "blue": (40, 90, 220),
    "yellow": (235, 200, 30),
    "purple": (140, 60, 180),
    "orange": (240, 130, 30),
}

PROMPTS = {
    "O": "What color is the object {pos}?",
    "V": "What color is the object {pos}?",
    "H": (
        "Imagine swapping the positions of the {a} and the {b}, "
        "while keeping each object's appearance unchanged. "
        "After the imagined swap, what color is the object {pos}?"
    ),
    "R": (
        "Imagine swapping the positions of the {a} and the {b}, "
        "while keeping each object's appearance unchanged. "
        "In the original image, before the imagined swap, what color is the object {pos}?"
    ),
}
ANSWER_SUFFIX = " Answer with one word."
POS_PHRASE = {"left": "on the left", "middle": "in the middle", "right": "on the right"}


def load_config(path: str) -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    for k, v in cfg.get("paths", {}).items():
        cfg["paths"][k] = os.path.expandvars(v)
    return cfg


def make_assignments(scene: dict) -> list[dict]:
    """도형 → 색 매핑 리스트. 0번은 fixed assignment, 나머지는 seed로 샘플."""
    shapes, colors = scene["shapes"], scene["colors"]
    fixed = tuple(scene["fixed_assignment"])
    pool = [p for p in itertools.permutations(colors, len(shapes)) if p != fixed]
    random.Random(scene["seed"]).shuffle(pool)
    chosen = [fixed] + pool[: scene["n_assignments"] - 1]
    return [dict(zip(shapes, c)) for c in chosen]


def draw_shape(draw: ImageDraw.ImageDraw, shape: str, cx: int, cy: int, s: int, rgb) -> None:
    h = s // 2
    if shape == "square":
        draw.rectangle([cx - h, cy - h, cx + h, cy + h], fill=rgb)
    elif shape == "circle":
        draw.ellipse([cx - h, cy - h, cx + h, cy + h], fill=rgb)
    elif shape == "triangle":
        draw.polygon([(cx, cy - h), (cx - h, cy + h), (cx + h, cy + h)], fill=rgb)
    else:
        raise ValueError(shape)


def render(layout: tuple[str, ...], assign: dict, scene: dict) -> Image.Image:
    W, H = scene["image_size"]
    img = Image.new("RGB", (W, H), scene["background"])
    d = ImageDraw.Draw(img)
    cell = W // len(layout)
    for i, shape in enumerate(layout):
        draw_shape(d, shape, cell * i + cell // 2, H // 2, scene["shape_size"], COLOR_RGB[assign[shape]])
    return img


def swap(layout: tuple[str, ...], a: str, b: str) -> tuple[str, ...]:
    return tuple(b if s == a else a if s == b else s for s in layout)


def build(cfg: dict, fixed_only: bool = False) -> list[dict]:
    scene = cfg["scene"]
    positions = scene["positions"]
    out_dir = Path(cfg["paths"]["data_root"])
    (out_dir / "images").mkdir(parents=True, exist_ok=True)

    assignments = make_assignments(scene)
    if fixed_only:
        assignments = assignments[:1]

    layouts = list(itertools.permutations(scene["shapes"]))
    pairs = list(itertools.combinations(scene["shapes"], 2))
    records: list[dict] = []

    for ai, assign in enumerate(assignments):
        img_path = {}
        for layout in layouts:
            name = f"a{ai:02d}_" + "-".join(layout) + ".png"
            render(layout, assign, scene).save(out_dir / "images" / name)
            img_path[layout] = f"images/{name}"

        def rec(cond, layout, image_layout, pos_i, answer_layout, pair=None):
            a, b = pair if pair else (None, None)
            q = PROMPTS[cond].format(pos=POS_PHRASE.get(positions[pos_i], f"on the {positions[pos_i]}"), a=a, b=b) + ANSWER_SUFFIX
            affected = None
            if pair:
                affected = layout[pos_i] in pair
            records.append({
                "id": f"{cond}_{len(records):05d}",
                "condition": cond,
                "assignment_id": ai,
                "fixed_subset": ai == 0,
                "image": img_path[image_layout],
                "original_layout": list(layout),
                "swap_pair": list(pair) if pair else None,
                "position": positions[pos_i],
                "affected": affected,
                "question": q,
                "answer": assign[answer_layout[pos_i]],
            })

        for layout in layouts:
            for p in range(len(positions)):
                rec("O", layout, layout, p, layout)
            for pair in pairs:
                swapped = swap(layout, *pair)
                for p in range(len(positions)):
                    rec("V", layout, swapped, p, swapped, pair)   # 실제 swap 이미지
                    rec("H", layout, layout, p, swapped, pair)    # 원본 이미지 + 상상한 swap
                    rec("R", layout, layout, p, layout, pair)     # 원본 이미지 + 원본 질문

    tag = "fixed" if fixed_only else "full"
    qa_path = out_dir / f"qa_{tag}.jsonl"
    with open(qa_path, "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    counts = {c: sum(r["condition"] == c for r in records) for c in "OVHR"}
    h_aff = sum(r["condition"] == "H" and r["affected"] for r in records)
    print(f"[generate] {len(assignments)} assignments, {len(layouts) * len(assignments)} images -> {out_dir}")
    print(f"[generate] QA {len(records)} {counts} (H affected={h_aff}) -> {qa_path}")
    return records


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--fixed-only", action="store_true", help="Fixed-Color Subset만 생성 (180 QA)")
    args = ap.parse_args()
    build(load_config(args.config), fixed_only=args.fixed_only)


if __name__ == "__main__":
    main()
