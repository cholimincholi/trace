"""Physically reorganize eval_results/ into model → dataset hierarchy."""

import shutil
import os
from pathlib import Path

BASE = Path("/home/irteam/Qwen2Audio-GRPO/eval_results")

# (src_relative_to_BASE, dst_relative_to_BASE)
# src is moved to dst; parent dirs created automatically
MOVES = [
    # ── base model ──────────────────────────────────────────────────
    ("mmau_base",                       "base/mmau"),
    ("mmau_base_nothink",               "base/mmau_nothink"),
    ("mmau_base_r1aqa",                 "base_r1aqa/mmau"),
    ("avqa/sft_cot_5k",                 "sft_cot_5k/avqa"),

    # ── SFT 5k ──────────────────────────────────────────────────────
    ("cm_test/sft_cot_5k",              "sft_cot_5k/cm_test"),
    ("sft_5k",                          "sft_cot_5k/cm_test_old"),

    # ── SFT ans 5k ──────────────────────────────────────────────────
    ("cm_test/sft_ans_5k",              "sft_ans_5k/cm_test"),

    # ── SFT 15k ─────────────────────────────────────────────────────
    ("cm_test/sft_cot_15k",             "sft_cot_15k/cm_test"),
    ("cm_test/sft_cot_15k_500tok",      "sft_cot_15k/cm_test_500tok"),
    ("sft_15k",                         "sft_cot_15k/cm_test_old"),

    # ── SFT 100k ────────────────────────────────────────────────────
    ("cm_test/sft_cot_100k",            "sft_cot_100k/cm_test"),
    ("cm_test/sft_cot_100k_500tok",     "sft_cot_100k/cm_test_500tok"),

    # ── SFT 100k compact ────────────────────────────────────────────
    ("cm_test/sft_cot_100k_compact",         "sft_cot_100k_compact/cm_test"),
    ("cm_test/sft_cot_100k_compact_500tok",  "sft_cot_100k_compact/cm_test_500tok"),
    ("cm_test/sft_cot_100k_compact_lr1e5",   "sft_cot_100k_compact/cm_test_lr1e5"),
    ("unav100/sft_cot_100k_compact",         "sft_cot_100k_compact/unav100"),

    # ── SFT 42k ─────────────────────────────────────────────────────
    ("mmau_sft42k",                     "sft_42k/mmau"),
    ("mmau_sft42k_nothink",             "sft_42k/mmau_nothink"),
    ("mmau_sft42k_notag",               "sft_42k/mmau_notag"),
    # sft_joint_42k handled specially below (can't move into itself)

    # ── SFT 57k ─────────────────────────────────────────────────────
    ("mmau_sft57k",                     "sft_57k/mmau"),
    ("mmau_sft57k_nothink",             "sft_57k/mmau_nothink"),
    ("mmau_timeline_57k",               "sft_timeline_57k/mmau"),

    # ── SFT AVQA 27k ────────────────────────────────────────────────
    ("mmau_sft_avqa27k",                "sft_avqa27k/mmau"),
    ("mmau_sft_avqa27k_notag",          "sft_avqa27k/mmau_notag"),

    # ── GRPO 5k ─────────────────────────────────────────────────────
    ("mmau_grpo5k",                     "grpo_5k/mmau"),
    ("cm_test/grpo_5k_full",            "grpo_5k/cm_test"),
    ("grpo_5k_full",                    "grpo_5k/cm_test_old"),
    ("timeline/grpo_5k",                "grpo_5k/timeline"),

    # ── GRPO 15k ────────────────────────────────────────────────────
    ("cm_test/grpo_15k_full",           "grpo_15k/cm_test"),
    ("grpo_15k_full",                   "grpo_15k/cm_test_old"),
    ("timeline/grpo_15k",               "grpo_15k/timeline"),

    # ── GRPO 42k ────────────────────────────────────────────────────
    ("mmau_grpo42k",                    "grpo_42k/mmau"),
    ("mmau_grpo42k_nothink",            "grpo_42k/mmau_nothink"),
    ("mmau_grpo_base_42k_lora",         "grpo_42k_lora/mmau"),

    # ── GRPO AVQA lora ──────────────────────────────────────────────
    ("mmau_grpo_base_avqa_lora",        "grpo_avqa_lora/mmau"),

    # ── GRPO R1-AQA ─────────────────────────────────────────────────
    ("mmau_grpo_r1aqa_think",           "grpo_r1aqa/mmau"),
    ("mmau_grpo_r1aqa_think_full",      "grpo_r1aqa_full/mmau"),
    ("mmau_grpo_r1aqa_think_v2",        "grpo_r1aqa_v2/mmau"),
    ("mmau_grpo_r1aqa_think_v3",        "grpo_r1aqa_v3/mmau"),

    # ── GRPO timeline 57k ───────────────────────────────────────────
    ("cm_test/grpo_timeline_57k",       "grpo_timeline_57k/cm_test"),

    # ── R1-AQA official ─────────────────────────────────────────────
    ("mmau_r1aqa_official",             "r1aqa_official/mmau"),
    ("mmau_r1aqa_official_v2",          "r1aqa_official_v2/mmau"),

    # ── legacy / misc ───────────────────────────────────────────────
    ("mmau",                            "_legacy/mmau_scripts"),
    ("raw",                             "_legacy/raw"),
    ("sft",                             "_legacy/sft"),
    ("avqa_captioning",                 "_legacy/avqa_captioning"),
]

# Items to keep in place (no move needed, or already correct)
KEEP = {"organized", "cm_test", "sft_ans_5k", "unav100", "timeline", "avqa"}


def move(src: Path, dst: Path):
    if not src.exists():
        print(f"  [SKIP] {src.relative_to(BASE)} — not found")
        return
    if dst.exists():
        print(f"  [SKIP] {src.relative_to(BASE)} → dst already exists: {dst.relative_to(BASE)}")
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(src), str(dst))
    print(f"  [MOVE] {src.relative_to(BASE)}  →  {dst.relative_to(BASE)}")


def cleanup_empty_dirs():
    """Remove empty directories left behind."""
    for d in sorted(BASE.rglob("*"), reverse=True):
        if d.is_dir() and not any(d.iterdir()):
            d.rmdir()
            print(f"  [RMDIR] {d.relative_to(BASE)}")


def move_png_files():
    for png in BASE.glob("*.png"):
        dst = BASE / "_legacy" / png.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(png), str(dst))
        print(f"  [MOVE] {png.name}  →  _legacy/{png.name}")

def move_log_files():
    for f in BASE.glob("*.log"):
        dst = BASE / "_legacy" / f.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(f), str(dst))
        print(f"  [MOVE] {f.name}  →  _legacy/{f.name}")


def inline_restructure(dir_path: Path, subdir_name: str):
    """Move all contents of dir_path into dir_path/subdir_name."""
    dst = dir_path / subdir_name
    if dst.exists():
        print(f"  [SKIP] {dir_path.relative_to(BASE)}/{subdir_name} — already exists")
        return
    # Move to temp first
    tmp = BASE / f"_tmp_{dir_path.name}"
    shutil.move(str(dir_path), str(tmp))
    dst_final = dir_path / subdir_name
    dir_path.mkdir(parents=True, exist_ok=True)
    shutil.move(str(tmp), str(dst_final))
    print(f"  [RESTRUCTURE] {dir_path.relative_to(BASE)}/* → {dir_path.relative_to(BASE)}/{subdir_name}/")


def main():
    print("=== Moving directories ===")
    for src_rel, dst_rel in MOVES:
        src = BASE / src_rel
        dst = BASE / dst_rel
        move(src, dst)

    print("\n=== In-place restructure ===")
    inline_restructure(BASE / "sft_joint_42k", "cm_test")

    print("\n=== Moving PNG/log files ===")
    move_png_files()
    move_log_files()

    print("\n=== Removing empty dirs ===")
    cleanup_empty_dirs()

    print("\n=== Final structure ===")
    for item in sorted(BASE.iterdir()):
        if item.is_dir():
            subdirs = [s.name for s in sorted(item.iterdir()) if s.is_dir()]
            print(f"  {item.name}/  [{', '.join(subdirs)}]")
        else:
            print(f"  {item.name}")


if __name__ == "__main__":
    main()
