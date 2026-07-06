"""Aggregate TREA baselines from eval_results/baseline_*/trea/summary.json into a single table.

Reads:
  - baseline_qwen2audio    (Qwen2-Audio-Instruct) -- if present
  - baseline_qwen25omni   (Qwen2.5-Omni-7B)
  - baseline_qwen3omni    (Qwen3-Omni-30B)
  - baseline_af2          (Audio Flamingo 2, 3B)
  - baseline_salmonn      (SALMONN-7B)
  - baseline_gama         (GAMA) -- skipped, requires Google Drive
  - baseline_desta25      (DeSTA2.5-Audio-Llama-3.1-8B)
  - baseline_paper_final  (Our full model)
  - baseline_raw          (raw Qwen2-Audio)

Prints a markdown table.
"""
import os
import json

RESULTS_DIR = "/home1/irteam/Qwen2Audio-GRPO/eval_results"

MODELS = [
    ("Raw Qwen2-Audio (7B)",       "baseline_raw/trea"),
    ("Qwen2.5-Omni (7B)",          "baseline_qwen25omni/trea"),
    ("Qwen3-Omni-30B (MoE)",       "baseline_qwen3omni/trea"),
    ("Audio Flamingo 2 (3B)",      "baseline_af2/trea"),
    ("SALMONN-7B",                 "baseline_salmonn/trea"),
    ("SALMONN-13B (official)",     "baseline_salmonn13b/trea"),
    ("DeSTA2.5-Audio (8B)",        "baseline_desta25/trea"),
    ("Ours SFT-only (7B)",         "baseline_sft_only/trea"),
    ("Ours GRA+TCRR (7B)",         "baseline_paper_final/trea"),
]


def load_summary(rel_path):
    """Prefer summary_reparsed.json (improved parser) > per-subtask JSONs > summary.json."""
    base = os.path.join(RESULTS_DIR, rel_path)
    if not os.path.isdir(base):
        return None
    # 1) reparsed
    rp = os.path.join(base, "summary_reparsed.json")
    if os.path.exists(rp):
        try:
            return json.load(open(rp))
        except Exception:
            pass
    # 2) per-subtask JSONs (handles mid-run state)
    out = {}
    for sub in ("order", "count", "duration"):
        per = os.path.join(base, f"{sub}_results.json")
        if os.path.exists(per):
            try:
                rows = json.load(open(per))
                n = len(rows)
                if n > 0:
                    correct = sum(1 for r in rows if r.get("correct"))
                    out[sub] = {"n": n, "acc": correct / n,
                                "no_match": sum(1 for r in rows if r.get("pred_idx", -1) == -1)}
            except Exception:
                pass
    if out:
        total_n = sum(v["n"] for v in out.values())
        total_correct = sum(int(v["acc"] * v["n"]) for v in out.values())
        out["overall"] = {"n": total_n, "acc": total_correct / total_n if total_n else 0.0}
        return out
    # 3) fallback to summary.json
    spath = os.path.join(base, "summary.json")
    if os.path.exists(spath):
        try:
            return json.load(open(spath))
        except Exception:
            return None
    return None


def fmt(v):
    return f"{v*100:.2f}" if v is not None else "—"


def main():
    rows = []
    for name, rel in MODELS:
        s = load_summary(rel)
        if s is None:
            rows.append((name, None, None, None, None, "[not run]"))
            continue
        order = s.get("order", {}).get("acc")
        count = s.get("count", {}).get("acc")
        dur   = s.get("duration", {}).get("acc")
        ovr   = s.get("overall", {}).get("acc")
        n = s.get("overall", {}).get("n", "")
        rows.append((name, order, count, dur, ovr, f"n={n}"))

    print()
    print("## Markdown")
    print()
    print("| Model | Order | Count | Duration | Overall | Note |")
    print("|---|---|---|---|---|---|")
    for name, o, c, d, ovr, note in rows:
        print(f"| {name} | {fmt(o)} | {fmt(c)} | {fmt(d)} | {fmt(ovr)} | {note} |")
    print()
    print("## LaTeX rows (for TREA baseline table)")
    print()
    print(r"% Method & Order & Count & Duration & Overall \\")
    for name, o, c, d, ovr, note in rows:
        # Escape & in name not needed since names don't contain &; just sanitize
        clean = name.replace("&", r"\&")
        if any(x is None for x in (o, c, d, ovr)):
            print(f"% {clean} -- not available")
            continue
        print(f"{clean} & {o*100:.2f} & {c*100:.2f} & {d*100:.2f} & {ovr*100:.2f} \\\\")
    print()


if __name__ == "__main__":
    main()
