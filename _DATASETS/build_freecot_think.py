#!/usr/bin/env python3
"""Build the FREE-CoT cold-start SFT data for the 3-arm ablation.

3-arm: no-think / free-CoT / timeline-think. All three share the SAME joint
SFT data (TAG grounding + TAR reasoning), identical Q/answer; they differ ONLY
in the reasoning <think>:
  - no-think      : joint_tag10_tar10_1to1_nothink.json   (<think> removed)
  - timeline-think: joint_tag10_tar10_1to1.json           (<think> = grounded timeline)
  - free-CoT      : joint_tag10_tar10_1to1_freecot.json   (<think> = prose reasoning, THIS)

Fairness principle: derive the free-CoT <think> deterministically FROM the gold
timeline <think> (same event set, same answer). We strip the explicit temporal
grounding (numeric timestamps + structured "s-e s: cap." list) and re-express the
SAME events as natural-language reasoning. Event ORDER is preserved in prose
(removing it would make ordering/position unanswerable -> unfair the other way);
only the explicit grounded-timeline STRUCTURE is removed. This isolates exactly
the variable the paper ablates: "explicit timeline in <think>" vs "free reasoning
in <think>", with no extra LLM (deterministic, transparent -> no authored-rationale
credibility confound).

Grounding (TAG) samples are passed through unchanged (they have no <think>).
"""
import argparse
import json
import re

SRC = "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/Fair_nested/joint_tag10_tar10_1to1.json"
DST = "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/Fair_nested/joint_tag10_tar10_1to1_freecot.json"

TL_LINE = re.compile(r"(\d+(?:\.\d+)?)-(\d+(?:\.\d+)?)s:\s*(.+?)\.(?=\s|$)")
THINK_RE = re.compile(r"<think>\s*(.*?)\s*</think>", re.S)
ANSWER_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.S)


def parse_timeline(think_text):
    """Return ordered list of (start, end, caption) from a timeline <think>."""
    m = THINK_RE.search(think_text)
    body = m.group(1) if m else think_text
    out = []
    for s, e, cap in TL_LINE.findall(body):
        out.append((float(s), float(e), cap.strip()))
    return out


def _dedup_ordered(caps):
    """Unique captions preserving first-appearance order."""
    seen, out = set(), []
    for c in caps:
        if c not in seen:
            seen.add(c)
            out.append(c)
    return out


def _join_sequence(caps):
    """'A; then B; then C' prose."""
    if not caps:
        return ""
    if len(caps) == 1:
        return caps[0]
    return caps[0] + "".join(f"; then {c}" for c in caps[1:])


def _ref_from_ordering_q(Q):
    """Extract (relation, ref_caption) from an ordering MCQ question."""
    rel = "after" if re.search(r"\bafter\b", Q, re.I) else "before"
    m = re.search(r"'([^']+)'", Q)
    ref = m.group(1) if m else None
    return rel, ref


_ORDINALS = ["first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth"]


def _ordinal_from_position_q(Q):
    for i, w in enumerate(_ORDINALS):
        if re.search(rf"\b{w}\b", Q, re.I):
            return w
    if re.search(r"\blast\b", Q, re.I):
        return "last"
    return None


def freecot_think(subtask, Q, events, answer):
    """Build prose <think> from gold events + answer. No timestamps."""
    caps = [c for _, _, c in events]
    uniq = _dedup_ordered(caps)
    seq = _join_sequence(uniq)
    seq_all = _join_sequence(caps)  # full segment list (no dedup), parallels timeline

    if subtask == "ordering":
        rel, ref = _ref_from_ordering_q(Q)
        body = (f"Going through the audio in order of appearance, the sounds I hear are: "
                f"{seq}. Locating '{ref}' in that sequence, the sound heard right "
                f"{rel} it is '{answer}'.")
    elif subtask == "position":
        ordn = _ordinal_from_position_q(Q) or "first"
        enum = "; ".join(f"{i+1}) {c}" for i, c in enumerate(uniq))
        body = (f"Listening from the start, the sound events occur in this order: {enum}. "
                f"Counting to the {ordn} one, that is '{answer}'.")
    elif subtask == "duration":
        which = "shortest" if re.search(r"\bshort", Q, re.I) else "longest"
        body = (f"The audio contains these sounds: {seq}. Comparing how long each one is "
                f"sustained, the sound that lasts the {which} time is '{answer}'.")
    elif subtask == "counting_distinct":
        # Walk the FULL segment list in order (parallels the timeline, which lists
        # every segment), then conclude the distinct-type count. Scales with the
        # number of segments (bounded like the timeline), not with the answer value.
        body = (f"Going through the audio in order, the sounds I hear are: {seq_all}. "
                f"Grouping these by sound type and counting the distinct types among "
                f"them, there are {answer}.")
    elif subtask == "counting_instance":
        m = re.search(r"'([^']+)'", Q)
        tgt = m.group(1) if m else "the queried sound"
        # List every segment in order, then tally the target's occurrences. No
        # per-occurrence "first/second/..." enumeration (awkward for high counts);
        # the segment walk is bounded by the number of events, same as the timeline.
        body = (f"Going through the audio in order, the sounds I hear are: {seq_all}. "
                f"Tracking how many of these are '{tgt}', I count it being heard "
                f"{answer} time(s).")
    elif subtask == "presence":
        is_yes = answer.strip().lower().startswith("yes")
        m = re.search(r"'([^']+)'", Q)
        tgt = m.group(1) if m else "the queried sound"
        present_phrase = "is" if is_yes else "is not"
        body = (f"The sounds I can identify in the audio are: {seq}. Checking whether "
                f"'{tgt}' is among them, it {present_phrase} present, so the answer is "
                f"'{answer}'.")
    else:
        body = f"The audio contains: {seq}. The answer is '{answer}'."
    return f"<think>\n{body}\n</think>"


def convert_item(it):
    """Return new item with free-CoT <think>; non-reasoning passed through."""
    task = it.get("task", "")
    if not task.startswith("reasoning_"):
        return it, "passthrough"
    text = it.get("text", "")
    events = parse_timeline(text)
    am = ANSWER_RE.search(text)
    answer = am.group(1).strip() if am else it.get("correct", "")
    if not events or not answer:
        return it, "skip_noparse"
    new = dict(it)
    think = freecot_think(it.get("subtask", ""), it.get("Q", ""), events, answer)
    new["text"] = f"{think}\n<answer>{answer}</answer>"
    return new, "converted"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true", help="write DST (default: preview only)")
    ap.add_argument("--n-preview", type=int, default=2)
    args = ap.parse_args()

    data = json.load(open(SRC))
    items = data["annotation"] if isinstance(data, dict) and "annotation" in data else data

    from collections import Counter, defaultdict
    stats = Counter()
    samples = defaultdict(list)
    out_items = []
    for it in items:
        new, status = convert_item(it)
        stats[status] += 1
        out_items.append(new)
        if status == "converted" and len(samples[it.get("subtask")]) < args.n_preview:
            samples[it.get("subtask")].append((it, new))

    print("status:", dict(stats))
    for st, exs in samples.items():
        for old, new in exs:
            print(f"\n==== subtask={st}")
            print("  Q        :", old["Q"][:150])
            print("  TIMELINE :", repr(old["text"][:280]))
            print("  FREE-CoT :", repr(new["text"][:340]))

    if args.write:
        if isinstance(data, dict) and "annotation" in data:
            data["annotation"] = out_items
            json.dump(data, open(DST, "w"), ensure_ascii=False, indent=2)
        else:
            json.dump(out_items, open(DST, "w"), ensure_ascii=False, indent=2)
        print(f"\nWROTE {len(out_items)} items -> {DST}")
    else:
        print("\n[preview only] re-run with --write to save")


if __name__ == "__main__":
    main()
