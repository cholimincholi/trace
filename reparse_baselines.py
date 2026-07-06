"""Improved TREA parser and reparse for all baseline_*/trea results.

Improvements over original parser:
1. Number-word -> digit ("three" -> "3") for count subtask
2. Light stemming: 'sneeze' matches 'sneezing' (also 'cough'/'coughing', 'laugh'/'laughing', etc.)
3. Verbose-output disambiguation: if a response contains MANY choice tokens, prefer the one
   that appears most often AND in the <answer> tag region.
4. Falls through to original parser if all else fails.

Note: needs the source TREA CSVs to look up choices, since the baseline result JSONs
don't always store them.
"""
import os, re, json, csv, sys
from collections import Counter

TREA_DIR = "/home1/irteam/Qwen2Audio-GRPO/_DATASETS/TREA/TREA_dataset"
RESULTS_DIR = "/home1/irteam/Qwen2Audio-GRPO/eval_results"

WORD_TO_DIGIT = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
    "ten": "10",
}

# crude stems: strip these suffixes when normalizing
SUFFIXES = ("ing", "ies", "ied", "ed", "es", "s")


def _stem(tok):
    """Return a light stem: 'sneezing' -> 'sneez', 'sneezes' -> 'sneez', 'sneeze' -> 'sneez'."""
    t = tok.lower()
    # remove trailing 'e' first so 'sneeze' -> 'sneez' matches 'sneezing' after stripping 'ing'
    for suf in SUFFIXES:
        if len(t) > len(suf) + 2 and t.endswith(suf):
            return t[: -len(suf)]
    if len(t) > 3 and t.endswith("e"):
        return t[:-1]
    return t


def _norm_text(text):
    text = re.sub(r"[_,'\"\.\!\?]+", " ", text.lower())
    return text


def _tokenize_stems(text):
    text = _norm_text(text)
    toks = re.findall(r"\b\w+\b", text)
    # filter very short and common stopwords
    stop = {"the", "a", "an", "and", "or", "of", "is", "to", "in", "on", "at", "for", "as", "be"}
    out = set()
    for t in toks:
        if t in stop:
            continue
        # number-word -> digit
        if t in WORD_TO_DIGIT:
            out.add(WORD_TO_DIGIT[t])
            continue
        out.add(_stem(t))
    return out


def parse_mcq_improved(response, choices):
    """Returns (pred_idx, parse_path) where parse_path is debug string."""
    # 1) Extract <answer> if present
    m = re.search(r"<answer>\s*(.*?)\s*</answer>", response, re.DOTALL)
    answer_region = m.group(1).strip() if m else response.strip()

    # 2) Letter A-D
    lm = re.search(r"^\(?\s*([A-D])\s*[\)\.]?\s*$", answer_region.strip(), re.IGNORECASE)
    if lm:
        return ord(lm.group(1).upper()) - ord("A"), "letter"

    # 3) Build stemmed token sets
    cand_tokens = _tokenize_stems(answer_region)
    if not cand_tokens:
        return -1, "empty"

    choice_tokens = [_tokenize_stems(c) for c in choices]
    # if any choice is just a digit, also expand number-word -> digit in cand
    # already done in _tokenize_stems

    # 4) Exact stem-set match
    for i, ct in enumerate(choice_tokens):
        if ct and ct == cand_tokens:
            return i, "exact_set"

    # 5) Strict subset (all choice tokens present in candidate) with no overlap from others
    matches = []
    for i, ct in enumerate(choice_tokens):
        if not ct:
            continue
        if ct.issubset(cand_tokens):
            other_unique_overlap = False
            for j, ot in enumerate(choice_tokens):
                if i == j:
                    continue
                # check tokens unique to other choice
                other_only = ot - ct
                if other_only & cand_tokens:
                    other_unique_overlap = True
                    break
            if not other_unique_overlap:
                matches.append(i)
    if len(matches) == 1:
        return matches[0], "subset_unique"
    if len(matches) > 1:
        # disambiguate by which choice's tokens appear MORE in answer
        # use raw token counts (with stems) over answer_region
        norm = _norm_text(answer_region)
        toks = re.findall(r"\b\w+\b", norm)
        stems = [_stem(t) if t not in WORD_TO_DIGIT else WORD_TO_DIGIT[t] for t in toks]
        counts = Counter(stems)
        scored = []
        for i in matches:
            scored.append((sum(counts.get(t, 0) for t in choice_tokens[i]), i))
        scored.sort(reverse=True)
        return scored[0][1], "subset_disambig_count"

    # 6) Fuzzy: any choice token (stem) appears
    fuzzy = []
    for i, ct in enumerate(choice_tokens):
        hits = sum(1 for t in ct if t in cand_tokens)
        if hits > 0:
            fuzzy.append((hits, len(ct), i))
    if fuzzy:
        # prefer choice with most token hits, tie -> smaller choice
        fuzzy.sort(key=lambda x: (-x[0], x[1]))
        # only return if best is strictly better than 2nd best
        if len(fuzzy) == 1 or fuzzy[0][0] > fuzzy[1][0]:
            return fuzzy[0][2], "fuzzy_best"

    # 7) Substring fallback in full response (lower-case)
    resp_low = response.lower()
    sub_matches = []
    for i, c in enumerate(choices):
        cl = c.lower().strip()
        if cl and cl in resp_low:
            sub_matches.append((len(cl), i))
    if sub_matches:
        sub_matches.sort(reverse=True)
        return sub_matches[0][1], "substring"

    return -1, "none"


def load_choices_by_subtask(subtask):
    """Returns three lookups over the TREA CSV:
      by_id: id -> entry
      by_q_path: (question, audio_basename) -> entry
      by_q_gt: (question, correct_idx) -> list of entries  (used as last-resort fallback)"""
    csv_path = os.path.join(TREA_DIR, subtask, f"{subtask}.csv")
    by_id = {}
    by_q_path = {}
    by_q_gt = {}
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            choices = [row["optionA"], row["optionB"], row["optionC"], row["optionD"]]
            correct_letter = row["correct"].strip().upper()
            correct_idx = ord(correct_letter) - ord("A")
            entry = {"choices": choices, "correct_idx": correct_idx, "audio_path": row.get("audio_path", "")}
            by_id[row.get("id", "")] = entry
            by_q_path[(row["question"], os.path.basename(row.get("audio_path", "")))] = entry
            by_q_gt.setdefault((row["question"], correct_idx), []).append(entry)
    return by_id, by_q_path, by_q_gt


def reparse_one(baseline_dir):
    """Reparse all *_results.json under baseline_dir. Returns new summary dict."""
    out_summary = {}
    total_n = 0
    total_correct = 0
    for sub in ("order", "count", "duration"):
        path = os.path.join(baseline_dir, f"{sub}_results.json")
        if not os.path.exists(path):
            continue
        try:
            rows = json.load(open(path))
        except Exception:
            continue
        if not rows:
            continue
        # load choices from source CSV
        by_id, by_q_path, by_q_gt = load_choices_by_subtask(sub)
        # track which (Q, gt_idx) entries have been consumed for sequential disambiguation
        consumed = {}

        correct = 0
        no_match = 0
        n = 0
        for r in rows:
            # try to obtain choices: prefer stored, else lookup by id or by (Q, audio basename)
            choices = r.get("choices")
            gt_idx = r.get("gt_idx", r.get("correct_idx"))
            if not choices:
                rid = r.get("id", "")
                entry = by_id.get(rid)
                if entry is None:
                    # try by question + audio basename
                    audio_path = r.get("audio_path", "")
                    qkey = (r.get("Q", r.get("question", "")), os.path.basename(audio_path))
                    entry = by_q_path.get(qkey)
                if entry is None and gt_idx is not None:
                    # use (Q, gt_idx) lookup, consuming entries in CSV order
                    qg = (r.get("Q", r.get("question", "")), gt_idx)
                    candidates = by_q_gt.get(qg, [])
                    idx = consumed.get(qg, 0)
                    if idx < len(candidates):
                        entry = candidates[idx]
                        consumed[qg] = idx + 1
                if entry is None:
                    continue
                choices = entry["choices"]
                if gt_idx is None:
                    gt_idx = entry["correct_idx"]
            if gt_idx is None or choices is None:
                continue
            raw = r.get("raw_output") or r.get("response") or ""
            old_pred = r.get("pred_idx", -1)
            # Only re-attempt parsing for samples that previously failed (pred_idx == -1)
            # to ensure we never regress.
            if old_pred == -1:
                pred_idx, _path = parse_mcq_improved(raw, choices)
            else:
                pred_idx, _path = old_pred, "kept_old"
            r["pred_idx_new"] = pred_idx
            r["correct_new"] = (pred_idx == gt_idx)
            r["parse_path"] = _path
            if pred_idx == -1:
                no_match += 1
            elif pred_idx == gt_idx:
                correct += 1
            n += 1
        acc = correct / n if n else 0.0
        out_summary[sub] = {"n": n, "acc": acc, "no_match": no_match}
        total_n += n
        total_correct += correct
        # save reparse-augmented file
        out_path = os.path.join(baseline_dir, f"{sub}_results_reparsed.json")
        json.dump(rows, open(out_path, "w"), indent=2, ensure_ascii=False)
    out_summary["overall"] = {"n": total_n, "acc": total_correct / total_n if total_n else 0.0}
    json.dump(out_summary, open(os.path.join(baseline_dir, "summary_reparsed.json"), "w"), indent=2)
    return out_summary


def main():
    baselines = sorted(
        d for d in os.listdir(RESULTS_DIR)
        if d.startswith("baseline_") and os.path.isdir(os.path.join(RESULTS_DIR, d, "trea"))
    )
    print(f"Reparsing {len(baselines)} baselines:")
    print()
    print("| Model | Order | Count | Duration | Overall | n | Δ vs old |")
    print("|---|---|---|---|---|---|---|")
    for name in baselines:
        base = os.path.join(RESULTS_DIR, name, "trea")
        summary = reparse_one(base)
        # compare against old summary
        old = None
        old_path = os.path.join(base, "summary.json")
        if os.path.exists(old_path):
            try:
                old = json.load(open(old_path))
            except Exception:
                pass
        old_overall = (old.get("overall", {}).get("acc") if old else None)
        new_overall = summary["overall"]["acc"]
        delta = (new_overall - old_overall) * 100 if old_overall is not None else None
        delta_str = f"{delta:+.2f}" if delta is not None else "—"
        def f(d): return f"{d:.2f}" if d is not None else "—"
        o = summary.get("order", {}).get("acc", 0) * 100
        c = summary.get("count", {}).get("acc", 0) * 100
        du = summary.get("duration", {}).get("acc", 0) * 100
        ov = new_overall * 100
        print(f"| {name} | {f(o)} | {f(c)} | {f(du)} | {f(ov)} | {summary['overall']['n']} | {delta_str} |")
    print()


if __name__ == "__main__":
    main()
