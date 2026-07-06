"""Re-parse TREA results with improved parser that handles span-from-answer → think-event mapping."""
import json, re, sys
from collections import Counter


def tokenize(text):
    return set(re.findall(r"\b\w+\b", text.lower()))


_CONNECTOR = {'the', 'and', 'with', 'this', 'that', 'a', 'an', 'of', 'in', 'on', 'at', 'is', 'are', 'was'}


def meaningful_tokens(text):
    return {t for t in tokenize(text) if len(t) >= 3 and t not in _CONNECTOR}


def parse_answer_v2(response, choices):
    """Improved parser:
    1. <answer> as letter
    2. <answer> as exact choice text (token match)
    3. <answer> as span X-Y → find event in think → match to choice (semantic)
    4. Fallback: choice substring with most specific match
    """
    # Step 1: extract candidate from <answer>
    m = re.search(r"<answer>\s*(.*?)\s*</answer>", response, re.DOTALL)
    candidate = m.group(1).strip() if m else ""

    # Step 1a: letter
    if candidate:
        lm = re.search(r"^\(?\s*([A-D])\s*[\)\.]?\s*$", candidate.strip(), re.IGNORECASE)
        if lm:
            return ord(lm.group(1).upper()) - ord("A"), "letter"

    # Step 2: token match in <answer>
    cand_tokens = tokenize(candidate)
    if cand_tokens:
        best_match = -1
        best_score = 0
        for i, choice in enumerate(choices):
            ch_tokens = meaningful_tokens(choice)
            if not ch_tokens:
                continue
            # All meaningful choice tokens must appear in candidate
            if ch_tokens.issubset(cand_tokens):
                # Score = exclusivity (not overlapping with other choices)
                other_unique = set()
                for j, other in enumerate(choices):
                    if i == j: continue
                    other_unique |= (meaningful_tokens(other) - ch_tokens)
                if not (other_unique & cand_tokens):
                    score = len(ch_tokens)
                    if score > best_score:
                        best_score = score
                        best_match = i
        if best_match >= 0:
            return best_match, "answer_token_match"

    # Step 3: span → think event → choice
    span_match = re.match(r"^([\d.]+)\s*to\s*([\d.]+)\.?\s*$", candidate.strip())
    if span_match:
        try:
            span_start = float(span_match.group(1))
            span_end = float(span_match.group(2))
        except ValueError:
            span_start, span_end = None, None
        if span_start is not None:
            think_match = re.search(r"<think>(.*?)</think>", response, re.DOTALL)
            if think_match:
                think_body = think_match.group(1)
                # Find events: "X.XX-Y.YY s: caption."
                events = re.findall(
                    r"(\d+\.?\d*)\s*-\s*(\d+\.?\d*)\s*s\s*:\s*([^.]+)(?:\.|$)",
                    think_body
                )
                # Find event with best overlap to <answer> span
                best_cap = None
                best_overlap = 0
                for ev_start, ev_end, cap in events:
                    try:
                        es, ee = float(ev_start), float(ev_end)
                    except ValueError:
                        continue
                    ov = max(0.0, min(ee, span_end) - max(es, span_start))
                    if ov > best_overlap:
                        best_overlap = ov
                        best_cap = cap.strip()
                if best_cap:
                    ev_tokens = meaningful_tokens(best_cap)
                    # Find choice with max meaningful token overlap
                    best_choice = -1
                    best_count = 0
                    for i, ch in enumerate(choices):
                        ch_tokens = meaningful_tokens(ch)
                        common = len(ch_tokens & ev_tokens)
                        if common > best_count:
                            best_count = common
                            best_choice = i
                    if best_choice >= 0:
                        return best_choice, "span_to_event_match"

    # Step 4: Fallback — substring match, prefer LAST occurrence (more recent in reasoning)
    response_lower = response.lower()
    last_positions = {}
    for i, choice in enumerate(choices):
        c_low = choice.lower().strip()
        if c_low and c_low in response_lower:
            last_positions[i] = response_lower.rfind(c_low)
    if last_positions:
        best_i = max(last_positions.items(), key=lambda x: x[1])[0]
        return best_i, "fallback_substring_last"

    return -1, "no_match"


def reparse_file(input_path, choices_key="choices", response_key=None):
    """Re-parse a list of records. If response_key is None, try think+answer reconstruction."""
    data = json.load(open(input_path))
    results = []
    method_counter = Counter()
    for r in data:
        # Build response string
        if response_key:
            response = r.get(response_key, "")
        else:
            response = ""
            if "think" in r:
                response += f"<think>\n{r['think']}\n</think>\n"
            if r.get("answer_tag"):
                response += f"<answer>{r['answer_tag']}</answer>"
        new_pred, method = parse_answer_v2(response, r[choices_key])
        method_counter[method] += 1
        nr = dict(r)
        nr["pred_idx_v2"] = new_pred
        nr["parse_method_v2"] = method
        nr["pred_text_v2"] = r[choices_key][new_pred] if 0 <= new_pred < 4 else "<no_match>"
        nr["correct_v2"] = new_pred == r["gt_idx"]
        results.append(nr)
    return results, method_counter


if __name__ == "__main__":
    # Re-parse think SFT 30 samples
    print("=== Think SFT (30 samples per subtask) ===")
    think_recs, think_methods = reparse_file(
        "/home1/irteam/Qwen2Audio-GRPO/eval_results/trea_think_analysis.json"
    )
    print(f"Methods used: {dict(think_methods)}")
    # Per-subtask acc
    for st in ['order', 'count', 'duration']:
        sub = [r for r in think_recs if r['subtask'] == st]
        v1_acc = sum(1 for r in sub if r['correct']) / len(sub) * 100
        v2_acc = sum(1 for r in sub if r['correct_v2']) / len(sub) * 100
        print(f"  {st:10s}: v1={v1_acc:.1f}% → v2={v2_acc:.1f}%  (Δ={v2_acc-v1_acc:+.1f})")
    v1 = sum(1 for r in think_recs if r['correct']) / len(think_recs) * 100
    v2 = sum(1 for r in think_recs if r['correct_v2']) / len(think_recs) * 100
    print(f"  Overall: v1={v1:.1f}% → v2={v2:.1f}%")
    json.dump(think_recs, open("/home1/irteam/Qwen2Audio-GRPO/eval_results/trea_think_v2.json", "w"), indent=2, ensure_ascii=False)

    # Re-parse Raw 600 samples
    print("\n=== Raw Qwen2-Audio (600 samples) ===")
    # Raw has different field structure — has "response" field
    raw_data = json.load(open("/home1/irteam/Qwen2Audio-GRPO/eval_results/trea_raw_full/all_results.json"))
    raw_recs = []
    raw_methods = Counter()
    # Need to add correct_idx if not present
    for r in raw_data:
        resp = r.get("response", "")
        new_pred, method = parse_answer_v2(resp, r["choices"])
        raw_methods[method] += 1
        nr = dict(r)
        nr["pred_idx_v2"] = new_pred
        nr["parse_method_v2"] = method
        nr["pred_text_v2"] = r["choices"][new_pred] if 0 <= new_pred < 4 else "<no_match>"
        nr["correct_v2"] = new_pred == r["correct_idx"]
        raw_recs.append(nr)
    print(f"Methods used: {dict(raw_methods)}")
    for st in ['order', 'count', 'duration']:
        sub = [r for r in raw_recs if r['subtask'] == st]
        v1_acc = sum(1 for r in sub if r['correct']) / len(sub) * 100
        v2_acc = sum(1 for r in sub if r['correct_v2']) / len(sub) * 100
        print(f"  {st:10s}: v1={v1_acc:.1f}% → v2={v2_acc:.1f}%  (Δ={v2_acc-v1_acc:+.1f})")
    v1 = sum(1 for r in raw_recs if r['correct']) / len(raw_recs) * 100
    v2 = sum(1 for r in raw_recs if r['correct_v2']) / len(raw_recs) * 100
    print(f"  Overall: v1={v1:.1f}% → v2={v2:.1f}%")
    json.dump(raw_recs, open("/home1/irteam/Qwen2Audio-GRPO/eval_results/trea_raw_v2.json", "w"), indent=2, ensure_ascii=False)
