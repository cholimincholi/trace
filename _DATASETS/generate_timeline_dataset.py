"""
Generate unified dataset with <timeline><think><answer> format.

Step 1: Convert grounding data: <think>timeline</think> → <timeline>timeline</timeline><answer>
Step 2: Generate temporal reasoning QA from AudioCapsConcat metadata
Step 3: (separate script) Generate <timeline> for AVQA via model inference

Output: _DATASETS/joint_sft/joint_timeline_v1.json
"""
import json, re, random, os
from collections import defaultdict

random.seed(42)

METADATA_PATH = "_DATASETS/AudioCapsConcat_v2/metadata/train_metadata.json"
GROUNDING_PATH = "_DATASETS/joint_sft/joint_grounding_reasoning_42k.json"
OUTPUT_PATH = "_DATASETS/joint_sft/joint_timeline_v1.json"

# ============================================================
# Step 1: Convert grounding data
# ============================================================
def convert_grounding():
    data = json.load(open(GROUNDING_PATH))
    grounding = [a for a in data['annotation'] if a.get('task') == 'grounding']

    converted = []
    for g in grounding:
        text = g['text']
        think_match = re.search(r'<think>(.*?)</think>', text, re.DOTALL)
        answer_match = re.search(r'<answer>(.*?)</answer>', text, re.DOTALL)
        if not think_match or not answer_match:
            continue

        timeline = think_match.group(1).strip()
        answer = answer_match.group(1).strip()

        new_text = f"<timeline>{timeline}</timeline>\n<answer>{answer}</answer>"

        converted.append({
            **{k: v for k, v in g.items() if k != 'text'},
            'text': new_text,
        })

    print(f"[Step 1] Grounding: {len(converted)} samples converted")
    return converted


# ============================================================
# Step 2: Generate temporal reasoning QA from AudioCapsConcat
# ============================================================
def generate_temporal_qa():
    metadata = json.load(open(METADATA_PATH))

    all_samples = []

    for concat_id, info in metadata.items():
        segments = info['segments']
        total_dur = info['total_duration']
        n_segs = len(segments)
        audio_path = f"/home1/irteam/Qwen2Audio-GRPO/_DATASETS/AudioCapsConcat_v2/audio/train/{concat_id}.wav"

        if not os.path.exists(audio_path):
            continue

        # Build timeline string
        timeline_parts = []
        for seg in segments:
            s, e = seg['concat_start'], seg['concat_end']
            cap = seg['caption']
            timeline_parts.append(f"{s:.1f} to {e:.1f}: {cap}")
        timeline_str = "; ".join(timeline_parts)

        # ---- Type 1: Ordering (which came first) ----
        if n_segs >= 4:
            # Pick 4 random segments, ask which came first
            chosen = random.sample(segments, 4)
            random.shuffle(chosen)
            first_seg = min(chosen, key=lambda s: s['concat_start'])

            choices = [seg['caption'] for seg in chosen]
            labels = ['A', 'B', 'C', 'D']
            gt_idx = choices.index(first_seg['caption'])

            q_lines = "Which sound occurs first in the audio?"
            for j, (label, choice) in enumerate(zip(labels, choices)):
                q_lines += f"\n({label}) {choice}"

            gt_answer = f"({labels[gt_idx]}) {first_seg['caption']}"
            text = f"<timeline><{timeline_str}></timeline>\n<think>Comparing start times, '{first_seg['caption']}' starts at {first_seg['concat_start']:.1f}s which is earliest.</think>\n<answer>{gt_answer}</answer>"

            all_samples.append({
                'recipe_id': f"temporal_ordering_{concat_id}",
                'task': 'temporal_reasoning',
                'path': audio_path,
                'total_duration': total_dur,
                'Q': q_lines,
                'text': text,
                'gt_answer': gt_answer,
                'gt_idx': gt_idx,
                'temporal_type': 'ordering',
            })

        # ---- Type 2: Last sound ----
        if n_segs >= 4:
            chosen = random.sample(segments, 4)
            random.shuffle(chosen)
            last_seg = max(chosen, key=lambda s: s['concat_end'])

            choices = [seg['caption'] for seg in chosen]
            labels = ['A', 'B', 'C', 'D']
            gt_idx = choices.index(last_seg['caption'])

            q_lines = "Which sound occurs last in the audio?"
            for j, (label, choice) in enumerate(zip(labels, choices)):
                q_lines += f"\n({label}) {choice}"

            gt_answer = f"({labels[gt_idx]}) {last_seg['caption']}"
            text = f"<timeline><{timeline_str}></timeline>\n<think>Comparing end times, '{last_seg['caption']}' ends at {last_seg['concat_end']:.1f}s which is latest.</think>\n<answer>{gt_answer}</answer>"

            all_samples.append({
                'recipe_id': f"temporal_last_{concat_id}",
                'task': 'temporal_reasoning',
                'path': audio_path,
                'total_duration': total_dur,
                'Q': q_lines,
                'text': text,
                'gt_answer': gt_answer,
                'gt_idx': gt_idx,
                'temporal_type': 'last',
            })

        # ---- Type 3: Duration comparison (longest) ----
        if n_segs >= 4:
            chosen = random.sample(segments, 4)
            random.shuffle(chosen)
            durations = [(seg, seg['concat_end'] - seg['concat_start']) for seg in chosen]
            longest_seg, longest_dur = max(durations, key=lambda x: x[1])

            choices = [seg['caption'] for seg in chosen]
            labels = ['A', 'B', 'C', 'D']
            gt_idx = choices.index(longest_seg['caption'])

            q_lines = "Which sound lasts the longest?"
            for j, (label, choice) in enumerate(zip(labels, choices)):
                q_lines += f"\n({label}) {choice}"

            gt_answer = f"({labels[gt_idx]}) {longest_seg['caption']}"
            text = f"<timeline><{timeline_str}></timeline>\n<think>Comparing durations, '{longest_seg['caption']}' lasts {longest_dur:.1f}s which is the longest.</think>\n<answer>{gt_answer}</answer>"

            all_samples.append({
                'recipe_id': f"temporal_duration_{concat_id}",
                'task': 'temporal_reasoning',
                'path': audio_path,
                'total_duration': total_dur,
                'Q': q_lines,
                'text': text,
                'gt_answer': gt_answer,
                'gt_idx': gt_idx,
                'temporal_type': 'duration',
            })

        # ---- Type 4: Temporal position ----
        if n_segs >= 2:
            seg = random.choice(segments)
            center = (seg['concat_start'] + seg['concat_end']) / 2
            ratio = center / total_dur

            if ratio < 0.33:
                gt_label, gt_pos = 'A', 'Beginning (first third)'
            elif ratio < 0.66:
                gt_label, gt_pos = 'B', 'Middle (second third)'
            else:
                gt_label, gt_pos = 'C', 'End (last third)'

            q_lines = f"In which part of the audio does '{seg['caption']}' occur?"
            q_lines += f"\n(A) Beginning (first third)"
            q_lines += f"\n(B) Middle (second third)"
            q_lines += f"\n(C) End (last third)"

            gt_answer = f"({gt_label}) {gt_pos}"
            text = f"<timeline><{timeline_str}></timeline>\n<think>'{seg['caption']}' occurs at {seg['concat_start']:.1f}-{seg['concat_end']:.1f}s in a {total_dur:.1f}s audio, which is the {gt_pos.split('(')[0].strip().lower()}.</think>\n<answer>{gt_answer}</answer>"

            all_samples.append({
                'recipe_id': f"temporal_position_{concat_id}",
                'task': 'temporal_reasoning',
                'path': audio_path,
                'total_duration': total_dur,
                'Q': q_lines,
                'text': text,
                'gt_answer': gt_answer,
                'gt_idx': ['A', 'B', 'C'].index(gt_label),
                'temporal_type': 'position',
            })

        # ---- Type 5: Before/After ----
        if n_segs >= 3:
            idx = random.randint(0, n_segs - 2)  # not last segment
            anchor = segments[idx]
            next_seg = segments[idx + 1]

            # Distractors from other segments
            others = [s for i, s in enumerate(segments) if i != idx + 1]
            if len(others) >= 3:
                distractors = random.sample(others, 3)
            else:
                continue

            all_choices = [next_seg] + distractors
            random.shuffle(all_choices)

            choices = [s['caption'] for s in all_choices]
            labels = ['A', 'B', 'C', 'D']
            gt_idx = all_choices.index(next_seg)

            q_lines = f"What sound occurs right after '{anchor['caption']}'?"
            for j, (label, choice) in enumerate(zip(labels, choices)):
                q_lines += f"\n({label}) {choice}"

            gt_answer = f"({labels[gt_idx]}) {next_seg['caption']}"
            text = f"<timeline><{timeline_str}></timeline>\n<think>'{anchor['caption']}' ends at {anchor['concat_end']:.1f}s, and '{next_seg['caption']}' starts at {next_seg['concat_start']:.1f}s, so it comes right after.</think>\n<answer>{gt_answer}</answer>"

            all_samples.append({
                'recipe_id': f"temporal_after_{concat_id}",
                'task': 'temporal_reasoning',
                'path': audio_path,
                'total_duration': total_dur,
                'Q': q_lines,
                'text': text,
                'gt_answer': gt_answer,
                'gt_idx': gt_idx,
                'temporal_type': 'after',
            })

    # Balance types
    by_type = defaultdict(list)
    for s in all_samples:
        by_type[s['temporal_type']].append(s)

    print(f"\n[Step 2] Temporal QA generated:")
    balanced = []
    target_per_type = 3000
    for t, samples in by_type.items():
        n = min(len(samples), target_per_type)
        selected = random.sample(samples, n)
        balanced.extend(selected)
        print(f"  {t}: {len(samples)} available, {n} selected")

    random.shuffle(balanced)
    print(f"  Total: {len(balanced)} temporal reasoning samples")
    return balanced


# ============================================================
# Main
# ============================================================
if __name__ == "__main__":
    print("=" * 60)
    print("Generating unified timeline dataset")
    print("=" * 60)

    # Step 1
    grounding = convert_grounding()

    # Step 2
    temporal_qa = generate_temporal_qa()

    # Load existing AVQA (keep as-is for now, Step 3 will add timeline)
    data = json.load(open(GROUNDING_PATH))
    avqa = [a for a in data['annotation'] if a.get('task') == 'avqa']
    print(f"\n[AVQA] Keeping {len(avqa)} samples as-is (Step 3 will add <timeline>)")

    # Combine
    all_annotation = grounding + temporal_qa + avqa
    random.shuffle(all_annotation)

    output = {"annotation": all_annotation}
    with open(OUTPUT_PATH, 'w') as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"\n{'=' * 60}")
    print(f"Output: {OUTPUT_PATH}")
    print(f"Total: {len(all_annotation)} samples")
    print(f"  Grounding: {len(grounding)}")
    print(f"  Temporal QA: {len(temporal_qa)}")
    print(f"  AVQA: {len(avqa)}")
