"""
Lexical-Surface Diversification of audio event captions.

Goal: produce semantically equivalent COMPACT paraphrases of an AudioCaps
caption. Outputs are short descriptive phrases (3-6 content words) that
break the verbatim option-timeline bijection while preserving the core
sound-source nouns (so the same source stays identifiable across repeats).
"""

SYSTEM_PROMPT = (
    "You are an expert in audio captioning and acoustic-scene description. "
    "Your task is to produce compact alternative phrasings of a sound-event "
    "caption that preserve the acoustic semantics."
)

USER_PROMPT_TEMPLATE = """\
# Task
Rewrite the caption as three COMPACT alternative phrasings (3-6 content
words each) of the SAME sound source(s).

# Input
caption: "{caption}"

# Constraints
1. Same sound source(s) — add nothing, drop nothing.
2. 3-6 content words; drop articles and filler.
3. A natural phrase with at least one modifier, not a bare class label.
4. Keep the core sound-source noun(s) unchanged; vary only modifiers, verbs, and structure.
5. No added context or commentary.

# Output
Return strict JSON with exactly three keys:
{{"rewrite_1": "<compact phrase 1>", "rewrite_2": "<compact phrase 2>", "rewrite_3": "<compact phrase 3>"}}
"""


def build_messages(caption: str):
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": USER_PROMPT_TEMPLATE.format(caption=caption)},
    ]
