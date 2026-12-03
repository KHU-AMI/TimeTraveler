"""Prompt templates used by TimeTraveler (Appendix B of the paper)."""

# --------------------------------------------------------------------------- #
#  Dictionary captioner (B.1)                                                  #
# --------------------------------------------------------------------------- #

CAPTION_FIELDS = ["Scene", "Objects", "People", "Actions", "Text", "Spatial", "Atmosphere", "Details"]

CAPTION_PROMPT = (
    "Analyze the image and provide a structured description using the format below. "
    "Be concise. List key items only, do not repeat information across fields. "
    "Focus on the most salient elements. "
    "If a field is not applicable, write 'N/A'.\n\n"
    "Scene: [locational or environmental information, indoor/outdoor]\n"
    "Objects: [key objects with attributes such as color, size, state]\n"
    "People: [count, appearance, clothing, expression]\n"
    "Actions: [what is happening, interactions between people/objects]\n"
    "Text: [any visible text, signs, labels, subtitles, logos]\n"
    "Spatial: [layout and relative positions of key elements]\n"
    "Atmosphere: [lighting, color tone, time of day, weather, mood]\n"
    "Details: [description sentences that are shown in the image in one coherent paragraph. "
    "Write 2-3 sentences and keep it concise, around 80-120 words.]"
)

# --------------------------------------------------------------------------- #
#  Temporal Strategy Planner (B.2)                                             #
# --------------------------------------------------------------------------- #

PLANNER_PROMPT = """You route streaming video questions into one of three temporal regions based on what the answer depends on.

- current: the answer is a property of the frame at the moment of asking. It does not require looking back or aggregating earlier content.
- past: the answer requires information from earlier in the video. This includes counting things that have occurred, summarizing prior activity, comparing with an earlier moment, reasoning about causes or sequences, or referring to a specific earlier event, object, or statement.
- future: the question sets up a trigger — the system must wait and emit a response only when a specified later condition occurs. Typical cues: "when X happens, output Y", instructions to monitor and respond.

Present-tense phrasing alone does not imply current. If the correct answer needs evidence from before this moment, it is past.

Current frame caption: "{caption}"
Question: "{question}"

Reply with exactly one word: current, past, or future.
"""

# --------------------------------------------------------------------------- #
#  Observe-or-respond gate (B.3)                                               #
# --------------------------------------------------------------------------- #


def gate_prompt(question: str, expected_output: str, t_q: int, t_now: int, caption: str) -> str:
    return (
        f"You are a gating agent watching a streaming video at time t={t_now}s.\n"
        f"At t={t_q}s the user asked: \"{question}\"\n"
        f"The expected output to deliver when the right moment arrives: \"{expected_output}\"\n\n"
        f"Captions describing what is visible:\n[t={t_now}s] {caption}\n\n"
        f"Based on the captions, has the moment to deliver the expected output arrived? "
        f"Answer with only \"yes\" or \"no\":"
    )


# --------------------------------------------------------------------------- #
#  Answer model                                                                #
# --------------------------------------------------------------------------- #

# OVO-Bench Forward Active Responding asks the same query repeatedly while the
# stream unfolds; the evidence block for these queries ends with this note.
OBSERVATION_NOTE = (
    "Note: The retrieved captions describe what has been observed in the video so far. "
    "They may not yet contain evidence relevant to the question if the necessary scene has not been observed. "
    "If the captions clearly relate to the question, use them; otherwise rely on the visual content."
)
