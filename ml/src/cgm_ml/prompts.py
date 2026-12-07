"""The single prompt builder used for SFT data, RL prompts and inference (thinking off).

Messages follow ms-swift's dataset format: the user turn carries an ``<image>`` placeholder and
the image path goes into the row's ``images`` list. The output keys and their order come from
``alg.core.inspection_record.schema.OUTPUT_KEYS`` so the prompt, the targets and the format gate
cannot disagree. Bump PROMPT_VERSION whenever the wording changes.
"""

from dataclasses import dataclass

from alg.core.inspection_record.schema import DEGREES, MAX_SECONDARY, OUTPUT_KEYS, Setting
from alg.core.inspection_record.taxonomy import NO_DAMAGE, OUTPUT_TYPE_VOCABULARY

PROMPT_VERSION = "inspection-record-v1-20261009"
IMAGE_PLACEHOLDER = "<image>"

SYSTEM_PROMPT = (
    "あなたは国土交通省の橋梁定期点検要領に従って点検記録を作成する点検員です。"
    "写真と与えられた情報だけから判断し、指定の JSON だけを出力してください。"
)

_KEY_LINES: dict[str, str] = {
    "finding": "finding: 所見文（日本語 1〜2 文。写真から分かることだけを書く）",
    "member": "member: 写真の部材名",
    "damage_type": f"damage_type: 損傷の種類。次のいずれか: {'、'.join(OUTPUT_TYPE_VOCABULARY)}",
    "degree": f"degree: 損傷程度（{'・'.join(DEGREES)}）。{NO_DAMAGE}のときは a",
    "secondary": f"secondary: 同じ写真に見える他の損傷の種類（最大 {MAX_SECONDARY} つ。無ければ []）",
    "progression": "progression: 前回点検からの変化（new / progressed / no_change / repaired）",
}


@dataclass(frozen=True)
class PromptInput:
    """What the model is told besides the photo."""

    member: str | None = None
    material: str | None = None
    previous_degree: str | None = None
    previous_note: str | None = None


def _context_lines(setting: Setting, given: PromptInput) -> list[str]:
    lines: list[str] = []
    if setting is not Setting.P and given.member:
        material = f"（{given.material}）" if given.material else ""
        lines.append(f"部材: {given.member}{material}")
    if setting in (Setting.PMR, Setting.PMRP) and given.previous_degree:
        note = f"、所見「{given.previous_note}」" if given.previous_note else ""
        lines.append(f"前回点検: 損傷程度 {given.previous_degree}{note}")
    return lines


def context_text(setting: Setting, given: PromptInput) -> str:
    """The context lines given to the model (no instructions); the scorer's ``input_text``."""
    return "\n".join(_context_lines(setting, given))


# PMRP (plan P1, S3) shows two photographs, the previous inspection's first; its rows' ``images``
# list them in that order. The P, PM and PMR texts are unchanged by it (test_prompts_synthetic).
PREVIOUS_PHOTO_NOTE = "1 枚目は前回点検の写真、2 枚目は今回の写真です。"
# PMV (plan P1, S4) shows two photographs of one damage taken at one inspection, and asks for the
# damage's record (one record for both).
MULTIVIEW_NOTE = "2 枚は、同じ損傷を同じ点検で撮った写真です。"


def build_user_text(setting: Setting, given: PromptInput) -> str:
    """User turn text, starting with the image placeholder (two for PMRP and PMV)."""
    keys = OUTPUT_KEYS[setting]
    if setting is Setting.PMRP:
        head, subject = [IMAGE_PLACEHOLDER, IMAGE_PLACEHOLDER, PREVIOUS_PHOTO_NOTE], "今回の写真"
    elif setting is Setting.PMV:
        head, subject = [IMAGE_PLACEHOLDER, IMAGE_PLACEHOLDER, MULTIVIEW_NOTE], "この損傷"
    else:
        head, subject = [IMAGE_PLACEHOLDER], "この写真"
    parts = [*head, *_context_lines(setting, given)]
    parts.append(
        f"{subject}の点検記録を、キーが {', '.join(keys)} の順の JSON 1 つで答えてください。"
    )
    parts.extend(f"- {_KEY_LINES[key]}" for key in keys)
    return "\n".join(parts)


def build_messages(setting: Setting, given: PromptInput) -> list[dict[str, str]]:
    """System and user messages (no assistant turn) in ms-swift's format."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_text(setting, given)},
    ]
