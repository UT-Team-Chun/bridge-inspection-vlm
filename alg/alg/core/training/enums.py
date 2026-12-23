"""Closed-vocabulary values used across SFT / Feedback / DPO data contracts.

All string literals that participate in machine-learning data contracts MUST be
defined here as Enum values and referenced via the Enum, never as raw strings.
This single source of truth keeps the feedback UI, training pipelines, and
evaluation code aligned with docs/paper/submission_policy.md.
"""

from enum import Enum


class Rating(str, Enum):
    """Expert rating of an AI inspection output (submission_policy.md §4)."""

    ACCEPT = "accept"
    REVISE = "revise"
    REJECT = "reject"


class ReasonTag(str, Enum):
    """Reason tags for expert corrections (submission_policy.md §4).

    Used both as feedback metadata and as a faceting axis for DPO ablation.
    """

    WRONG_DAMAGE_TYPE = "wrong_damage_type"
    WRONG_COMPONENT = "wrong_component"
    WRONG_SEVERITY = "wrong_severity"
    MISSING_DAMAGE = "missing_damage"
    HALLUCINATED_DAMAGE = "hallucinated_damage"
    VAGUE_EXPRESSION = "vague_expression"
    NON_STANDARD_TERM = "non_standard_term"
    MISSING_LOCATION = "missing_location"
    MISSING_QUANTITY = "missing_quantity"
    UNSAFE_RECOMMENDATION = "unsafe_recommendation"


class DatasetSplit(str, Enum):
    """Train / val / test partition of a TrainingExample."""

    TRAIN = "train"
    VAL = "val"
    TEST = "test"


class TrainingTask(str, Enum):
    """Kind of training run an ExperimentRun represents."""

    SFT = "sft"
    DPO = "dpo"
    RLHF = "rlhf"
    EVAL_ONLY = "eval_only"


class ModelProvider(str, Enum):
    """LLM / VLM provider behind a ModelOutput or ExperimentRun."""

    OPENAI = "openai"
    GEMINI = "gemini"
    QWEN_VL = "qwen_vl"
    LLAVA = "llava"
    INTERNVL = "internvl"


class RetrievedContextKind(str, Enum):
    """What a RetrievedContext payload represents."""

    CHUNK = "chunk"
    GUIDELINE = "guideline"
    SIMILAR_CASE = "similar_case"


class MetricName(str, Enum):
    """Evaluation metric identifiers (submission_policy.md §5 VLM evaluation).

    DAMAGE_TYPE_RECALL / COMPONENT_RECALL / TEXT_SIMILARITY / KEYWORD_OVERLAP_F1 are
    cheap per-case metrics computable without external judges; the *_ACCURACY /
    *_MACRO_F1 / *_QWK variants are reserved for multi-class classification heads
    that we do not have yet (Paper 3 SFT will add them).
    """

    DAMAGE_TYPE_ACCURACY = "damage_type_accuracy"
    DAMAGE_TYPE_MACRO_F1 = "damage_type_macro_f1"
    DAMAGE_TYPE_RECALL = "damage_type_recall"
    COMPONENT_ACCURACY = "component_accuracy"
    COMPONENT_MACRO_F1 = "component_macro_f1"
    COMPONENT_RECALL = "component_recall"
    SEVERITY_QWK = "severity_quadratic_weighted_kappa"
    TEXT_SIMILARITY = "text_similarity"
    KEYWORD_OVERLAP_F1 = "keyword_overlap_f1"
    HALLUCINATION_RATE = "hallucination_rate"
    GUIDELINE_CITATION_ACCURACY = "guideline_citation_accuracy"
    EXPERT_RATING_MEAN = "expert_rating_mean"
    EXPERT_ACCEPT_RATE = "expert_accept_rate"
