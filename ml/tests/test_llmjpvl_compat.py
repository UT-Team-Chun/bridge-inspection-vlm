"""LLM-jp-4-VL's remote class gets the post_init() transformers 5 needs, once."""

import json
from pathlib import Path

from cgm_ml.llmjpvl_compat import auto_model_reference, with_post_init


class Remote:
    def __init__(self, config: str, use_flash_attn: bool = True) -> None:
        self.config = config
        self.use_flash_attn = use_flash_attn
        self.post_inits = 0

    def post_init(self) -> None:
        self.post_inits += 1
        self.all_tied_weights_keys: dict[str, str] = {}


def test_init_ends_with_post_init_once_however_often_it_is_wrapped() -> None:
    cls = with_post_init(with_post_init(Remote))
    model = cls("cfg", use_flash_attn=False)
    assert (model.config, model.use_flash_attn) == ("cfg", False)  # the class's own __init__ ran
    assert model.post_inits == 1
    assert model.all_tied_weights_keys == {}
    assert cls.__init__.__name__ == "__init__"


def test_the_class_reference_comes_from_the_auto_map(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text(
        json.dumps({"auto_map": {"AutoModel": "modeling_llmjpvl.LLMjpVLModel"}})
    )
    assert auto_model_reference(tmp_path) == "modeling_llmjpvl.LLMjpVLModel"
