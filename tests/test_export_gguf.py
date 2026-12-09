"""scripts/sft/export_gguf.py (T-035): merge our LoRA into Gemma 4 and export a GGUF.

The one thing that can go silently wrong is the merge itself: if PEFT does not map the
adapter's keys onto the model, lora_B stays at its zero init, the merge is a no-op, and we
would export and evaluate the BASE model under the fine-tuned model's name. The script must
refuse instead (rule 5: never guess).
"""

import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "sft" / "export_gguf.py"


@pytest.fixture(scope="module")
def exp():
    spec = importlib.util.spec_from_file_location("export_gguf", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # must not need torch/peft/transformers on import
    return mod


def test_all_adapter_tensors_loaded_passes(exp):
    norms = {"l0.q_proj.lora_B": 0.3, "l0.v_proj.lora_B": 0.1}
    assert exp.check_adapter_loaded(n_file_b=2, b_norms=norms) == 2


def test_untouched_lora_b_means_the_adapter_did_not_load(exp):
    with pytest.raises(SystemExit, match="1 of 2"):
        exp.check_adapter_loaded(n_file_b=2, b_norms={"a.lora_B": 0.3, "b.lora_B": 0.0})


def test_fewer_lora_modules_than_the_file_holds_is_refused(exp):
    with pytest.raises(SystemExit, match="file has 3"):
        exp.check_adapter_loaded(n_file_b=3, b_norms={"a.lora_B": 0.3, "b.lora_B": 0.2})


def test_no_lora_modules_is_refused(exp):
    with pytest.raises(SystemExit):
        exp.check_adapter_loaded(n_file_b=0, b_norms={})


def test_count_lora_b_tensors_in_an_adapter_file(exp):
    keys = [
        "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight",
        "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_B.weight",
        "base_model.model.model.language_model.layers.0.mlp.up_proj.lora_B.weight",
    ]
    assert exp.count_lora_b(keys) == 2
