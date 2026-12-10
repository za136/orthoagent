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


F = "base_model.model.model.language_model.layers.{}.self_attn.{}_proj.lora_B.weight"
M = "base_model.model.model.language_model.layers.{}.self_attn.{}_proj.lora_B.default.weight"


def test_model_matching_the_file_passes(exp):
    file = {F.format(0, "q"): 0.3, F.format(30, "k"): 0.0}
    model = {M.format(0, "q"): 0.3001, M.format(30, "k"): 0.0}
    assert exp.check_adapter_loaded(file, model) == 2


def test_zero_in_the_file_is_not_a_load_failure(exp):
    """Gemma 4 E4B: layers 24-41 reuse earlier layers' KV cache, so their k/v LoRA never gets a
    gradient and is saved as zeros (2026-12-09: 36 of 294). That is the trained state."""
    file = {F.format(0, "q"): 0.3, F.format(24, "k"): 0.0, F.format(24, "v"): 0.0}
    model = {M.format(0, "q"): 0.3, M.format(24, "k"): 0.0, M.format(24, "v"): 0.0}
    assert exp.check_adapter_loaded(file, model) == 3


def test_trained_weight_left_at_zero_init_is_refused(exp):
    file = {F.format(0, "q"): 0.3, F.format(0, "v"): 0.2}
    model = {M.format(0, "q"): 0.3, M.format(0, "v"): 0.0}
    with pytest.raises(SystemExit, match="1 of 2"):
        exp.check_adapter_loaded(file, model)


def test_module_count_mismatch_is_refused(exp):
    file = {F.format(0, "q"): 0.3, F.format(0, "v"): 0.2}
    with pytest.raises(SystemExit, match="file has 2"):
        exp.check_adapter_loaded(file, {M.format(0, "q"): 0.3})


def test_empty_or_all_zero_adapter_is_refused(exp):
    with pytest.raises(SystemExit):
        exp.check_adapter_loaded({}, {})
    with pytest.raises(SystemExit, match="all zero"):
        exp.check_adapter_loaded({F.format(0, "q"): 0.0}, {M.format(0, "q"): 0.0})
