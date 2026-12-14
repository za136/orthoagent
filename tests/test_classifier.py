"""Classifier backbones that need more than torchvision: SKELEX (T-022 research baseline, D-024)."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

pytestmark = pytest.mark.torch


def _tiny():
    from transformers import ViTMAEConfig

    from orthoagent.models.classifier import SkelexClassifier

    cfg = ViTMAEConfig(
        hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64,
        image_size=32, patch_size=8, mask_ratio=0.0,
    )  # fmt: skip
    return SkelexClassifier(num_classes=2, dropout=0.0, pretrained=False, config=cfg)


def test_skelex_head_sees_every_patch_in_order_and_is_deterministic():
    m = _tiny().eval()
    x = torch.rand(3, 3, 32, 32)
    a, b = m(x), m(x)
    assert a.shape == (3, 2) and torch.equal(a, b)  # no MAE masking, no random shuffle
    loss = m.train()(x).sum()
    loss.backward()
    assert m.encoder.embeddings.patch_embeddings.projection.weight.grad is not None


def test_build_classifier_knows_skelex_without_downloading():
    from orthoagent.core.config import ModelConfig
    from orthoagent.models.classifier import SKELEX_ARCH, build_classifier

    assert SKELEX_ARCH["hidden_size"] == 1024 and SKELEX_ARCH["num_hidden_layers"] == 24
    m = build_classifier(ModelConfig(name="skelex", pretrained=False, dropout=0.1))
    n = sum(p.numel() for p in m.parameters())
    assert 300e6 < n < 310e6  # ViT-L/16 encoder + head, the published 0.3B
    with torch.no_grad():
        assert m(torch.rand(1, 1, 224, 224)).shape == (1, 2)  # gray in, ImageNet-normalised
