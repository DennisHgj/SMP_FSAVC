import random
import unittest

import torch
from torch import nn

from utils.common import collate_legacy_caption_probe
from utils.prototypes import (
    PrototypeSet, estimate_legacy_prototypes, legacy_classification_loss,
)
from utils.training import accuracy_percent


class LegacyParityTests(unittest.TestCase):
    def test_tied_confidence_does_not_backprop_through_weights(self):
        audio = torch.tensor([[0.2, 0.4], [0.7, 0.1]], requires_grad=True)
        visual = audio.detach().clone().requires_grad_()
        text = torch.tensor([[0.1, 0.3], [0.9, 0.2]], requires_grad=True)
        logits = torch.tensor([[1.0, 2.0], [0.0, 1.0]], requires_grad=True)
        labels = torch.tensor([0, 1])
        p = torch.tensor([[0.0, 0.0], [1.0, 1.0]])
        proto = PrototypeSet(p, p, p)
        ce = nn.CrossEntropyLoss()
        loss, metrics = legacy_classification_loss(audio, visual, logits, text, labels,
                                                   proto, ce, 1.0)
        torch.testing.assert_close(loss, ce(logits, labels), atol=0, rtol=0)
        self.assertEqual(metrics["audio_visual_ratio"], 1.0)
        loss.backward()
        for tensor in (audio, visual, text):
            torch.testing.assert_close(tensor.grad, torch.zeros_like(tensor), atol=0, rtol=0)

    def test_prototypes_preserve_source_accumulation_and_leave_model_in_eval(self):
        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.spec_cls_token = nn.Parameter(torch.zeros(1, 1, 3))

            def forward(self, audio, visual, prompts):
                return audio, visual, audio[:, :2], audio + visual

        model = Model().train()
        audio = torch.tensor([[1.0, 3.0, 5.0], [2.0, 4.0, 6.0], [5.0, 7.0, 9.0]])
        data = [(audio, 2 * audio, ["a", "b", "a"], torch.tensor([0, 1, 0]))]
        expected = torch.tensor([[3.0, 5.0, 7.0], [2.0, 4.0, 6.0]])
        prototypes = estimate_legacy_prototypes(model, data, 2, torch.device("cpu"))
        self.assertFalse(model.training)
        torch.testing.assert_close(prototypes.audio, expected, atol=0, rtol=0)
        torch.testing.assert_close(prototypes.visual, expected * 2, atol=0, rtol=0)
        torch.testing.assert_close(prototypes.text, expected * 3, atol=0, rtol=0)

    def test_legacy_collate_keeps_labels_and_consumes_one_draw(self):
        state = random.getstate()
        try:
            random.seed(42)
            baseline = random.Random(42)
            baseline.random()
            batch = [(torch.ones(2, 3), torch.ones(1, 3, 2, 2), "a", 2)]
            self.assertEqual(collate_legacy_caption_probe(batch)[2], ["a"])
            self.assertEqual(random.random(), baseline.random())
        finally:
            random.setstate(state)

    def test_accuracy_rounding_is_legacy_only(self):
        self.assertEqual(accuracy_percent(1, 3, legacy=True), round(1 / 3, 4) * 100)
        self.assertEqual(accuracy_percent(1, 3), 100.0 / 3)
