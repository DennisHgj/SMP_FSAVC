from types import SimpleNamespace
import random
import unittest

import torch
from torch import nn

from utils.common import collate_legacy_caption_probe
from utils.prototypes import (
    PrototypeSet, estimate_legacy_prototypes, legacy_classification_loss,
)
from utils.training import SOURCE_GATE_NAMES, accuracy_percent, legacy_scheduler, source_optimizer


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

    def test_source_gate_ablation_targets_only_96_scalars(self):
        block = lambda: nn.ParameterDict({
            name: nn.Parameter(torch.tensor([0.5 if name.startswith("latent") else 0.0]))
            for name in sorted(SOURCE_GATE_NAMES)
        })
        model = nn.Module()
        model.gates = nn.ModuleList(block() for _ in range(16))
        model.spec_scale = nn.Parameter(torch.zeros(1))
        base = dict(training_profile="legacy", learning_rate=0.001, weight_decay=0.0)
        default, audit = source_optimizer(model, SimpleNamespace(
            **base, gate_learning_rate=None, gate_init=None))
        self.assertEqual(len(default.param_groups), 1)
        self.assertEqual(audit, {})
        self.assertEqual(model.gates[0]["T_A_gate"].item(), 0.0)

        optimizer, audit = source_optimizer(model, SimpleNamespace(
            **base, gate_learning_rate=0.01, gate_init=0.5))
        ordinary, gates = optimizer.param_groups
        self.assertEqual([id(p) for p in ordinary["params"]], [id(model.spec_scale)])
        self.assertEqual(model.spec_scale.item(), 0.0)
        self.assertEqual([ordinary["lr"], gates["lr"]], [0.001, 0.01])
        self.assertEqual(len({id(p) for p in gates["params"]}), 96)
        self.assertTrue(all(p.item() == 0.5 for p in gates["params"]))
        self.assertEqual(audit["gate_counts"], dict.fromkeys(SOURCE_GATE_NAMES, 16))
        scheduler = legacy_scheduler(optimizer, "legacy")
        for _ in range(30):
            optimizer.step()
            scheduler.step()
        self.assertEqual([ordinary["lr"], gates["lr"]], [0.0005, 0.0005])
