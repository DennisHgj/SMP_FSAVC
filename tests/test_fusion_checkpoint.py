import importlib.util
from pathlib import Path
import tempfile
import unittest

import torch
from torch import nn

from models.classification_head import ConcatClassificationHead


spec = importlib.util.spec_from_file_location(
    "target_fsavc", Path(__file__).resolve().parents[1] / "TargetFS-AVC.py"
)
target = importlib.util.module_from_spec(spec)
spec.loader.exec_module(target)


class DummySMP(nn.Module):
    def __init__(self, fusion, classes):
        super().__init__()
        self.late_fusion = fusion
        self.spec_cls_token = nn.Parameter(torch.zeros(1, 1, 4))
        self.encoder = nn.Linear(4, 4)
        self.fusion_classification_net = ConcatClassificationHead(
            4, 3 if fusion == "concat3" else 2, classes
        )


class FusionCheckpointTests(unittest.TestCase):
    def test_raw_and_wrapped_checkpoints_detect_both_fusion_modes(self):
        with tempfile.TemporaryDirectory() as temp:
            for fusion, wrapped in (("concat2", False), ("concat3", True)):
                with self.subTest(fusion=fusion):
                    path = Path(temp) / f"{fusion}.pt"
                    state = DummySMP(fusion, 16).state_dict()
                    torch.save({"model": state} if wrapped else state, path)
                    self.assertEqual(
                        target.resolve_late_fusion(target.read_source_weights(path)), fusion
                    )

    def test_preserves_all_shared_tensors_including_text_columns(self):
        src = DummySMP("concat3", 16)
        dst = DummySMP("concat3", 5)
        with torch.no_grad():
            src.fusion_classification_net.fc1.weight.uniform_(-1.0, 1.0)
        before = {k: v.clone() for k, v in dst.state_dict().items() if "fc_action" in k}
        target.load_source_weights(dst, src.state_dict())
        for key, value in dst.state_dict().items():
            torch.testing.assert_close(value, before[key] if key in before else src.state_dict()[key],
                                       atol=0, rtol=0)

    def test_rejects_wrong_fusion_and_incomplete_weights(self):
        source = DummySMP("concat3", 16).state_dict()
        with self.assertRaisesRegex(ValueError, "uses concat3"):
            target.load_source_weights(DummySMP("concat2", 5), source)
        del source["encoder.weight"]
        with self.assertRaisesRegex(RuntimeError, "encoder.weight"):
            target.load_source_weights(DummySMP("concat3", 5), source)

    def test_legacy_head_matches_reference_formula_in_avt_order(self):
        model = DummySMP("concat3", 5).eval()
        head = model.fusion_classification_net
        audio, visual, text = (torch.randn(2, 4) for _ in range(3))
        ordered = torch.cat((audio, visual, text), dim=1)
        h = torch.nn.functional.linear(ordered, head.fc1.weight, head.fc1.bias).relu()
        expected = torch.nn.functional.linear(h, head.fc_action.weight, head.fc_action.bias)
        torch.testing.assert_close(head((audio, visual, text)), expected, atol=0, rtol=0)
