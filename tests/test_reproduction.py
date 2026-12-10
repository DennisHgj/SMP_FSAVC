import random
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from PIL import Image

from dataloader import AudioVisualDataset
from utils.sampling import EpisodeSampler
from utils.training import legacy_scheduler, resolve_training_profile, train_one_epoch
from utils.prototypes import estimate_prototypes

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from preprocess_ave import find_videos, read_clip_ids


class ReproductionTests(unittest.TestCase):
    def test_ave_and_other_defaults(self):
        for dataset, profile, lr in (("AVE", "legacy", 1e-3),
                                      ("VGGSound100", "release", 1e-4)):
            args = SimpleNamespace(dataset=dataset, training_profile=None, learning_rate=None)
            resolve_training_profile(args)
            self.assertEqual((args.training_profile, args.learning_rate), (profile, lr))

    def test_ave_source_and_target_cli_reproduction_defaults(self):
        from SourcePretraining import parse_args as source_args
        from importlib import import_module
        target_args = import_module("TargetFS-AVC").parse_args
        common = ["--audio-dir", ".", "--visual-dir", "."]
        source = ["SourcePretraining.py", "--annotation-root", ".", *common]
        with patch.object(sys, "argv", source):
            args = source_args()
        self.assertEqual((args.batch_size, args.epochs, args.learning_rate, args.seed,
                          args.late_fusion, args.gate_learning_rate, args.gate_init),
                         (16, 30, 0.001, 42, "concat3", None, None))
        with patch.object(sys, "argv", source + ["--training-profile", "release"]):
            self.assertEqual(source_args().batch_size, 16)
        with patch.object(sys, "argv", source + ["--batch-size", "8"]):
            self.assertEqual(source_args().batch_size, 8)
        with patch.object(sys, "argv", ["TargetFS-AVC.py", "--few-shot-root", ".",
                                        "--pretrained-model", "reference.pt", *common]):
            args = target_args()
        self.assertEqual((args.batch_size, args.epochs, args.learning_rate, args.seed,
                          args.n_way, args.k_shot, args.class_rounds, args.support_draws),
                         (16, 30, 0.001, 42, 5, 1, 5, 5))

    def test_legacy_sampler_matches_original_algorithms(self):
        pool = pd.DataFrame([(f"{x}-{i}", x, "caption") for x in range(8) for i in range(4)],
                            columns=["clip_id", "label", "prompt"])
        sampler = EpisodeSampler(42, "legacy")
        classes_rng = random.Random(42)
        rng = np.random.RandomState(42)
        for _ in range(5):
            labels = sorted(classes_rng.sample(list(set(pool.label.tolist())), 5))
            self.assertEqual(sampler.classes(pool, 5), labels)
            for _ in range(5):
                expected = [pool[pool.label == label].sample(1, random_state=rng)
                            .clip_id.iloc[0] for label in labels]
                support, query, mapping = sampler.task(pool, pool, labels, 1)
                self.assertEqual(support.clip_id.tolist(), expected)
                self.assertEqual(support.label.tolist(), list(range(5)))
                self.assertEqual(len(query), 20)
                self.assertEqual(list(mapping), labels)

    def test_legacy_scheduler_steps_each_batch(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.classifier = torch.nn.Linear(3, 2)

            def forward(self, audio, visual, prompts):
                return audio, visual, self.classifier(audio + visual), audio

        model = Model()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        scheduler = legacy_scheduler(optimizer, "legacy")
        labels = torch.tensor([0, 1])
        batch = (torch.eye(3)[:2], torch.eye(3)[:2], ["a", "b"], labels)
        device = torch.device("cpu")
        prototypes = estimate_prototypes(model, [batch], 2, device)
        train_one_epoch(model, [batch] * 3, optimizer, torch.nn.CrossEntropyLoss(),
                        prototypes, device, 1.0, scheduler=scheduler)
        self.assertEqual(scheduler.last_epoch, 3)
        self.assertLess(optimizer.param_groups[0]["lr"], 1e-3)
        self.assertIsNone(legacy_scheduler(optimizer, "release"))

    def test_cache_shapes_and_actionable_failure(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rows = pd.DataFrame([["wide", 0, "wide"], ["square", 1, "square"]])
            for name, size in [("wide", (398, 224)), ("square", (224, 224))]:
                (root / name).mkdir()
                Image.new("RGB", size).save(root / name / "frame_0001.jpg")
            dataset = AudioVisualDataset(rows, root, root,
                                         require_preprocessed_square=True, tensor_first=True)
            self.assertEqual(tuple(dataset._load_frames("square").shape), (8, 3, 224, 224))
            with self.assertRaisesRegex(ValueError, "wide.*398x224.*preprocess_ave.py"):
                dataset._load_frames("wide")

    def test_preprocess_csv_mapping_and_missing_preflight(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "input.csv").write_text('clip-a_(food),0,"caption, with comma"\n', encoding="utf-8")
            self.assertEqual(read_clip_ids([root / "input.csv"]), ["clip-a_(food)"])
            with self.assertRaisesRegex(FileNotFoundError, r"clip-a_\(food\)"):
                find_videos(root, ["clip-a_(food)"], None)
            (root / "original name.mp4").touch()
            (root / "map.csv").write_text("clip_id,relative_mp4_path\nclip-a_(food),original name.mp4\n",
                                          encoding="utf-8")
            self.assertEqual(find_videos(root, ["clip-a_(food)"], root / "map.csv"),
                             {"clip-a_(food)": root / "original name.mp4"})


if __name__ == "__main__":
    unittest.main()
