"""Training and evaluation loops for the paper configuration of SMP."""

from __future__ import annotations

from collections.abc import Iterable

import math

import numpy as np
import torch
from torch import nn

from .prototypes import PrototypeSet, legacy_classification_loss, prompt_tuned_regularization


def add_training_profile(parser) -> None:
    parser.add_argument(
        "--training-profile", choices=("legacy", "release"),
        help="Defaults to legacy for AVE and release for other datasets.",
    )
    parser.add_argument("--learning-rate", type=float, default=None)


def resolve_training_profile(args) -> None:
    if args.training_profile is None:
        args.training_profile = "legacy" if args.dataset == "AVE" else "release"
    if args.learning_rate is None:
        args.learning_rate = 1e-3 if args.training_profile == "legacy" else 1e-4
    if args.learning_rate <= 0:
        raise ValueError("Learning rate must be positive")


SOURCE_GATE_NAMES = frozenset({
    "A_T_V_gate", "V_T_A_gate", "T_A_gate", "T_V_gate",
    "latent_gate1", "latent_gate2",
})


def source_optimizer(model, args):
    legacy = args.training_profile == "legacy"
    parameters = list(model.parameters() if legacy else
                      (p for p in model.parameters() if p.requires_grad))
    weight_decay = args.learning_rate * args.weight_decay if legacy else args.weight_decay
    if args.gate_learning_rate is None:
        return torch.optim.Adam(parameters, lr=args.learning_rate, weight_decay=weight_decay), {}

    groups, rest = {key: [] for key in sorted(SOURCE_GATE_NAMES)}, []
    for name, param in model.named_parameters():
        leaf = name.rsplit(".", 1)[-1]
        if leaf in SOURCE_GATE_NAMES:
            if not param.requires_grad or param.numel() != 1:
                raise ValueError(f"Expected one trainable scalar gate: {name}")
            groups[leaf].append(param)
        elif legacy or param.requires_grad:
            rest.append(param)
    counts = {key: len(params) for key, params in groups.items()}
    if set(counts.values()) != {16}:
        raise ValueError(f"Expected 16 gates per type in the AVE experiment: {counts}")
    gates = [param for params in groups.values() for param in params]
    if args.gate_init is not None:
        with torch.no_grad():
            for param in gates:
                param.fill_(args.gate_init)
    audit = {"gate_counts": counts, "gate_init": args.gate_init,
             "gate_learning_rate": args.gate_learning_rate}
    return torch.optim.Adam(
        [{"params": rest}, {"params": gates, "lr": args.gate_learning_rate}],
        lr=args.learning_rate, weight_decay=weight_decay,
    ), audit


def validate_source_gate_options(parser, args):
    if args.gate_learning_rate is None:
        if args.gate_init is not None:
            parser.error("--gate-init requires --gate-learning-rate")
        return
    if not math.isfinite(args.gate_learning_rate) or args.gate_learning_rate <= 0:
        parser.error("--gate-learning-rate must be finite and positive")
    if args.gate_init is not None and not math.isfinite(args.gate_init):
        parser.error("--gate-init must be finite")
    if (args.dataset, args.training_profile, args.late_fusion,
        args.begin_layer, args.adapter_dim, args.adapter_location, args.attention_locations) != (
        "AVE", "legacy", "concat3", 4, 16, "mlp", "before,after"
    ):
        parser.error("Gate overrides require the AVE legacy concat3 architecture")


def legacy_scheduler(optimizer, profile):
    if profile == "legacy":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=30, eta_min=5e-4
        )
    return None


def train_one_epoch(
    model: nn.Module,
    data_loader: Iterable,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    prototypes: PrototypeSet,
    device: torch.device,
    alpha: float,
    scheduler=None,
    legacy: bool = False,
) -> dict[str, float]:
    model.train()
    total_loss = total_correct = total_samples = 0
    metric_totals = {
        "prompt_weight": 0.0,
        "audio_visual_ratio": 0.0,
        "audio_weight": 0.0,
        "visual_weight": 0.0,
    }
    num_batches = 0

    for spectrograms, frames, prompts, labels in data_loader:
        spectrograms = spectrograms.to(device)
        frames = frames.to(device)
        labels = labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        audio, visual, logits, text = model(spectrograms, frames, prompts)
        if legacy:
            loss, ppr_metrics = legacy_classification_loss(
                audio, visual, logits, text, labels, prototypes, criterion, alpha
            )
        else:
            ppr_loss, ppr_metrics = prompt_tuned_regularization(
                audio, visual, text, labels, prototypes, criterion, alpha
            )
            loss = criterion(logits, labels) + ppr_loss
        loss.backward()
        optimizer.step()
        if scheduler is not None:
            scheduler.step()

        batch_size = labels.numel()
        total_loss += float(loss.detach()) * (1 if legacy else batch_size)
        total_correct += int((logits.argmax(dim=1) == labels).sum())
        total_samples += batch_size
        num_batches += 1
        for name, value in ppr_metrics.items():
            metric_totals[name] += value

    if total_samples == 0:
        raise ValueError("Cannot train on an empty data loader")
    result = {
        "loss": total_loss / (num_batches if legacy else total_samples),
        "accuracy": accuracy_percent(total_correct, total_samples, legacy),
    }
    result.update(
        {name: value / num_batches for name, value in metric_totals.items()}
    )
    return result


def accuracy_percent(correct, total, legacy=False):
    return round(correct / total, 4) * 100 if legacy else 100.0 * correct / total


@torch.no_grad()
def evaluate(
    model: nn.Module,
    data_loader: Iterable,
    criterion: nn.Module,
    device: torch.device,
    legacy: bool = False,
) -> dict[str, float]:
    model.eval()
    total_loss = total_correct = total_samples = 0
    batch_losses = []
    for spectrograms, frames, prompts, labels in data_loader:
        labels = labels.to(device)
        _, _, logits, _ = model(
            spectrograms.to(device), frames.to(device), prompts
        )
        batch_size = labels.numel()
        loss = float(criterion(logits, labels))
        batch_losses.append(loss)
        total_loss += loss * batch_size
        scores = torch.softmax(logits, dim=1) if legacy else logits
        total_correct += int((scores.argmax(dim=1) == labels).sum())
        total_samples += batch_size
    if total_samples == 0:
        raise ValueError("Cannot evaluate an empty data loader")
    return {
        "loss": (float(np.mean(batch_losses)) if legacy else total_loss / total_samples),
        "accuracy": accuracy_percent(total_correct, total_samples, legacy),
    }
