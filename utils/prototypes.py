"""Prototype estimation and Prompt-tuned Prototypical Regularization."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class PrototypeSet:
    audio: torch.Tensor
    visual: torch.Tensor
    text: torch.Tensor


def pairwise_euclidean(inputs: torch.Tensor, prototypes: torch.Tensor) -> torch.Tensor:
    """Vectorized Euclidean distance between two sets of embeddings."""
    return torch.cdist(inputs, prototypes, p=2)


def class_prototypes(
    embeddings: torch.Tensor,
    labels: torch.Tensor,
    num_classes: int,
    allow_missing_classes: bool = False,
) -> torch.Tensor:
    """Return class means, optionally retaining zero vectors for empty classes."""
    if embeddings.ndim != 2:
        raise ValueError("embeddings must have shape [samples, dimensions]")
    labels = labels.to(device=embeddings.device, dtype=torch.long)
    invalid = labels[(labels < 0) | (labels >= num_classes)].unique().tolist()
    if invalid:
        raise ValueError(
            f"Labels must be in [0, {num_classes - 1}]; found: {invalid}"
        )
    totals = embeddings.new_zeros((num_classes, embeddings.shape[1]))
    totals.index_add_(0, labels, embeddings)
    counts = torch.bincount(labels, minlength=num_classes).to(embeddings.dtype)
    missing = torch.nonzero(counts == 0, as_tuple=False).flatten().tolist()
    if missing and not allow_missing_classes:
        raise ValueError(f"No samples were available for classes: {missing}")
    # The legacy VGGSound100 split has no obtainable media for source label 14.
    # Clamping preserves an all-zero prototype for that class, matching the
    # research implementation without introducing a division by zero.
    return totals / counts.clamp_min(1).unsqueeze(1)


def legacy_euclidean(inputs: torch.Tensor, prototypes: torch.Tensor) -> torch.Tensor:
    """Reproduce EU_dist, including its operation order and boundary gradients."""
    distances = torch.zeros(inputs.shape[0], prototypes.shape[0]).to(inputs.device)
    for i in range(inputs.shape[0]):
        for j in range(prototypes.shape[0]):
            distances[i, j] = torch.sqrt(torch.dot(
                inputs[i] - prototypes[j], inputs[i] - prototypes[j]
            ))
    return distances


def _legacy_correct_class_confidence(logits, labels):
    # The source recomputes softmax per example and adds in Python order.
    softmax = nn.Softmax(dim=1)
    return sum(softmax(logits)[i][labels[i]] for i in range(logits.size(0)))


@torch.no_grad()
def estimate_legacy_prototypes(model, data_loader, num_classes, device,
                               previous=None, momentum=0.0, epoch=0):
    model.eval()
    embed_dim = model.spec_cls_token.shape[-1]
    accum = [torch.zeros(num_classes, embed_dim).to(device) for _ in range(3)]
    counts = [0] * num_classes
    for spectrograms, frames, prompts, labels in data_loader:
        audio, visual, _, text = model(spectrograms.to(device), frames.to(device), prompts)
        for i, label in enumerate(labels.to(device)):
            label = label.long()
            counts[label] += 1
            for total, values in zip(accum, (audio, visual, text)):
                total[label, :] += values[i, :]
    for index, count in enumerate(counts):
        if count:
            for total in accum:
                total[index, :] /= count
    current = PrototypeSet(*accum)
    if epoch <= 0 or previous is None:
        return current
    return PrototypeSet(*(
        (1 - momentum) * a + momentum * b
        for a, b in zip(accum, (previous.audio, previous.visual, previous.text))
    ))


def legacy_classification_loss(audio, visual, logits, text, labels,
                               prototypes, criterion, alpha):
    """Original Mode 6 loss, including the discrete confidence branch."""
    text_logits = -legacy_euclidean(text, prototypes.text)
    quality = _legacy_correct_class_confidence(text_logits, labels) / text_logits.size(0)
    quality = (torch.sin(torch.pi * quality - 0.5 * torch.pi) + 1) / 2
    batch_audio_proto = prototypes.audio + quality * prototypes.text
    batch_visual_proto = prototypes.visual + quality * prototypes.text
    audio_logits = -legacy_euclidean(audio, batch_audio_proto)
    visual_logits = -legacy_euclidean(visual, batch_visual_proto)
    ratio = (_legacy_correct_class_confidence(audio_logits, labels)
             / _legacy_correct_class_confidence(visual_logits, labels))
    audio_loss = criterion(audio_logits, labels)
    visual_loss = criterion(visual_logits, labels)
    beta = lam = 0
    if ratio > 1:
        lam = torch.clip(ratio - 1, 0, 1) * alpha
    elif ratio < 1:
        beta = torch.clip((1 / ratio) - 1, 0, 1) * alpha
    # Do not regroup the additions: the source adds CE first.
    loss = criterion(logits, labels) + beta * audio_loss + lam * visual_loss
    return loss, {"prompt_weight": float(quality.detach()),
                  "audio_visual_ratio": float(ratio.detach()),
                  "audio_weight": float(beta), "visual_weight": float(lam)}


@torch.no_grad()
def estimate_prototypes(
    model: nn.Module,
    data_loader,
    num_classes: int,
    device: torch.device,
    previous: PrototypeSet | None = None,
    momentum: float = 0.0,
    allow_missing_classes: bool = False,
) -> PrototypeSet:
    """Estimate audio, visual, and prompt prototypes over a data loader."""
    if not 0.0 <= momentum < 1.0:
        raise ValueError("momentum must be in [0, 1)")
    was_training = model.training
    model.eval()
    audio_embeddings, visual_embeddings, text_embeddings, labels = [], [], [], []
    for spectrograms, frames, prompts, batch_labels in data_loader:
        audio, visual, _, text = model(
            spectrograms.to(device), frames.to(device), prompts
        )
        audio_embeddings.append(audio)
        visual_embeddings.append(visual)
        text_embeddings.append(text)
        labels.append(batch_labels.to(device))

    if was_training:
        model.train()
    if not labels:
        raise ValueError("Cannot estimate prototypes from an empty data loader")

    all_labels = torch.cat(labels)
    current = PrototypeSet(
        class_prototypes(
            torch.cat(audio_embeddings),
            all_labels,
            num_classes,
            allow_missing_classes=allow_missing_classes,
        ),
        class_prototypes(
            torch.cat(visual_embeddings),
            all_labels,
            num_classes,
            allow_missing_classes=allow_missing_classes,
        ),
        class_prototypes(
            torch.cat(text_embeddings),
            all_labels,
            num_classes,
            allow_missing_classes=allow_missing_classes,
        ),
    )
    if previous is None or momentum == 0.0:
        return current
    return PrototypeSet(
        (1.0 - momentum) * current.audio + momentum * previous.audio,
        (1.0 - momentum) * current.visual + momentum * previous.visual,
        (1.0 - momentum) * current.text + momentum * previous.text,
    )


def prompt_tuned_regularization(
    audio_embeddings: torch.Tensor,
    visual_embeddings: torch.Tensor,
    text_embeddings: torch.Tensor,
    labels: torch.Tensor,
    prototypes: PrototypeSet,
    criterion: nn.Module,
    alpha: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute the paper's P-PR term for one training batch.

    Prompt quality determines how strongly text prototypes tune audio/visual
    prototypes. The relative correct-class confidence then regularizes only the
    weaker modality, with the coefficient clipped to [0, alpha].
    """
    text_logits = -pairwise_euclidean(text_embeddings, prototypes.text)
    correct_text = torch.softmax(text_logits, dim=1).gather(
        1, labels[:, None]
    ).mean()
    prompt_weight = (torch.sin(torch.pi * correct_text - torch.pi / 2) + 1) / 2

    tuned_audio = prototypes.audio + prompt_weight * prototypes.text
    tuned_visual = prototypes.visual + prompt_weight * prototypes.text
    audio_logits = -pairwise_euclidean(audio_embeddings, tuned_audio)
    visual_logits = -pairwise_euclidean(visual_embeddings, tuned_visual)

    audio_confidence = torch.softmax(audio_logits, dim=1).gather(
        1, labels[:, None]
    ).sum()
    visual_confidence = torch.softmax(visual_logits, dim=1).gather(
        1, labels[:, None]
    ).sum()
    ratio = audio_confidence / visual_confidence.clamp_min(1e-8)

    audio_weight = torch.clamp(ratio.reciprocal() - 1.0, 0.0, 1.0) * alpha
    visual_weight = torch.clamp(ratio - 1.0, 0.0, 1.0) * alpha
    regularization = (
        audio_weight * criterion(audio_logits, labels)
        + visual_weight * criterion(visual_logits, labels)
    )
    metrics = {
        "prompt_weight": float(prompt_weight.detach()),
        "audio_visual_ratio": float(ratio.detach()),
        "audio_weight": float(audio_weight.detach()),
        "visual_weight": float(visual_weight.detach()),
    }
    return regularization, metrics
