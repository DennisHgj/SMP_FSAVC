"""N-way K-shot target-set experiments for SMP."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from dataloader import AudioVisualDataset
from models import SMPModel
from utils.common import (
    collate_audio_visual,
    collate_legacy_caption_probe,
    resolve_device,
    save_json,
    seed_everything,
)
from utils.prototypes import estimate_legacy_prototypes, estimate_prototypes
from utils.sampling import (
    EpisodeSampler,
    read_annotations,
)
from utils.training import (
    add_training_profile, evaluate, legacy_scheduler, resolve_training_profile,
    train_one_epoch,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune and evaluate SMP on N-way K-shot FS-AVC tasks."
    )
    parser.add_argument(
        "--dataset", choices=("AVE", "VGGSound100", "Kinetics-Sounds"), default="AVE"
    )
    parser.add_argument("--few-shot-root", type=Path, required=True)
    parser.add_argument("--audio-dir", type=Path, required=True)
    parser.add_argument("--visual-dir", type=Path, required=True)
    parser.add_argument("--pretrained-model", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--experiment-name", default="smp_5way_1shot")

    parser.add_argument("--n-way", type=int, default=5)
    parser.add_argument("--k-shot", type=int, default=1)
    parser.add_argument("--class-rounds", type=int, default=5)
    parser.add_argument("--support-draws", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=None)
    add_training_profile(parser)
    parser.add_argument(
        "--late-fusion", choices=("auto", "concat2", "concat3"), default="auto",
        help="Infer AV or AVT from the source checkpoint, or require an explicit match.",
    )
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--prototype-momentum", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")

    parser.add_argument("--adapter-dim", type=int, default=16)
    parser.add_argument("--begin-layer", type=int, default=4)
    parser.add_argument(
        "--adapter-location", choices=("attention", "mlp", "both"), default="mlp"
    )
    parser.add_argument("--attention-locations", default="before,after")
    parser.add_argument(
        "--tuning", choices=("none", "norm", "bias", "all"), default="bias"
    )
    parser.add_argument(
        "--vit-model", default="vit_base_patch16_224.augreg_in21k"
    )
    parser.add_argument("--vit-checkpoint", default=None)
    parser.add_argument("--text-model", default="openai/clip-vit-large-patch14")
    args = parser.parse_args()
    resolve_training_profile(args)
    if args.experiment_name == "smp_5way_1shot":
        args.experiment_name = f"smp_{args.n_way}way_{args.k_shot}shot"
    return args


def make_loader(
    annotations: pd.DataFrame,
    args: argparse.Namespace,
    shuffle: bool,
) -> DataLoader:
    dataset = AudioVisualDataset(
        annotations, args.audio_dir, args.visual_dir,
        require_preprocessed_square=args.dataset == "AVE",
        legacy=args.training_profile == "legacy",
    )
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=shuffle,
        num_workers=(args.num_workers if args.num_workers is not None else
                     (4 if args.training_profile == "legacy" else 8)),
        pin_memory=args.training_profile != "legacy" and args.device.startswith("cuda"),
        collate_fn=(collate_legacy_caption_probe if args.training_profile == "legacy" and not shuffle
                    else collate_audio_visual),
    )


def read_source_weights(path: Path) -> dict:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    state = checkpoint.get("model", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    if not isinstance(state, dict) or not state or not all(
        isinstance(k, str) and torch.is_tensor(v) for k, v in state.items()
    ):
        raise ValueError("Expected a raw or wrapped SMP source state dictionary")
    return state


def resolve_late_fusion(state: dict, requested: str = "auto") -> str:
    feature_token = state.get("spec_cls_token")
    hidden_layer = state.get("fusion_classification_net.fc1.weight")
    if feature_token is None or feature_token.ndim != 3 or hidden_layer is None or hidden_layer.ndim != 2:
        raise ValueError("Cannot infer late fusion: checkpoint is missing valid spec_cls_token or fc1.weight")
    width = feature_token.shape[-1]
    modes = {2 * width: "concat2", 3 * width: "concat3"}
    detected = modes.get(hidden_layer.shape[1])
    if not width or detected is None:
        raise ValueError(f"Unsupported fusion head width {hidden_layer.shape[1]} for token width {width}")
    if requested not in ("auto", detected):
        raise ValueError(f"Checkpoint uses {detected}; --late-fusion {requested} is incompatible")
    return detected


def load_source_weights(model: nn.Module, checkpoint: Path | dict) -> None:
    supplied = read_source_weights(checkpoint) if isinstance(checkpoint, Path) else checkpoint
    resolve_late_fusion(supplied, model.late_fusion)

    # Only the final source classifier is task-specific. Preserve every shared
    # tensor, including all columns of the hidden fusion layer.
    output_keys = {
        "fusion_classification_net.fc_action.weight",
        "fusion_classification_net.fc_action.bias",
    }
    historical_output_keys = {k.replace("_net.", "_head.") for k in output_keys}
    target = model.state_dict()
    mapped = {k: v for k, v in supplied.items() if k not in output_keys | historical_output_keys}
    mapped.update({k: target[k] for k in output_keys})
    model.load_state_dict(mapped, strict=True)

def run_session(
    args: argparse.Namespace,
    support: pd.DataFrame,
    query: pd.DataFrame,
    device: torch.device,
    source_weights: dict,
) -> dict:
    legacy = args.training_profile == "legacy"
    model = SMPModel(
        num_classes=args.n_way,
        adapter_dim=args.adapter_dim,
        begin_layer=args.begin_layer,
        adapter_location=args.adapter_location,
        attention_locations=args.attention_locations,
        tuning=args.tuning,
        vit_model=args.vit_model,
        vit_checkpoint=args.vit_checkpoint,
        text_model=args.text_model,
        late_fusion=args.late_fusion,
        legacy_initialization=legacy,
    )
    load_source_weights(model, source_weights)
    model.to(device)

    train_loader = make_loader(support, args, shuffle=True)
    prototype_loader = train_loader if legacy else make_loader(support, args, shuffle=False)
    query_loader = make_loader(query, args, shuffle=False)
    optimizer = torch.optim.Adam(
        model.parameters() if legacy else (p for p in model.parameters() if p.requires_grad),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    scheduler = legacy_scheduler(optimizer, args.training_profile)
    criterion = nn.CrossEntropyLoss()
    def refresh(previous=None, epoch=0):
        if legacy:
            return estimate_legacy_prototypes(model, prototype_loader, args.n_way, device,
                                              previous, args.prototype_momentum, epoch)
        return estimate_prototypes(model, prototype_loader, args.n_way, device,
                                   previous, args.prototype_momentum)

    prototypes = refresh()

    best_accuracy = float("-inf")
    best_epoch = 0
    history = []
    for epoch in range(1, args.epochs + 1):
        train_metrics = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            prototypes,
            device,
            args.alpha,
            scheduler=scheduler,
            legacy=legacy,
        )
        prototypes = refresh(prototypes, epoch - 1)
        query_metrics = evaluate(model, query_loader, criterion, device, legacy=legacy)
        history.append(
            {"epoch": epoch, "train": train_metrics, "query": query_metrics}
        )
        if query_metrics["accuracy"] > best_accuracy:
            best_accuracy = query_metrics["accuracy"]
            best_epoch = epoch

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "best_epoch": best_epoch,
        "best_query_accuracy": best_accuracy,
        "history": history,
    }


def main(args: argparse.Namespace) -> None:
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    seed_everything(args.seed)
    device = resolve_device(args.device)
    if not args.pretrained_model.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {args.pretrained_model}")
    source_weights = read_source_weights(args.pretrained_model)
    args.late_fusion = resolve_late_fusion(source_weights, args.late_fusion)
    print(f"Checkpoint late fusion: {args.late_fusion}", flush=True)
    support_csv = args.few_shot_root / "fewshot.csv"
    query_csv = args.few_shot_root / "fewshot_test.csv"
    support_pool = read_annotations(support_csv)
    query_pool = read_annotations(query_csv)
    sampler = EpisodeSampler(args.seed, args.training_profile, shared_legacy_rng=True)

    session_results = []
    for class_round in range(args.class_rounds):
        selected_classes = sampler.classes(support_pool, args.n_way)
        for support_draw in range(args.support_draws):
            support, query, class_map = sampler.task(
                support_pool,
                query_pool,
                selected_classes,
                args.k_shot,
            )
            print(
                f"Class round {class_round + 1}/{args.class_rounds}, "
                f"support draw {support_draw + 1}/{args.support_draws}: "
                f"classes={selected_classes}"
            )
            result = run_session(args, support, query, device, source_weights)
            result.update(
                {
                    "class_round": class_round + 1,
                    "support_draw": support_draw + 1,
                    "selected_classes": selected_classes,
                    "class_map": class_map,
                    "support_clip_ids": support["clip_id"].astype(str).tolist(),
                }
            )
            session_results.append(result)
            print(f"  best query accuracy: {result['best_query_accuracy']:.2f}%")

    accuracies = np.asarray(
        [result["best_query_accuracy"] for result in session_results], dtype=float
    )
    # The original CLI reports the spread of the class-round averages;
    # retain the episode-level spread separately for transparent reporting.
    reported = (accuracies.reshape(args.class_rounds, args.support_draws).mean(axis=1)
                if args.training_profile == "legacy" else accuracies)
    summary = {
        "dataset": args.dataset,
        "n_way": args.n_way,
        "k_shot": args.k_shot,
        "training_profile": args.training_profile,
        "late_fusion": args.late_fusion,
        "learning_rate": args.learning_rate,
        "seed": args.seed,
        "num_sessions": len(session_results),
        "mean_accuracy": float(reported.mean()),
        "standard_deviation": float(reported.std()),
        "minimum_accuracy": float(reported.min()),
        "maximum_accuracy": float(reported.max()),
        "statistics_scope": ("class_round_means" if args.training_profile == "legacy"
                             else "episodes"),
        "episode_standard_deviation": float(accuracies.std()),
        "sessions": session_results,
    }
    output_path = args.output_dir / f"{args.experiment_name}.json"
    save_json(output_path, summary)
    print(
        f"Mean accuracy: {summary['mean_accuracy']:.2f}% +/- "
        f"{summary['standard_deviation']:.2f} over {len(session_results)} sessions"
    )
    print(f"Results: {output_path}")


if __name__ == "__main__":
    main(parse_args())
