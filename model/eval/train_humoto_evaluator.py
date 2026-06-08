"""Train a HUMOTO motion evaluator using InfoNCE contrastive learning.

This script trains a ``HumotoMotionEncoder`` on HUMOTO two-object motion
sequences so that its latent embedding space can be used for computing
FID / diversity / multimodality metrics on generated samples.

Usage::

    python -m model.eval.train_humoto_evaluator \\
        --data_root /path/to/humoto/train \\
        --exp_name humoto_eval_v1 \\
        --object_slot_size 9

See ``scripts/train_humoto_evaluator.sh`` for a ready-made command.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from functools import partial

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

# Ensure repo root is importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from model.hoi.humoto_dataset_multiobj import HumotoMultiObjDataset
from model.eval.humoto_evaluator import (
    ContrastiveHumotoWrapper,
    HumotoMotionEncoder,
    compute_feature_stats,
    contrastive_collate,
    humoto_n_features,
    info_nce_loss,
    save_humoto_evaluator,
)


def build_dataset(
    data_root: str,
    seq_len: int,
    object_slot_size: int,
    num_object_slots: int,
    limit: int | None,
    seed: int | None,
    y_up: bool,
) -> HumotoMultiObjDataset:
    """Create a HumotoMultiObjDataset for evaluator training.

    Key choices:
    * ``normalizer=None`` — the evaluator operates on raw feature space.
    * ``use_long_script_parts=False`` — each idx = one sequence with random
      temporal crop (needed for contrastive augmentation).
    * ``deterministic_overfit=False`` — random cropping is essential.
    """
    ds = HumotoMultiObjDataset(
        data_root=data_root,
        seq_len=seq_len,
        num_object_slots=num_object_slots,
        n_points=128,
        include_text=True,
        object_model=False,        # evaluator doesn't need point clouds
        object_slot_size=object_slot_size,
        skip_large_objects=True,
        use_object_displacement=False,   # raw absolute poses
        object_translation_relative_to_root=False,
        use_root_displacement=False,
        x0_as_condition=False,
        use_long_script_parts=False,     # full-sequence random crops
        deterministic_overfit=False,
        sequence_limit=limit,
        seed=seed,
        y_up=y_up,
    )
    return ds


def evaluate_alignment(
    model: HumotoMotionEncoder,
    loader: DataLoader,
    device: torch.device,
    feat_mean: torch.Tensor | None,
    feat_std: torch.Tensor | None,
) -> float:
    """Evaluate contrastive alignment accuracy on a DataLoader.

    For each pair of augmented views, check whether the closest embedding
    in the batch is the positive partner.  Returns top-1 accuracy in [0, 1].
    """
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for f1, f2, _ in loader:
            f1, f2 = f1.to(device), f2.to(device)
            if feat_mean is not None:
                f1 = (f1 - feat_mean) / feat_std
                f2 = (f2 - feat_mean) / feat_std
            z1 = model(f1)  # (B, proj_dim), L2-normalised
            z2 = model(f2)
            sim = torch.mm(z1, z2.t())  # (B, B)
            preds = sim.argmax(dim=1)
            targets = torch.arange(z1.shape[0], device=device)
            correct += (preds == targets).sum().item()
            total += z1.shape[0]
    return correct / max(total, 1)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train HUMOTO motion evaluator (contrastive)",
    )
    # Data
    parser.add_argument("--data_root", type=str, required=True,
                        help="Path to HUMOTO train sequences directory")
    parser.add_argument("--test_data_root", type=str, default=None,
                        help="Path to HUMOTO test sequences (optional, for alignment eval)")
    parser.add_argument("--object_slot_size", type=int, default=9,
                        choices=[9, 12, 18])
    parser.add_argument("--num_object_slots", type=int, default=2)
    parser.add_argument("--seq_len", type=int, default=60,
                        help="Sequence crop length for evaluator training")
    parser.add_argument("--y_up", action="store_true",
                        help="Use Y-up coordinate system")
    parser.add_argument("--sequence_limit", type=int, default=None,
                        help="Limit number of sequences (for debugging)")

    # Model
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--num_layers", type=int, default=4)
    parser.add_argument("--nhead", type=int, default=4)
    parser.add_argument("--dim_feedforward", type=int, default=512)
    parser.add_argument("--projection_dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.1)

    # Training
    parser.add_argument("--exp_name", type=str, default="humoto_evaluator",
                        help="Experiment name for checkpoints")
    parser.add_argument("--n_epochs", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--temperature", type=float, default=0.07,
                        help="InfoNCE temperature")
    parser.add_argument("--noise_std", type=float, default=0.002,
                        help="Gaussian noise augmentation std")
    parser.add_argument("--save_interval", type=int, default=10)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--normalize_features", action="store_true",
                        help="Z-normalise input features using training stats")

    # Logging
    parser.add_argument("--no_wandb", action="store_true")
    parser.add_argument("--wandb_project", type=str,
                        default="humoto_evaluator")

    args = parser.parse_args()

    # ── Reproducibility ───────────────────────────────────────────────────
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device(
        args.device if torch.cuda.is_available() else "cpu"
    )

    # ── Save directory ────────────────────────────────────────────────────
    save_dir = os.path.join("save_classifier", args.exp_name)
    os.makedirs(save_dir, exist_ok=True)

    # ── Datasets ──────────────────────────────────────────────────────────
    print("Loading training data...")
    train_ds = build_dataset(
        data_root=args.data_root,
        seq_len=args.seq_len,
        object_slot_size=args.object_slot_size,
        num_object_slots=args.num_object_slots,
        limit=args.sequence_limit,
        seed=args.seed,
        y_up=args.y_up,
    )
    n_features = train_ds.n_feats
    print(f"  Training sequences: {len(train_ds)}, features: {n_features}")

    # Feature normalisation stats (optional)
    feat_mean, feat_std = None, None
    if args.normalize_features:
        print("Computing feature statistics...")
        feat_mean, feat_std = compute_feature_stats(train_ds, max_samples=3000)
        feat_mean = feat_mean.to(device)
        feat_std = feat_std.to(device)
        print(f"  Feature mean range: [{feat_mean.min():.4f}, {feat_mean.max():.4f}]")
        print(f"  Feature std  range: [{feat_std.min():.4f}, {feat_std.max():.4f}]")

    train_wrapper = ContrastiveHumotoWrapper(train_ds, noise_std=args.noise_std)
    train_loader = DataLoader(
        train_wrapper,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=contrastive_collate,
        drop_last=True,
        persistent_workers=args.num_workers > 0,
    )

    test_loader = None
    if args.test_data_root:
        print("Loading test data...")
        test_ds = build_dataset(
            data_root=args.test_data_root,
            seq_len=args.seq_len,
            object_slot_size=args.object_slot_size,
            num_object_slots=args.num_object_slots,
            limit=args.sequence_limit,
            seed=args.seed,
            y_up=args.y_up,
        )
        test_wrapper = ContrastiveHumotoWrapper(test_ds, noise_std=0.0)
        test_loader = DataLoader(
            test_wrapper,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=min(args.num_workers, 2),
            collate_fn=contrastive_collate,
            drop_last=False,
        )
        print(f"  Test sequences: {len(test_ds)}")

    # ── Model ─────────────────────────────────────────────────────────────
    model = HumotoMotionEncoder(
        n_features=n_features,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        nhead=args.nhead,
        dim_feedforward=args.dim_feedforward,
        dropout=args.dropout,
        projection_dim=args.projection_dim,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params:,}")

    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.n_epochs, eta_min=1e-6,
    )

    # ── Save args ─────────────────────────────────────────────────────────
    args_dict = vars(args)
    args_dict["n_features"] = n_features
    with open(os.path.join(save_dir, "args.json"), "w") as f:
        json.dump(args_dict, f, indent=4)

    # ── Wandb ─────────────────────────────────────────────────────────────
    use_wandb = not args.no_wandb
    if use_wandb:
        try:
            import wandb
            wandb.init(
                project=args.wandb_project,
                name=args.exp_name,
                config=args_dict,
            )
        except ImportError:
            print("wandb not installed, disabling logging")
            use_wandb = False

    # ── Training loop ─────────────────────────────────────────────────────
    best_alignment = 0.0

    for epoch in tqdm(range(args.n_epochs), desc="Epochs"):
        model.train()
        running_loss = 0.0
        n_batches = 0

        for f1, f2, _ in train_loader:
            f1, f2 = f1.to(device), f2.to(device)

            # Optional feature normalisation
            if feat_mean is not None:
                f1 = (f1 - feat_mean) / feat_std
                f2 = (f2 - feat_mean) / feat_std

            z1 = model(f1)
            z2 = model(f2)
            loss = info_nce_loss(z1, z2, temperature=args.temperature)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            n_batches += 1

        scheduler.step()
        avg_loss = running_loss / max(n_batches, 1)

        log_dict = {
            "train_loss": avg_loss,
            "lr": optimizer.param_groups[0]["lr"],
        }

        # ── Periodic evaluation ───────────────────────────────────────
        if (epoch + 1) % args.save_interval == 0 or epoch == args.n_epochs - 1:
            # Train alignment
            train_align = evaluate_alignment(
                model, train_loader, device, feat_mean, feat_std,
            )
            log_dict["train_alignment"] = train_align

            # Test alignment (if available)
            if test_loader is not None:
                test_align = evaluate_alignment(
                    model, test_loader, device, feat_mean, feat_std,
                )
                log_dict["test_alignment"] = test_align
                print(
                    f"Epoch {epoch}: loss={avg_loss:.4f}  "
                    f"train_align={train_align:.4f}  "
                    f"test_align={test_align:.4f}"
                )
            else:
                test_align = train_align
                print(
                    f"Epoch {epoch}: loss={avg_loss:.4f}  "
                    f"train_align={train_align:.4f}"
                )

            # Save best + latest
            torch.save(
                model.state_dict(),
                os.path.join(save_dir, "latest.pt"),
            )
            if test_align > best_alignment:
                best_alignment = test_align
                save_humoto_evaluator(
                    model, save_dir, args_dict,
                    feat_mean=feat_mean.cpu() if feat_mean is not None else None,
                    feat_std=feat_std.cpu() if feat_std is not None else None,
                )
                print(f"  -> New best alignment: {best_alignment:.4f}")

        if use_wandb:
            wandb.log(log_dict, step=epoch)

    # Final save if no test data was provided (best = latest)
    if test_loader is None:
        save_humoto_evaluator(
            model, save_dir, args_dict,
            feat_mean=feat_mean.cpu() if feat_mean is not None else None,
            feat_std=feat_std.cpu() if feat_std is not None else None,
        )

    print(f"\nTraining complete. Best alignment: {best_alignment:.4f}")
    print(f"Checkpoint saved to: {save_dir}")

    if use_wandb:
        wandb.finish()


if __name__ == "__main__":
    main()
