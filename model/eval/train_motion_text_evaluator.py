"""Train the HUMOTO motion-text evaluator for R-Precision & MM-dist.

Loads the pretrained motion-only contrastive encoder and adds a text branch
(frozen CLIP + learnable projection). Trains with symmetric InfoNCE to align
motion and text in a shared embedding space.

Usage::

    python -m model.eval.train_motion_text_evaluator \
        --data_root /path/to/humoto/train \
        --test_data_root /path/to/humoto/test \
        --pretrained_evaluator_dir save_classifier/humoto_evaluator_v3_slot9 \
        --exp_name humoto_motion_text_v3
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

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from model.hoi.humoto_dataset_multiobj import HumotoMultiObjDataset
from model.eval.humoto_evaluator import (
    HumotoMotionEncoder,
    compute_feature_stats,
    load_humoto_evaluator,
)
from model.eval.humoto_motion_text_evaluator import (
    HumotoMotionTextEncoder,
    compute_matching_score,
    compute_r_precision,
    motion_text_info_nce_loss,
    save_motion_text_evaluator,
)


# ---------------------------------------------------------------------------
# Dataset wrapper (returns features + text)
# ---------------------------------------------------------------------------

class MotionTextDataset(torch.utils.data.Dataset):
    """Wraps HumotoMultiObjDataset to return (features, text) pairs."""

    def __init__(self, base_dataset, noise_std: float = 0.001):
        self.base = base_dataset
        self.noise_std = noise_std

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        item = self.base[idx]
        feat = item["features"]  # (T, D)
        if self.noise_std > 0:
            feat = feat + torch.randn_like(feat) * self.noise_std
        text = item.get("text", "")
        return feat, text


def motion_text_collate(batch):
    feats = torch.stack([b[0] for b in batch])
    texts = [b[1] for b in batch]
    return feats, texts


# ---------------------------------------------------------------------------
# Build dataset
# ---------------------------------------------------------------------------

def build_dataset(
    data_root: str,
    seq_len: int,
    object_slot_size: int,
    num_object_slots: int,
    y_up: bool,
    limit: int | None = None,
    seed: int = 42,
) -> HumotoMultiObjDataset:
    return HumotoMultiObjDataset(
        data_root=data_root,
        seq_len=seq_len,
        num_object_slots=num_object_slots,
        n_points=128,
        include_text=True,
        object_model=False,
        object_slot_size=object_slot_size,
        skip_large_objects=True,
        use_object_displacement=False,
        object_translation_relative_to_root=False,
        use_root_displacement=False,
        x0_as_condition=False,
        use_long_script_parts=False,
        deterministic_overfit=False,
        sequence_limit=limit,
        seed=seed,
        y_up=y_up,
    )


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_metrics(
    model: HumotoMotionTextEncoder,
    loader: DataLoader,
    device: torch.device,
    feat_mean: torch.Tensor | None,
    feat_std: torch.Tensor | None,
) -> dict:
    """Compute R-Precision and MM-dist on a dataloader."""
    model.eval()
    all_motion_embs = []
    all_text_embs = []

    for feats, texts in loader:
        feats = feats.to(device)
        if feat_mean is not None:
            feats = (feats - feat_mean) / feat_std

        z_m = model.encode_motion(feats)
        z_t = model.encode_text(texts)
        all_motion_embs.append(z_m.cpu())
        all_text_embs.append(z_t.cpu())

    motion_embs = torch.cat(all_motion_embs, dim=0)
    text_embs = torch.cat(all_text_embs, dim=0)

    rp = compute_r_precision(motion_embs, text_embs, top_k=(1, 2, 3))
    mm_dist = compute_matching_score(motion_embs, text_embs)

    return {**rp, "MM_dist": mm_dist}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Train HUMOTO motion-text evaluator"
    )
    # Data
    parser.add_argument("--data_root", type=str, required=True)
    parser.add_argument("--test_data_root", type=str, default=None)
    parser.add_argument("--object_slot_size", type=int, default=9)
    parser.add_argument("--num_object_slots", type=int, default=2)
    parser.add_argument("--seq_len", type=int, default=60)
    parser.add_argument("--y_up", action="store_true", default=True)
    parser.add_argument("--sequence_limit", type=int, default=None)

    # Pretrained motion encoder
    parser.add_argument(
        "--pretrained_evaluator_dir", type=str, required=True,
        help="Dir with pretrained motion-only evaluator (args.json + best.pt)",
    )
    parser.add_argument(
        "--freeze_motion_encoder", action="store_true",
        help="Freeze the motion encoder entirely (only train projections)",
    )
    parser.add_argument(
        "--motion_encoder_lr_scale", type=float, default=0.1,
        help="LR multiplier for motion encoder params (if not frozen)",
    )

    # Model
    parser.add_argument("--shared_dim", type=int, default=256)
    parser.add_argument("--clip_model", type=str, default="ViT-B/32")

    # Training
    parser.add_argument("--exp_name", type=str, default="humoto_motion_text_v3")
    parser.add_argument("--n_epochs", type=int, default=300)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--temperature", type=float, default=0.07)
    parser.add_argument("--noise_std", type=float, default=0.001)
    parser.add_argument("--save_interval", type=int, default=10)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--normalize_features", action="store_true", default=True)

    # Logging
    parser.add_argument("--no_wandb", action="store_true")
    parser.add_argument("--wandb_project", type=str, default="humoto_evaluator")

    args = parser.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    save_dir = os.path.join("save_classifier", args.exp_name)
    os.makedirs(save_dir, exist_ok=True)

    # ── Load pretrained motion encoder ────────────────────────────────────
    print(f"Loading pretrained motion encoder from {args.pretrained_evaluator_dir}")
    pretrained_model, pretrained_args, feat_mean, feat_std = load_humoto_evaluator(
        args.pretrained_evaluator_dir, device=str(device),
    )
    n_features = pretrained_args["n_features"]
    print(f"  Motion encoder: {n_features} features, {pretrained_model.hidden_dim} hidden_dim")

    if feat_mean is not None:
        feat_mean = feat_mean.to(device)
        feat_std = feat_std.to(device)

    # ── Build motion-text model ───────────────────────────────────────────
    model = HumotoMotionTextEncoder(
        motion_encoder=pretrained_model,
        clip_model_name=args.clip_model,
        shared_dim=args.shared_dim,
        device=str(device),
    ).to(device)

    # ── Datasets ──────────────────────────────────────────────────────────
    print("Loading training data...")
    train_ds = build_dataset(
        args.data_root, args.seq_len, args.object_slot_size,
        args.num_object_slots, args.y_up, args.sequence_limit, args.seed,
    )
    print(f"  Train sequences: {len(train_ds)}")

    # Recompute feature stats if not available
    if feat_mean is None and args.normalize_features:
        print("Computing feature statistics...")
        feat_mean, feat_std = compute_feature_stats(train_ds, max_samples=3000)
        feat_mean, feat_std = feat_mean.to(device), feat_std.to(device)

    train_wrapper = MotionTextDataset(train_ds, noise_std=args.noise_std)
    train_loader = DataLoader(
        train_wrapper, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, collate_fn=motion_text_collate,
        drop_last=True, persistent_workers=args.num_workers > 0,
    )

    test_loader = None
    if args.test_data_root:
        print("Loading test data...")
        test_ds = build_dataset(
            args.test_data_root, args.seq_len, args.object_slot_size,
            args.num_object_slots, args.y_up, args.sequence_limit, args.seed,
        )
        test_wrapper = MotionTextDataset(test_ds, noise_std=0.0)
        test_loader = DataLoader(
            test_wrapper, batch_size=args.batch_size, shuffle=False,
            num_workers=min(args.num_workers, 2), collate_fn=motion_text_collate,
            drop_last=False,
        )
        print(f"  Test sequences: {len(test_ds)}")

    # ── Optimizer with differential LR ────────────────────────────────────
    param_groups = [
        {
            "params": list(model.text_projection.parameters())
            + list(model.motion_text_projection.parameters()),
            "lr": args.lr,
        },
    ]

    if args.freeze_motion_encoder:
        print("  Freezing motion encoder")
        for p in model.motion_encoder.parameters():
            p.requires_grad = False
    else:
        motion_lr = args.lr * args.motion_encoder_lr_scale
        param_groups.append({
            "params": list(model.motion_encoder.parameters()),
            "lr": motion_lr,
        })
        print(f"  Motion encoder LR: {motion_lr:.1e} (scale={args.motion_encoder_lr_scale})")

    optimizer = torch.optim.AdamW(
        param_groups, weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.n_epochs, eta_min=1e-6,
    )

    # ── Save args ─────────────────────────────────────────────────────────
    args_dict = vars(args)
    args_dict["n_features"] = n_features
    args_dict["hidden_dim"] = pretrained_model.hidden_dim
    args_dict["num_layers"] = pretrained_args.get("num_layers", 4)
    args_dict["nhead"] = pretrained_args.get("nhead", 4)
    args_dict["dim_feedforward"] = pretrained_args.get("dim_feedforward", 512)
    args_dict["projection_dim"] = pretrained_args.get("projection_dim", 128)
    args_dict["clip_dim"] = 512
    with open(os.path.join(save_dir, "args.json"), "w") as f:
        json.dump(args_dict, f, indent=4)

    # ── Wandb ─────────────────────────────────────────────────────────────
    use_wandb = not args.no_wandb
    if use_wandb:
        try:
            import wandb
            wandb.init(project=args.wandb_project, name=args.exp_name, config=args_dict)
        except ImportError:
            print("wandb not available")
            use_wandb = False

    # ── Training ──────────────────────────────────────────────────────────
    best_rp1 = 0.0
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"\nTrainable params: {n_trainable:,} / {n_total:,}")
    print(f"Training for {args.n_epochs} epochs, batch_size={args.batch_size}")
    print()

    for epoch in tqdm(range(args.n_epochs), desc="Epochs"):
        model.train()
        # Keep CLIP frozen
        model.clip_model.eval()

        running_loss = 0.0
        n_batches = 0

        for feats, texts in train_loader:
            feats = feats.to(device)
            if feat_mean is not None:
                feats = (feats - feat_mean) / feat_std

            z_motion, z_text = model(feats, texts)
            loss = motion_text_info_nce_loss(z_motion, z_text, args.temperature)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            n_batches += 1

        scheduler.step()
        avg_loss = running_loss / max(n_batches, 1)

        log_dict = {"train_loss": avg_loss, "lr": optimizer.param_groups[0]["lr"]}

        # ── Periodic evaluation ───────────────────────────────────────
        if (epoch + 1) % args.save_interval == 0 or epoch == args.n_epochs - 1:
            # Evaluate on train
            train_metrics = evaluate_metrics(
                model, train_loader, device, feat_mean, feat_std,
            )
            log_dict.update({f"train_{k}": v for k, v in train_metrics.items()})

            msg = (
                f"Epoch {epoch}: loss={avg_loss:.4f}  "
                f"train R@1={train_metrics['R_precision_top_1']:.4f}  "
                f"R@3={train_metrics['R_precision_top_3']:.4f}  "
                f"MM-dist={train_metrics['MM_dist']:.4f}"
            )

            # Evaluate on test
            test_rp1 = train_metrics["R_precision_top_1"]
            if test_loader is not None:
                test_metrics = evaluate_metrics(
                    model, test_loader, device, feat_mean, feat_std,
                )
                log_dict.update({f"test_{k}": v for k, v in test_metrics.items()})
                test_rp1 = test_metrics["R_precision_top_1"]
                msg += (
                    f"  | test R@1={test_metrics['R_precision_top_1']:.4f}  "
                    f"R@3={test_metrics['R_precision_top_3']:.4f}  "
                    f"MM-dist={test_metrics['MM_dist']:.4f}"
                )

            print(msg)

            # Save latest
            state = {
                "motion_encoder": model.motion_encoder.state_dict(),
                "text_projection": model.text_projection.state_dict(),
                "motion_text_projection": model.motion_text_projection.state_dict(),
            }
            torch.save(state, os.path.join(save_dir, "latest.pt"))

            # Save best (by R-Precision top-1)
            if test_rp1 > best_rp1:
                best_rp1 = test_rp1
                save_motion_text_evaluator(
                    model, save_dir, args_dict,
                    feat_mean=feat_mean.cpu() if feat_mean is not None else None,
                    feat_std=feat_std.cpu() if feat_std is not None else None,
                )
                print(f"  -> New best R@1: {best_rp1:.4f}")

        if use_wandb:
            import wandb
            wandb.log(log_dict, step=epoch)

    print(f"\nTraining complete. Best R@1: {best_rp1:.4f}")
    print(f"Checkpoint saved to: {save_dir}")

    if use_wandb:
        import wandb
        wandb.finish()


if __name__ == "__main__":
    main()
