"""Train the HuMoTo joints motion-text evaluator.

Trains HumotoJointsMotionTextEncoder from scratch using symmetric InfoNCE
between FK joint-position motion features and frozen CLIP text embeddings.

Feature vector per frame
------------------------
* Human  : 65 Mixamo FK joint positions (global XYZ, root-centred) = 195 dims
* Objects: 2 × 3 world translations (root-centred)                 = 6 dims
* Total  : 201 dims

Usage:
    python -m eval.train_humoto_evaluator \
        --humoto_dataset_path /path/to/humoto_0805_2moving_random1cut_v3 \
        --save_dir outputs/humoto_evaluator
"""

from __future__ import annotations

import argparse
import json
import os
import random
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from eval.humoto_eval_utils import load_humoto_sequence
from eval.humoto_joints_evaluator import (
    HumotoJointsMotionEncoder,
    HumotoJointsMotionTextEncoder,
    compute_feature_stats,
    compute_matching_score,
    compute_r_precision,
    motion_text_info_nce_loss,
    save_joints_evaluator,
    load_joints_evaluator,
)
from human_model.human_model import HUMAN_MODEL_DIR, HumanModelDifferentiable
from human_model.bone_names import MIXAMO_BONE_NAMES


# ---------------------------------------------------------------------------
# FK feature extraction helpers
# ---------------------------------------------------------------------------

N_BONES = len(MIXAMO_BONE_NAMES)
ROOT_BONE = MIXAMO_BONE_NAMES[0]
BONE_TO_IDX = {b: i for i, b in enumerate(MIXAMO_BONE_NAMES)}
N_FEATS = N_BONES * 3 + 6  # 195 + 6 = 201


def _build_pose_params_torch(
    armature_pose_params: Dict[str, np.ndarray],
    start: int,
    end: int,
    target_len: int,
) -> Dict[str, torch.Tensor]:
    """Build {bone: (T, 4, 4)} dict for HumanModelDifferentiable from a raw numpy armature."""
    from pytorch3d.transforms import quaternion_to_matrix as p3d_quat_to_mat

    window_len = end - start
    root_pose = armature_pose_params[ROOT_BONE].astype(np.float32)
    root_trans_raw = root_pose[start:end, 4:7]
    if window_len < target_len:
        pad = np.repeat(root_trans_raw[-1:], target_len - window_len, axis=0)
        root_trans_raw = np.concatenate([root_trans_raw, pad], axis=0)
    root_trans_t = torch.from_numpy(root_trans_raw).float()  # (T, 3)
    zeros_t = torch.zeros(target_len, 3)

    pose_params: Dict[str, torch.Tensor] = {}
    for bone_name in MIXAMO_BONE_NAMES:
        pose = armature_pose_params[bone_name].astype(np.float32)
        quat = pose[start:end, :4]  # (window, 4) w,x,y,z
        if window_len < target_len:
            pad = np.repeat(quat[-1:], target_len - window_len, axis=0)
            quat = np.concatenate([quat, pad], axis=0)
        # pytorch3d expects [w,x,y,z] → same convention as HuMoTo
        rot = p3d_quat_to_mat(torch.from_numpy(quat).float())  # (T, 3, 3)
        trans = root_trans_t if bone_name == ROOT_BONE else zeros_t
        tfm = torch.eye(4).unsqueeze(0).expand(target_len, -1, -1).clone()
        tfm[:, :3, :3] = rot
        tfm[:, :3, 3] = trans
        pose_params[bone_name] = tfm
    return pose_params


def compute_fk_joint_positions(
    armature_pose_params: Dict[str, np.ndarray],
    fk_model: HumanModelDifferentiable,
    start: int,
    end: int,
    target_len: int,
) -> np.ndarray:
    """Run FK and return root-centred joint positions (T, N_BONES*3)."""
    pose_params = _build_pose_params_torch(armature_pose_params, start, end, target_len)
    with torch.no_grad():
        bone_tfms = fk_model.compute_bone_transforms(pose_params)
        joint_pos = fk_model.compute_joint_positions(pose_params, bone_tfms)

    joints = np.stack([joint_pos[b].numpy() for b in MIXAMO_BONE_NAMES], axis=1)  # (T, N, 3)
    root_pos = joint_pos[ROOT_BONE].numpy()  # (T, 3)
    joints = joints - root_pos[:, None, :]
    return joints.reshape(target_len, -1).astype(np.float32)  # (T, 195)


def extract_fk_features(
    armature_pose_params: Dict[str, np.ndarray],
    object_pose_params: Dict[str, np.ndarray],
    object_names: List[str],
    fk_model: HumanModelDifferentiable,
    seq_len: int = 60,
    num_object_slots: int = 2,
    deterministic: bool = False,
    noise_std: float = 0.001,
) -> torch.Tensor:
    """Extract FK joint features + root-centred object translations.

    Returns (T, N_FEATS) tensor.
    """
    total_len = next(iter(armature_pose_params.values())).shape[0]
    if total_len <= seq_len or deterministic:
        start, end = 0, min(seq_len, total_len)
    else:
        start = random.randint(0, total_len - seq_len)
        end = start + seq_len
    target_len = seq_len

    # FK human features (T, 195)
    human_feats = compute_fk_joint_positions(
        armature_pose_params, fk_model, start, end, target_len
    )

    # Root absolute position for centring objects
    root_pose = armature_pose_params[ROOT_BONE].astype(np.float32)
    root_trans = root_pose[start:end, 4:7]
    window_len = end - start
    if window_len < target_len:
        pad = np.repeat(root_trans[-1:], target_len - window_len, axis=0)
        root_trans = np.concatenate([root_trans, pad], axis=0)

    # Object translations, root-centred (T, num_object_slots * 3)
    obj_slots = []
    for si in range(num_object_slots):
        if si < len(object_names):
            name = object_names[si]
            if name in object_pose_params:
                obj_pose = object_pose_params[name].astype(np.float32)
                trans = obj_pose[start:end, 4:7]
                if window_len < target_len:
                    pad = np.repeat(trans[-1:], target_len - window_len, axis=0)
                    trans = np.concatenate([trans, pad], axis=0)
                obj_slots.append(trans - root_trans)
                continue
        obj_slots.append(np.zeros((target_len, 3), dtype=np.float32))

    obj_feats = np.concatenate(obj_slots, axis=1)  # (T, num_object_slots*3)
    feats = np.concatenate([human_feats, obj_feats], axis=1)  # (T, D)
    feats_t = torch.from_numpy(feats).float()

    if noise_std > 0:
        feats_t = feats_t + torch.randn_like(feats_t) * noise_std

    return feats_t  # (T, D)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

def _read_text_from_yaml(pkl_path: str) -> str:
    """Read the short_script / script / description text from a YAML companion."""
    import yaml
    yaml_path = pkl_path.replace(".pkl", ".yaml")
    if not os.path.exists(yaml_path):
        return ""
    with open(yaml_path) as f:
        meta = yaml.safe_load(f)
    text = (
        meta.get("short_script")
        or meta.get("script")
        or meta.get("description")
        or meta.get("name", "")
    )
    if isinstance(text, list):
        text = text[0] if text else ""
    return str(text)


class HumotoJointsDataset(Dataset):
    """FK joint positions + object translations for HuMoTo evaluator training."""

    def __init__(
        self,
        split_dir: str,
        fk_model: HumanModelDifferentiable,
        seq_len: int = 60,
        num_object_slots: int = 2,
        noise_std: float = 0.001,
        deterministic: bool = False,
        lim: Optional[int] = None,
    ) -> None:
        self.fk_model = fk_model
        self.seq_len = seq_len
        self.num_object_slots = num_object_slots
        self.noise_std = noise_std
        self.deterministic = deterministic

        self.entries: List[Tuple[str, str]] = []  # (pkl_path, text)
        for seq_dir in sorted(os.listdir(split_dir)):
            seq_path = os.path.join(split_dir, seq_dir)
            if not os.path.isdir(seq_path):
                continue
            for fname in os.listdir(seq_path):
                if fname.endswith(".pkl"):
                    pkl_path = os.path.join(seq_path, fname)
                    self.entries.append(pkl_path)
                    break
            if lim is not None and len(self.entries) >= lim:
                break

        print(f"  {os.path.basename(split_dir)}: {len(self.entries)} sequences")

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, idx: int) -> Dict:
        pkl_path = self.entries[idx]
        arm, obj, obj_names, _ = load_humoto_sequence(pkl_path)
        text = _read_text_from_yaml(pkl_path)

        feats = extract_fk_features(
            arm, obj, obj_names,
            fk_model=self.fk_model,
            seq_len=self.seq_len,
            num_object_slots=self.num_object_slots,
            deterministic=self.deterministic,
            noise_std=self.noise_std,
        )
        return {"features": feats, "text": text, "pkl_path": pkl_path}


# ---------------------------------------------------------------------------
# Contrastive pair wrapper
# ---------------------------------------------------------------------------

class ContrastivePairWrapper(Dataset):
    """Returns (view1_features, view2_features, text) for contrastive training."""

    def __init__(self, base: HumotoJointsDataset) -> None:
        self.base = base

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int):
        item1 = self.base[idx]
        item2 = self.base[idx]
        return item1["features"], item2["features"], item1["text"]


def pair_collate_fn(batch):
    f1 = torch.stack([b[0] for b in batch])
    f2 = torch.stack([b[1] for b in batch])
    texts = [b[2] for b in batch]
    return f1, f2, texts


def collate_fn(batch):
    feats = torch.stack([b["features"] for b in batch])
    texts = [b["text"] for b in batch]
    return feats, texts


# ---------------------------------------------------------------------------
# Motion-motion InfoNCE (between two augmented views of the same sequence)
# ---------------------------------------------------------------------------

def motion_motion_info_nce_loss(
    z1: torch.Tensor, z2: torch.Tensor, temperature: float = 0.07
) -> torch.Tensor:
    B = z1.shape[0]
    z = torch.cat([z1, z2], dim=0)
    sim = torch.mm(z, z.t()) / temperature
    mask = torch.eye(2 * B, device=z.device, dtype=torch.bool)
    sim.masked_fill_(mask, -1e9)
    labels = torch.cat([
        torch.arange(B, 2 * B, device=z.device),
        torch.arange(0, B, device=z.device),
    ])
    return torch.nn.functional.cross_entropy(sim, labels)


# ---------------------------------------------------------------------------
# Evaluation loop
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_metrics(
    model: HumotoJointsMotionTextEncoder,
    loader: DataLoader,
    device: torch.device,
    feat_mean: Optional[torch.Tensor],
    feat_std: Optional[torch.Tensor],
) -> dict:
    model.eval()
    all_m, all_t = [], []
    for feats, texts in loader:
        feats = feats.to(device)
        if feat_mean is not None:
            feats = (feats - feat_mean) / feat_std
        all_m.append(model.encode_motion(feats).cpu())
        all_t.append(model.encode_text(texts).cpu())
    m_emb = torch.cat(all_m)
    t_emb = torch.cat(all_t)
    rp = compute_r_precision(m_emb, t_emb)
    mm = compute_matching_score(m_emb, t_emb)
    return {**rp, "MM_dist": mm}


# ---------------------------------------------------------------------------
# Public loader (used by eval_humoto_metrics)
# ---------------------------------------------------------------------------

def load_evaluator(evaluator_dir: str, device: torch.device):
    """Load a trained HuMoTo joints evaluator. Returns (model, feat_mean, feat_std)."""
    dev_str = str(device)
    model, feat_mean, feat_std = load_joints_evaluator(evaluator_dir, device=dev_str)
    if feat_mean is not None:
        feat_mean = feat_mean.to(device)
        feat_std = feat_std.to(device)
    return model, feat_mean, feat_std


# ---------------------------------------------------------------------------
# Main training
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser()
    # Data
    parser.add_argument("--humoto_dataset_path", type=str, required=True,
                        help="Root of HuMoTo dataset (contains train/ and test/ subdirs)")
    parser.add_argument("--save_dir", type=str, required=True)
    parser.add_argument("--seq_len", type=int, default=60)
    parser.add_argument("--num_object_slots", type=int, default=2, choices=[1, 2])
    parser.add_argument("--sequence_limit", type=int, default=None)

    # Model
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--num_layers", type=int, default=4)
    parser.add_argument("--nhead", type=int, default=4)
    parser.add_argument("--dim_feedforward", type=int, default=512)
    parser.add_argument("--projection_dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--shared_dim", type=int, default=256)
    parser.add_argument("--clip_model", type=str, default="ViT-B/32")

    # Training
    parser.add_argument("--n_epochs", type=int, default=300)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--temperature", type=float, default=0.07)
    parser.add_argument("--noise_std", type=float, default=0.001)
    parser.add_argument("--mm_loss_weight", type=float, default=1.0)
    parser.add_argument("--normalize_features", action="store_true", default=True)
    parser.add_argument("--save_interval", type=int, default=10)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--debug", action="store_true")

    # Logging
    parser.add_argument("--no_wandb", action="store_true")
    parser.add_argument("--wandb_project", type=str, default="humoto_joints_evaluator")
    parser.add_argument("--exp_name", type=str, default="humoto_joints_evaluator")

    args = parser.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    os.makedirs(args.save_dir, exist_ok=True)

    lim = 20 if args.debug else args.sequence_limit
    n_features = N_BONES * 3 + args.num_object_slots * 3

    # ── FK model (shared, CPU) ──────────────────────────────────────────
    print("Loading FK model …")
    fk_path = os.path.join(HUMAN_MODEL_DIR, "human_model_mixamo_bone_yup.json")
    fk_model = HumanModelDifferentiable(character_data_path=fk_path, device="cpu")
    fk_model.eval()

    # ── Datasets ─────────────────────────────────────────────────────────
    print("Loading training data …")
    train_ds = HumotoJointsDataset(
        os.path.join(args.humoto_dataset_path, "train"),
        fk_model=fk_model,
        seq_len=args.seq_len,
        num_object_slots=args.num_object_slots,
        noise_std=args.noise_std,
        deterministic=False,
        lim=lim,
    )
    print(f"  n_features per frame: {n_features}")

    feat_mean, feat_std = None, None
    if args.normalize_features:
        print("Computing feature statistics …")
        stats_ds = HumotoJointsDataset(
            os.path.join(args.humoto_dataset_path, "train"),
            fk_model=fk_model,
            seq_len=args.seq_len,
            num_object_slots=args.num_object_slots,
            noise_std=0.0,
            deterministic=True,
            lim=lim,
        )
        feat_mean, feat_std = compute_feature_stats(stats_ds, max_samples=3000)
        feat_mean = feat_mean.to(device)
        feat_std = feat_std.to(device)
        print(f"  mean ∈ [{feat_mean.min():.3f}, {feat_mean.max():.3f}]  "
              f"std ∈ [{feat_std.min():.3f}, {feat_std.max():.3f}]")

    train_pair_ds = ContrastivePairWrapper(train_ds)
    train_loader = DataLoader(
        train_pair_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=pair_collate_fn,
        drop_last=True,
        persistent_workers=args.num_workers > 0,
    )
    eval_train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=min(args.num_workers, 2),
        collate_fn=collate_fn,
        drop_last=False,
    )

    test_loader = None
    test_data_root = os.path.join(args.humoto_dataset_path, "test")
    if os.path.isdir(test_data_root):
        print("Loading test data …")
        test_ds = HumotoJointsDataset(
            test_data_root,
            fk_model=fk_model,
            seq_len=args.seq_len,
            num_object_slots=args.num_object_slots,
            noise_std=0.0,
            deterministic=False,
            lim=lim,
        )
        test_loader = DataLoader(
            test_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=min(args.num_workers, 2),
            collate_fn=collate_fn,
            drop_last=False,
        )

    # ── Model ──────────────────────────────────────────────────────────
    motion_enc = HumotoJointsMotionEncoder(
        n_features=n_features,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        nhead=args.nhead,
        dim_feedforward=args.dim_feedforward,
        dropout=args.dropout,
        projection_dim=args.projection_dim,
    )
    model = HumotoJointsMotionTextEncoder(
        motion_encoder=motion_enc,
        clip_model_name=args.clip_model,
        shared_dim=args.shared_dim,
        device=str(device),
    ).to(device)

    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable params: {n_trainable:,}")

    # ── Optimizer ──────────────────────────────────────────────────────
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.n_epochs, eta_min=1e-6,
    )

    # ── Save args ──────────────────────────────────────────────────────
    args_dict = {**vars(args), "n_features": n_features, "clip_dim": 512}
    with open(os.path.join(args.save_dir, "args.json"), "w") as f:
        json.dump(args_dict, f, indent=4)

    # ── Wandb ──────────────────────────────────────────────────────────
    use_wandb = not args.no_wandb
    if use_wandb:
        try:
            import wandb
            wandb.init(project=args.wandb_project, name=args.exp_name, config=args_dict)
        except ImportError:
            use_wandb = False

    # ── Training loop ──────────────────────────────────────────────────
    best_score = 0.0
    print(f"\nTraining for {args.n_epochs} epochs …\n")

    for epoch in tqdm(range(args.n_epochs), desc="Epochs"):
        model.train()
        model.clip_model.eval()

        total_loss = 0.0
        n_batches = 0

        for f1, f2, texts in train_loader:
            f1, f2 = f1.to(device), f2.to(device)
            if feat_mean is not None:
                f1 = (f1 - feat_mean) / feat_std
                f2 = (f2 - feat_mean) / feat_std

            z_m, z_t = model(f1, texts)
            loss = motion_text_info_nce_loss(z_m, z_t, args.temperature)

            if args.mm_loss_weight > 0:
                z_m2 = model.encode_motion(f2)
                loss = loss + args.mm_loss_weight * motion_motion_info_nce_loss(
                    z_m, z_m2, args.temperature
                )

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            n_batches += 1

        scheduler.step()
        avg_loss = total_loss / max(n_batches, 1)
        log = {"train_loss": avg_loss, "lr": optimizer.param_groups[0]["lr"]}

        if (epoch + 1) % args.save_interval == 0 or epoch == args.n_epochs - 1:
            train_m = evaluate_metrics(model, eval_train_loader, device, feat_mean, feat_std)
            log.update({f"train_{k}": v for k, v in train_m.items()})

            msg = (f"Epoch {epoch:4d}: loss={avg_loss:.4f}  "
                   f"train R@1={train_m['R_precision_top_1']:.4f}  "
                   f"R@3={train_m['R_precision_top_3']:.4f}  "
                   f"MMd={train_m['MM_dist']:.4f}")

            test_score = train_m["R_precision_top_1"]
            if test_loader is not None:
                test_m = evaluate_metrics(model, test_loader, device, feat_mean, feat_std)
                log.update({f"test_{k}": v for k, v in test_m.items()})
                test_score = test_m["R_precision_top_1"]
                msg += (f"  | test R@1={test_m['R_precision_top_1']:.4f}  "
                        f"R@3={test_m['R_precision_top_3']:.4f}  "
                        f"MMd={test_m['MM_dist']:.4f}")
            print(msg)

            torch.save(
                {
                    "motion_encoder": model.motion_encoder.state_dict(),
                    "text_projection": model.text_projection.state_dict(),
                    "motion_text_projection": model.motion_text_projection.state_dict(),
                },
                os.path.join(args.save_dir, "latest.pt"),
            )

            if test_score > best_score:
                best_score = test_score
                save_joints_evaluator(
                    model, args.save_dir, args_dict,
                    feat_mean=feat_mean.cpu() if feat_mean is not None else None,
                    feat_std=feat_std.cpu() if feat_std is not None else None,
                )
                print(f"  → new best R@1: {best_score:.4f}")

        if use_wandb:
            import wandb
            wandb.log(log, step=epoch)

    print(f"\nDone. Best R@1: {best_score:.4f}  →  {args.save_dir}")
    if use_wandb:
        import wandb
        wandb.finish()


if __name__ == "__main__":
    main()
