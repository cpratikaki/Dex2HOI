"""Train a GRAB motion evaluator (transformer classifier) on GRAB train set.

The evaluator is a supervised transformer that classifies the 29-action GRAB
intent labels from joint positions + object translation.  Its penultimate
activations serve as motion embeddings for FID / diversity / multimodality /
mmdist metrics in eval_grab_metrics.py.

Feature representation: 'loc' — root-relative joints (52×3=156) + obj_trans (3) = 159-dim.

Usage:
    python -m eval.train_grab_evaluator \
        --grab_dataset_path /path/to/GRAB/grab_extracted/grab \
        --save_dir outputs/grab_evaluator
"""

from __future__ import annotations

import argparse
import json
import os
from typing import List, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from model.datasets.dataset_smplrifke import HoiGrabDataset
from model.datasets.smpldata import SmplData
from model.paths import GRAB_DATA_PATH

from eval.action_rec import Transformer_Action_Classifier_Hoidini
from eval.grab_eval_utils import data_rep_to_n_features, process_smpldata_to_classification_batch


N_CLASSES = 29


# ── lightweight dataset wrapper ───────────────────────────────────────────────

class GrabClassifierDataset(Dataset):
    """Wraps HoiGrabDataset.data to expose only (SmplData, intent_vec) pairs.

    Avoids loading BPS point clouds which are not needed for classifier training.
    """

    def __init__(self, hoi_dataset: HoiGrabDataset):
        # Access the pre-built data list directly (each entry is a plain dict).
        self.data = hoi_dataset.data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        entry = self.data[idx]
        smpldata: SmplData = entry["smpldata"]
        intent_vec = torch.tensor(entry["intent_vec"]).float()  # (29,)
        return smpldata, intent_vec


def classifier_collate(batch: List[Tuple[SmplData, torch.Tensor]]):
    """Return (list[SmplData], intent_vec_tensor [B, 29])."""
    smpldata_lst = [item[0] for item in batch]
    intent_vecs = torch.stack([item[1] for item in batch])
    return smpldata_lst, intent_vecs


# ── training helpers ──────────────────────────────────────────────────────────

def _batch_step(
    smpldata_lst: List[SmplData],
    intent_vecs: torch.Tensor,
    model: Transformer_Action_Classifier_Hoidini,
    seq_len: int,
    data_rep: str,
    device: torch.device,
    method: str = "random",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Extract features, run model, return (loss, logits)."""
    x, _ = process_smpldata_to_classification_batch(
        smpldata_lst, crop_size=seq_len, data_rep=data_rep, method=method
    )
    x = x.to(device)
    y = intent_vecs.to(device)
    loss, logits = model(x, y)
    return loss, logits


def evaluate_accuracy(
    loader: DataLoader,
    model: Transformer_Action_Classifier_Hoidini,
    seq_len: int,
    data_rep: str,
    device: torch.device,
) -> dict:
    """Returns {'top1': float, 'top3': float}."""
    model.eval()
    correct1 = correct3 = total = 0
    with torch.no_grad():
        for smpldata_lst, intent_vecs in loader:
            _, logits = _batch_step(
                smpldata_lst, intent_vecs, model, seq_len, data_rep, device,
                method="random_start",
            )
            probs = torch.sigmoid(logits)          # (B, 29)
            labels = intent_vecs.to(device).argmax(dim=-1)  # (B,)
            top3 = probs.topk(3, dim=-1).indices   # (B, 3)
            correct1 += (probs.argmax(dim=-1) == labels).sum().item()
            correct3 += (top3 == labels.unsqueeze(1)).any(dim=1).sum().item()
            total += len(smpldata_lst)
    return {
        "top1": correct1 / total if total > 0 else 0.0,
        "top3": correct3 / total if total > 0 else 0.0,
    }


# ── public loader helper (used by eval_grab_metrics) ─────────────────────────

def load_evaluator(evaluator_dir: str, device: torch.device):
    """Load a trained evaluator from its save directory."""
    with open(os.path.join(evaluator_dir, "args.json")) as f:
        args = json.load(f)
    data_rep = args.get("data_rep", "loc")
    n_features = data_rep_to_n_features[data_rep]
    model = Transformer_Action_Classifier_Hoidini(
        n_features=n_features,
        hidden_dim=args.get("hidden_dim", 256),
        label_size=N_CLASSES,
        num_layers=args.get("num_layers", 4),
        nhead=args.get("nhead", 4),
        dim_feedforward=args.get("hidden_dim", 256) * 2,
        dropout=args.get("dropout", 0.1),
    )
    ckpt = os.path.join(evaluator_dir, "best.pt")
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    model.eval().to(device)
    return model, args


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--grab_dataset_path", type=str, default=GRAB_DATA_PATH)
    parser.add_argument("--save_dir", type=str, required=True)
    parser.add_argument("--seq_len", type=int, default=60)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--n_epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--num_layers", type=int, default=4)
    parser.add_argument("--nhead", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--data_rep", type=str, default="loc",
                        choices=list(data_rep_to_n_features.keys()))
    parser.add_argument("--save_interval", type=int, default=10)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)
    with open(os.path.join(args.save_dir, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lim = 20 if args.debug else None

    # Load HoiGrabDataset (builds smpldata + intent_vec cache; ignores BPS).
    train_hoi = HoiGrabDataset(
        args.grab_dataset_path, seq_len=args.seq_len, lim=lim,
        use_cache=True, features_string=None, grab_seq_paths=None, grab_split="train",
    )
    test_hoi = HoiGrabDataset(
        args.grab_dataset_path, seq_len=args.seq_len, lim=lim,
        use_cache=True, features_string=None, grab_seq_paths=None, grab_split="test",
    )

    train_set = GrabClassifierDataset(train_hoi)
    test_set = GrabClassifierDataset(test_hoi)

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                              collate_fn=classifier_collate)
    test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False,
                             collate_fn=classifier_collate)

    print(f"Train: {len(train_set)} sequences,  Test: {len(test_set)} sequences")

    n_features = data_rep_to_n_features[args.data_rep]
    model = Transformer_Action_Classifier_Hoidini(
        n_features=n_features,
        hidden_dim=args.hidden_dim,
        label_size=N_CLASSES,
        num_layers=args.num_layers,
        nhead=args.nhead,
        dim_feedforward=args.hidden_dim * 2,
        dropout=args.dropout,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr,
                                 weight_decay=args.weight_decay)

    best_acc = 0.0
    for epoch in tqdm(range(args.n_epochs), desc="epochs"):
        model.train()
        running_loss = 0.0
        for smpldata_lst, intent_vecs in train_loader:
            optimizer.zero_grad()
            loss, _ = _batch_step(smpldata_lst, intent_vecs, model,
                                   args.seq_len, args.data_rep, device)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * len(smpldata_lst)

        if (epoch + 1) % args.save_interval == 0 or epoch == args.n_epochs - 1:
            accs = evaluate_accuracy(test_loader, model, args.seq_len, args.data_rep, device)
            top1, top3 = accs["top1"], accs["top3"]
            print(f"epoch {epoch+1:4d}  loss={running_loss/len(train_set):.4f}"
                  f"  top1={top1:.4f}  top3={top3:.4f}")
            torch.save(model.state_dict(), os.path.join(args.save_dir, "latest.pt"))
            if top1 > best_acc:
                best_acc = top1
                torch.save(model.state_dict(), os.path.join(args.save_dir, "best.pt"))
                print(f"  → new best top1: {best_acc:.4f}")

    print(f"Done. Best test top-1 accuracy: {best_acc:.4f}")
    print(f"Saved to {args.save_dir}")


if __name__ == "__main__":
    main()
