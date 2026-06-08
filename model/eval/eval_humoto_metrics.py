"""Evaluate generated HUMOTO sequences: FID, diversity, multimodality.

Loads a trained ``HumotoMotionEncoder``, embeds both real (test split) and
generated motion sequences, and computes distributional metrics in the
evaluator's latent space.

Usage::

    python -m model.eval.eval_humoto_metrics \\
        --evaluator_dir save_classifier/humoto_evaluator \\
        --real_data_root /path/to/humoto/test \\
        --gen_dir /path/to/generated_samples \\
        --object_slot_size 9

See ``scripts/eval_humoto_metrics.sh`` for a ready-made command.

Generated sample format
    The ``--gen_dir`` should contain ``.pt`` files produced by
    ``humoto_inference.py``.  Each file is a dict with at least::

        {"features": Tensor(T, D), "text": str, ...}

    Alternatively, the dir can contain raw feature ``.pt`` tensors of
    shape ``(T, D)`` — the script auto-detects both formats.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from model.eval.humoto_evaluator import (
    HumotoMotionEncoder,
    load_humoto_evaluator,
)
from model.eval.evaluate_statistical_metrics import evaluate_fid_our


# ---------------------------------------------------------------------------
# Metric functions
# ---------------------------------------------------------------------------

def compute_fid(
    embeddings_real: torch.Tensor,
    embeddings_gen: torch.Tensor,
) -> float:
    """Frechet Inception Distance between two sets of embeddings.

    Reuses the existing ``evaluate_fid_our`` from HOIDINI.
    """
    return float(evaluate_fid_our(embeddings_real, embeddings_gen))


def compute_diversity(
    embeddings: torch.Tensor,
    num_pairs: int = 300,
) -> float:
    """Average pairwise L2 distance among ``num_pairs`` random pairs.

    Higher diversity = more varied generated motions.
    """
    n = embeddings.shape[0]
    if n < 2:
        return 0.0
    idx1 = np.random.randint(0, n, num_pairs)
    idx2 = np.random.randint(0, n, num_pairs)
    total = 0.0
    for i, j in zip(idx1, idx2):
        total += torch.dist(embeddings[i], embeddings[j]).item()
    return total / num_pairs


def compute_multimodality(
    embeddings: torch.Tensor,
    texts: List[str],
    num_pairs_per_group: int = 20,
) -> float:
    """Average within-group embedding distance for same conditioning text.

    Groups generated samples by their conditioning text, then measures
    pairwise distances within each group.  Higher multimodality = the model
    produces more diverse outputs for the same prompt.

    Requires at least two samples per text condition for meaningful results;
    conditions with fewer than 2 samples are skipped.
    """
    groups: Dict[str, List[int]] = defaultdict(list)
    for i, text in enumerate(texts):
        groups[text].append(i)

    valid = {k: v for k, v in groups.items() if len(v) >= 2}
    if not valid:
        return 0.0

    total_dist = 0.0
    total_pairs = 0
    for text, indices in valid.items():
        n_possible = len(indices) * (len(indices) - 1) // 2
        n_pairs = min(num_pairs_per_group, n_possible)
        for _ in range(n_pairs):
            i, j = np.random.choice(indices, 2, replace=False)
            total_dist += torch.dist(embeddings[i], embeddings[j]).item()
            total_pairs += 1

    return total_dist / max(total_pairs, 1)


# ---------------------------------------------------------------------------
# Embedding extraction
# ---------------------------------------------------------------------------

@torch.no_grad()
def embed_features(
    model: HumotoMotionEncoder,
    features_list: List[torch.Tensor],
    device: torch.device,
    feat_mean: Optional[torch.Tensor] = None,
    feat_std: Optional[torch.Tensor] = None,
    batch_size: int = 64,
) -> torch.Tensor:
    """Embed a list of feature tensors using the evaluator.

    Args:
        model: trained HumotoMotionEncoder in eval mode.
        features_list: list of (T, D) tensors.
        device: computation device.
        feat_mean, feat_std: optional feature normalisation stats.
        batch_size: embedding batch size.

    Returns:
        (N, hidden_dim) tensor of embeddings.
    """
    model.eval()
    all_embs = []
    for start in range(0, len(features_list), batch_size):
        batch = torch.stack(
            features_list[start : start + batch_size]
        ).to(device)
        if feat_mean is not None:
            batch = (batch - feat_mean) / feat_std
        _, emb = model.predict(batch)
        all_embs.append(emb.cpu())
    return torch.cat(all_embs, dim=0)


# ---------------------------------------------------------------------------
# Data loading helpers
# ---------------------------------------------------------------------------

def load_generated_samples(
    gen_dir: str,
    target_seq_len: Optional[int] = None,
    n_features: Optional[int] = None,
) -> Tuple[List[torch.Tensor], List[str]]:
    """Load generated .pt files from an inference output directory.

    Returns:
        features_list: list of (T, D) feature tensors
        texts: list of conditioning text strings
    """
    pt_files = sorted(glob.glob(os.path.join(gen_dir, "*.pt")))
    if not pt_files:
        raise FileNotFoundError(f"No .pt files found in {gen_dir}")

    features_list = []
    texts = []
    skipped = 0

    for path in tqdm(pt_files, desc="Loading generated samples"):
        data = torch.load(path, map_location="cpu", weights_only=False)

        # Handle both dict format and raw tensor format
        if isinstance(data, dict):
            feats = data.get("features")
            text = data.get("text", "")
        elif isinstance(data, torch.Tensor):
            feats = data
            text = ""
        else:
            skipped += 1
            continue

        if feats is None:
            skipped += 1
            continue

        # Validate dimensions
        if n_features is not None and feats.shape[-1] != n_features:
            skipped += 1
            continue

        # Crop or pad to target sequence length
        if target_seq_len is not None:
            T = feats.shape[0]
            if T > target_seq_len:
                feats = feats[:target_seq_len]
            elif T < target_seq_len:
                pad = feats[-1:].expand(target_seq_len - T, -1)
                feats = torch.cat([feats, pad], dim=0)

        features_list.append(feats.float())
        texts.append(text)

    if skipped > 0:
        print(f"  Skipped {skipped} incompatible files")
    print(f"  Loaded {len(features_list)} generated samples")
    return features_list, texts


def load_real_sequences(
    data_root: str,
    seq_len: int,
    object_slot_size: int,
    num_object_slots: int,
    y_up: bool,
    max_samples: Optional[int] = None,
) -> Tuple[List[torch.Tensor], List[str]]:
    """Load real HUMOTO test sequences via HumotoMultiObjDataset.

    Returns features in the same raw feature space as generated samples.
    """
    from model.hoi.humoto_dataset_multiobj import HumotoMultiObjDataset

    ds = HumotoMultiObjDataset(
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
        deterministic_overfit=True,  # deterministic for reproducible stats
        y_up=y_up,
    )

    n = len(ds) if max_samples is None else min(max_samples, len(ds))
    features_list = []
    texts = []
    for i in tqdm(range(n), desc="Loading real sequences"):
        item = ds[i]
        features_list.append(item["features"].float())
        texts.append(item.get("text", ""))

    print(f"  Loaded {len(features_list)} real sequences")
    return features_list, texts


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute HUMOTO evaluation metrics (FID / diversity / multimodality)",
    )
    parser.add_argument("--evaluator_dir", type=str, required=True,
                        help="Path to trained evaluator checkpoint directory")
    parser.add_argument("--real_data_root", type=str, required=True,
                        help="Path to HUMOTO test sequences directory")
    parser.add_argument("--gen_dir", type=str, required=True,
                        help="Path to directory with generated .pt files")
    parser.add_argument("--object_slot_size", type=int, default=9,
                        choices=[9, 12, 18])
    parser.add_argument("--num_object_slots", type=int, default=2)
    parser.add_argument("--seq_len", type=int, default=60,
                        help="Sequence length (should match evaluator training)")
    parser.add_argument("--y_up", action="store_true")
    parser.add_argument("--max_real_samples", type=int, default=None,
                        help="Limit number of real reference samples")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--diversity_pairs", type=int, default=300)
    parser.add_argument("--multimodality_pairs", type=int, default=20,
                        help="Pairs per text condition for multimodality")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_json", type=str, default=None,
                        help="Optional path to save metrics as JSON")

    args = parser.parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device(
        args.device if torch.cuda.is_available() else "cpu"
    )

    # ── Load evaluator ────────────────────────────────────────────────────
    print(f"Loading evaluator from {args.evaluator_dir}")
    model, eval_args, feat_mean, feat_std = load_humoto_evaluator(
        args.evaluator_dir, device=str(device),
    )
    n_features = eval_args["n_features"]
    eval_seq_len = eval_args.get("seq_len", args.seq_len)
    print(f"  Evaluator: {n_features} features, {model.hidden_dim}-dim embeddings")

    if feat_mean is not None:
        feat_mean = feat_mean.to(device)
        feat_std = feat_std.to(device)

    # ── Load real sequences ───────────────────────────────────────────────
    print(f"\nLoading real sequences from {args.real_data_root}")
    real_features, real_texts = load_real_sequences(
        data_root=args.real_data_root,
        seq_len=eval_seq_len,
        object_slot_size=args.object_slot_size,
        num_object_slots=args.num_object_slots,
        y_up=args.y_up,
        max_samples=args.max_real_samples,
    )

    # ── Load generated samples ────────────────────────────────────────────
    print(f"\nLoading generated samples from {args.gen_dir}")
    gen_features, gen_texts = load_generated_samples(
        gen_dir=args.gen_dir,
        target_seq_len=eval_seq_len,
        n_features=n_features,
    )

    if len(gen_features) == 0:
        print("ERROR: No valid generated samples found.")
        sys.exit(1)

    # ── Compute embeddings ────────────────────────────────────────────────
    print("\nComputing embeddings...")
    emb_real = embed_features(
        model, real_features, device, feat_mean, feat_std, args.batch_size,
    )
    emb_gen = embed_features(
        model, gen_features, device, feat_mean, feat_std, args.batch_size,
    )
    print(f"  Real embeddings:      {emb_real.shape}")
    print(f"  Generated embeddings: {emb_gen.shape}")

    # ── Compute metrics ───────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("HUMOTO Evaluation Metrics")
    print("=" * 60)

    # FID
    fid = compute_fid(emb_real, emb_gen)
    print(f"  FID:            {fid:.4f}")

    # Diversity (generated)
    div_gen = compute_diversity(emb_gen, num_pairs=args.diversity_pairs)
    print(f"  Diversity (gen): {div_gen:.6f}")

    # Diversity (real, for reference)
    div_real = compute_diversity(emb_real, num_pairs=args.diversity_pairs)
    print(f"  Diversity (real): {div_real:.6f}")

    # Multimodality
    mm = compute_multimodality(
        emb_gen, gen_texts, num_pairs_per_group=args.multimodality_pairs,
    )
    print(f"  Multimodality:  {mm:.6f}")

    # Count text groups for context
    groups = defaultdict(int)
    for t in gen_texts:
        groups[t] += 1
    multi_groups = {k: v for k, v in groups.items() if v >= 2}
    print(f"  (Text groups with >=2 samples: {len(multi_groups)})")

    print("=" * 60)

    # ── Save results ──────────────────────────────────────────────────────
    results = {
        "fid": fid,
        "diversity_gen": div_gen,
        "diversity_real": div_real,
        "multimodality": mm,
        "n_real": len(real_features),
        "n_gen": len(gen_features),
        "n_multimodality_groups": len(multi_groups),
        "evaluator_dir": args.evaluator_dir,
        "real_data_root": args.real_data_root,
        "gen_dir": args.gen_dir,
        "embedding_dim": model.hidden_dim,
        "seq_len": eval_seq_len,
    }

    # Save alongside generated samples
    default_output = os.path.join(args.gen_dir, "humoto_metrics.json")
    output_path = args.output_json or default_output
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nMetrics saved to: {output_path}")


if __name__ == "__main__":
    main()
