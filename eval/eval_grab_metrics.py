"""GRAB evaluation pipeline.

Computes FID, diversity, multimodality, mmdist, pen_depth (optional), and
precision_accuracy (action label accuracy) for Dex2HOI GRAB inference outputs.

Each test sample is expected to have been inferred N_SEEDS times (saved to
separate seed directories by run_eval_grab.sh).  Mean and std are reported
across seeds where applicable.

Usage:
    python -m eval.eval_grab_metrics \
        --evaluator_dir   outputs/grab_evaluator \
        --infer_dirs      outputs/MODEL/seed_0 outputs/MODEL/seed_1 ... \
        --grab_dataset_path /path/to/GRAB/grab_extracted/grab \
        --out_path        outputs/MODEL/eval/metrics.json
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import scipy.linalg
import torch
from pytorch3d.structures import Meshes
from pytorch3d.ops import knn_points
from tqdm import tqdm

from model.datasets.dataset_smplrifke import HoiGrabDataset
from model.datasets.grab.grab_utils import grab_seq_path_to_object_name, load_mesh
from model.datasets.smpldata import SmplData, SmplModelsFK
from model.diffusion_planner.utils import dist_util
from model.objects_fk import ObjectModel
from model.paths import GRAB_DATA_PATH

from eval.action_rec import Transformer_Action_Classifier_Hoidini
from eval.grab_eval_utils import (
    data_rep_to_n_features,
    get_smplx_body_faces_closed,
    process_smpldata_to_classification_batch,
)
from eval.train_grab_evaluator import N_CLASSES, load_evaluator


# ── feature extraction ────────────────────────────────────────────────────────

def smpldata_to_features(
    smpldata: SmplData,
    seq_len: int,
    data_rep: str,
    device: torch.device,
    skip_frames: int = 0,
) -> torch.Tensor:
    """(SmplData) → (1, T, n_features), root-relative.

    Args:
        skip_frames: Leading frames to discard before cropping (pass context_len
                     for generated sequences to exclude the conditioning prefix).
                     T = min(seq_len, len(smpldata) - skip_frames).
    """
    feats, _ = process_smpldata_to_classification_batch(
        [smpldata], crop_size=seq_len, data_rep=data_rep,
        method="random_start", skip_frames=skip_frames,
    )
    return feats.to(device)


@torch.no_grad()
def embed(model: Transformer_Action_Classifier_Hoidini, feats: torch.Tensor) -> torch.Tensor:
    """(B, seq_len, n_features) → (B, hidden_dim) embeddings."""
    _, emb = model.predict(feats)
    return emb


# ── FK helpers ────────────────────────────────────────────────────────────────

def smpldata_from_pt(pt_path: str) -> Tuple[SmplData, dict]:
    d = torch.load(pt_path, map_location="cpu", weights_only=False)
    sd = SmplData(
        poses=d["smpldata_poses"],
        trans=d["smpldata_trans"],
        joints=None,
        poses_obj=d.get("smpldata_poses_obj"),
        trans_obj=d.get("smpldata_trans_obj"),
    )
    meta = {
        "grab_seq_path": d.get("grab_seq_path", ""),
        "object_name": d.get("object_name", ""),
    }
    return sd, meta


def add_joints(smpldata: SmplData, device: torch.device) -> SmplData:
    fk = SmplModelsFK.create("smplx", len(smpldata), device=device)
    with torch.no_grad():
        out = fk.smpldata_to_smpl_output(smpldata.to(device), cancel_offset=True)
    smpldata.joints = out.joints.cpu()
    return smpldata


# ── metric functions ──────────────────────────────────────────────────────────

def frechet_distance(act_real: np.ndarray, act_gen: np.ndarray, eps: float = 1e-6) -> float:
    mu1, sig1 = act_real.mean(0), np.cov(act_real, rowvar=False)
    mu2, sig2 = act_gen.mean(0), np.cov(act_gen, rowvar=False)
    sig1, sig2 = np.atleast_2d(sig1), np.atleast_2d(sig2)
    diff = mu1 - mu2
    covmean, _ = scipy.linalg.sqrtm(sig1.dot(sig2), disp=False)
    if not np.isfinite(covmean).all():
        I = np.eye(sig1.shape[0]) * eps
        covmean = scipy.linalg.sqrtm((sig1 + I).dot(sig2 + I))
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    return float(diff @ diff + np.trace(sig1) + np.trace(sig2) - 2 * np.trace(covmean))


def compute_diversity(acts: np.ndarray, n_pairs: int = 300) -> float:
    N = len(acts)
    i1 = np.random.randint(0, N, n_pairs)
    i2 = np.random.randint(0, N, n_pairs)
    return float(np.linalg.norm(acts[i1] - acts[i2], axis=-1).mean())


def compute_multimodality(gen_acts_per_cond: List[np.ndarray]) -> float:
    """Mean pairwise embedding distance across seeds for the same condition.

    For each GT sequence all C(n_seeds, 2) pairs of generated embeddings are
    compared; the result is the mean L2 distance over all such pairs.
    Higher values indicate more diverse generations for the same input.
    """
    dists = []
    for embs in gen_acts_per_cond:          # embs: [N_seeds, D]
        n = len(embs)
        for i in range(n):
            for j in range(i + 1, n):
                dists.append(float(np.linalg.norm(embs[i] - embs[j])))
    return float(np.mean(dists)) if dists else 0.0


def compute_mmdist(gt_acts: np.ndarray, gen_acts_per_gt: List[List[np.ndarray]]) -> float:
    """Mean L2 distance between each GT embedding and its generated counterparts."""
    dists = []
    for gt_act, gen_acts in zip(gt_acts, gen_acts_per_gt):
        for gen_act in gen_acts:
            dists.append(float(np.linalg.norm(gt_act - gen_act)))
    return float(np.mean(dists)) if dists else 0.0


def compute_gt_metrics(gt_acts: np.ndarray, gt_labels: np.ndarray) -> dict:
    """Reference metrics computed on GT embeddings.

    diversity:     mean pairwise L2 over 300 random pairs
    multimodality: mean pairwise L2 within the same action class
    mmdist:        for each GT, mean L2 to all other GTs of the same class
    rec3:          R-precision@3 — fraction of sequences whose top-3 nearest
                   GT neighbours (by L2, excluding self) share the same label
    """
    N = len(gt_acts)

    # diversity
    i1 = np.random.randint(0, N, 300)
    i2 = np.random.randint(0, N, 300)
    diversity = float(np.linalg.norm(gt_acts[i1] - gt_acts[i2], axis=-1).mean())

    # within-class multimodality and intra-class mmdist
    mm_dists, intra_dists = [], []
    for label in np.unique(gt_labels):
        idx = np.where(gt_labels == label)[0]
        for a in range(len(idx)):
            others = [gt_acts[idx[b]] for b in range(len(idx)) if b != a]
            if others:
                intra_dists.append(float(np.linalg.norm(gt_acts[idx[a]] - np.stack(others), axis=-1).mean()))
            for b in range(a + 1, len(idx)):
                mm_dists.append(float(np.linalg.norm(gt_acts[idx[a]] - gt_acts[idx[b]])))
    multimodality = float(np.mean(mm_dists)) if mm_dists else 0.0
    mmdist = float(np.mean(intra_dists)) if intra_dists else 0.0

    # R-precision@3 (rec3)
    dist_mat = np.linalg.norm(gt_acts[:, None] - gt_acts[None, :], axis=-1)  # [N, N]
    np.fill_diagonal(dist_mat, np.inf)
    top3_labels = gt_labels[np.argsort(dist_mat, axis=1)[:, :3]]             # [N, 3]
    rec3 = float((top3_labels == gt_labels[:, None]).any(axis=1).mean())

    return {
        "gt_diversity": diversity,
        "gt_multimodality": multimodality,
        "gt_mmdist": mmdist,
        "gt_rec3": rec3,
    }


def compute_pen_depth(
    smpldata_gen: SmplData,
    grab_seq_path: str,
    device: torch.device,
    n_simplify: int = 1000,
    table_eps: float = 0.05,
) -> Optional[float]:
    """Mean per-frame penetration depth. Returns None on failure."""
    try:
        T = len(smpldata_gen)
        fk = SmplModelsFK.create("smplx", T, device=device)
        with torch.no_grad():
            body_verts = fk.smpldata_to_smpl_output(
                smpldata_gen.to(device), cancel_offset=True
            ).vertices  # [T, V_body, 3]

        obj_verts_T, obj_faces = load_mesh(
            grab_seq_path_to_object_name(grab_seq_path), n_simplify_faces=n_simplify
        )
        obj_model = ObjectModel(v_template=obj_verts_T, batch_size=T).to(device)
        with torch.no_grad():
            obj_verts = obj_model(
                smpldata_gen.poses_obj.to(device), smpldata_gen.trans_obj.to(device)
            ).vertices  # [T, V_obj, 3]

            obj_model1 = ObjectModel(v_template=obj_verts_T, batch_size=1).to(device)
            table_h = obj_model1(
                smpldata_gen.poses_obj[:1].to(device), smpldata_gen.trans_obj[:1].to(device)
            ).vertices[:, :, 2].min().item()

        # Filter frames where object is resting on the table
        obj_z_min = obj_verts[:, :, 2].min(dim=1).values  # [T]
        valid = obj_z_min > (table_h + table_eps)
        if valid.sum() == 0:
            return 0.0

        bv = body_verts[valid]   # [T', V_body, 3]
        ov = obj_verts[valid]    # [T', V_obj, 3]
        T_v = bv.shape[0]

        # Build batched body meshes to get vertex normals
        body_faces_np = get_smplx_body_faces_closed()
        body_faces = torch.from_numpy(body_faces_np).long().to(device)
        meshes = Meshes(
            verts=[bv[i] for i in range(T_v)],
            faces=[body_faces for _ in range(T_v)],
        )
        vert_normals = meshes.verts_normals_padded()  # [T', V_body, 3]

        # Nearest body vertex for each object vertex
        knn = knn_points(ov, bv, K=1)
        nn_idx = knn.idx.squeeze(-1)                  # [T', V_obj]
        nn_dist = knn.dists.squeeze(-1).sqrt()        # [T', V_obj] unsigned

        # Sign via normal dot product: negative = inside body
        t_idx = torch.arange(T_v, device=device)[:, None].expand_as(nn_idx)
        nn_pts = bv[t_idx, nn_idx]                    # [T', V_obj, 3]
        nn_nrm = vert_normals[t_idx, nn_idx]          # [T', V_obj, 3]
        dot = ((ov - nn_pts) * nn_nrm).sum(dim=-1)    # [T', V_obj]
        sign = torch.where(dot >= 0, torch.ones_like(dot), -torch.ones_like(dot))
        signed_dist = sign * nn_dist                  # negative = penetrating

        frame_min = signed_dist.min(dim=1).values     # [T']
        pen = frame_min[frame_min < 0]
        return float(pen.mean().item()) if len(pen) > 0 else 0.0
    except Exception as e:
        print(f"[warn] pen_depth failed for {grab_seq_path}: {e}")
        return None


@torch.no_grad()
def compute_precision_accuracy(
    gen_feats: List[torch.Tensor],
    intent_vecs: List[torch.Tensor],
    model: Transformer_Action_Classifier_Hoidini,
    device: torch.device,
) -> dict:
    """Returns {'top1': float, 'top3': float}."""
    model.eval()
    correct1 = correct3 = total = 0
    for feats, intent_vec in zip(gen_feats, intent_vecs):
        logits, _ = model.predict(feats.to(device))
        probs = torch.sigmoid(logits)             # (B, 29)
        label = intent_vec.to(device).argmax(dim=-1)   # (B,)
        correct1 += (probs.argmax(dim=-1) == label).sum().item()
        top3 = probs.topk(3, dim=-1).indices      # (B, 3)
        correct3 += (top3 == label.unsqueeze(1)).any(dim=1).sum().item()
        total += feats.shape[0]
    denom = total if total > 0 else 1
    return {"top1": correct1 / denom, "top3": correct3 / denom}


# ── data loading ──────────────────────────────────────────────────────────────

def load_generated_samples(infer_dir: str) -> Dict[str, str]:
    """Return {grab_seq_path: pt_file_path} for all sample_*.pt in infer_dir."""
    result = {}
    for fname in sorted(os.listdir(infer_dir)):
        if not (fname.startswith("sample_") and fname.endswith(".pt")):
            continue
        fpath = os.path.join(infer_dir, fname)
        try:
            d = torch.load(fpath, map_location="cpu", weights_only=False)
            gsp = d.get("grab_seq_path", "")
            if gsp:
                result[gsp] = fpath
        except Exception:
            continue
    return result


# ── main evaluation ───────────────────────────────────────────────────────────

def run_evaluation(
    evaluator_dir: str,
    infer_dirs: List[str],
    grab_dataset_path: str,
    out_path: str,
    seq_len: int = 60,
    context_len: int = 0,
    compute_pen: bool = False,
    debug: bool = False,
) -> dict:
    """
    Args:
        seq_len:     Number of frames used for embedding.  Should match the
                     value used during evaluator training (default 60).
                     Generated sequences shorter than seq_len are handled
                     gracefully — their full length is used instead.
        context_len: Leading frames to skip in generated sequences before
                     embedding (pass the model's context/prefix length so the
                     conditioning frames are excluded and only the predicted
                     portion is evaluated).  Set to 0 to embed the whole
                     generated sequence including the prefix.
    """
    device = dist_util.dev()
    print(f"Device: {device}  seq_len={seq_len}  context_len={context_len}")

    evaluator, eval_args = load_evaluator(evaluator_dir, device)
    data_rep = eval_args.get("data_rep", "loc")

    print("Loading GRAB test set …")
    test_set = HoiGrabDataset(
        grab_dataset_path, seq_len=seq_len, lim=20 if debug else None,
        use_cache=True, features_string=None, grab_seq_paths=None, grab_split="test",
    )
    # Access .data directly to get grab_seq_path + smpldata without triggering
    # __getitem__ (which loads BPS point clouds we don't need here).
    gt_by_path: Dict[str, dict] = {entry["grab_seq_path"]: entry for entry in test_set.data}

    seed_maps: List[Dict[str, str]] = [load_generated_samples(d) for d in infer_dirs]
    common_paths = sorted(set(gt_by_path.keys()).intersection(*[set(m.keys()) for m in seed_maps]))
    print(f"Evaluating {len(common_paths)} sequences × {len(infer_dirs)} seeds")

    gt_acts: List[np.ndarray] = []
    gt_labels: List[int] = []
    gen_acts_per_gt: List[List[np.ndarray]] = []
    gen_acts_per_cond: List[np.ndarray] = []
    all_gen_acts: List[np.ndarray] = []
    all_gen_feats: List[torch.Tensor] = []
    all_intent_vecs: List[torch.Tensor] = []
    # pen_depths_per_seed[si] = list of per-sequence pen depths for seed si
    pen_depths_per_seed: List[List[float]] = [[] for _ in infer_dirs]

    fk_device = torch.device("cpu")

    for seq_path in tqdm(common_paths, desc="embedding"):
        gt_item = gt_by_path[seq_path]
        gt_smpldata: SmplData = gt_item["smpldata"]
        intent_vec = torch.tensor(gt_item["intent_vec"]).float()

        if gt_smpldata.joints is None:
            gt_smpldata = add_joints(gt_smpldata, fk_device)
        # GT: no prefix to skip; use the full sequence up to seq_len frames.
        gt_feats = smpldata_to_features(gt_smpldata, seq_len, data_rep, device, skip_frames=0)
        gt_emb = embed(evaluator, gt_feats).cpu().numpy()[0]
        gt_acts.append(gt_emb)
        gt_labels.append(int(intent_vec.argmax().item()))

        seed_embs: List[np.ndarray] = []
        for si, smap in enumerate(seed_maps):
            gen_sd, _ = smpldata_from_pt(smap[seq_path])
            gen_sd = add_joints(gen_sd, fk_device)
            # Generated: skip the prefix (context_len frames) so only the
            # predicted portion is embedded.  If the remaining sequence is
            # shorter than seq_len, the actual length is used automatically.
            gen_feats = smpldata_to_features(gen_sd, seq_len, data_rep, device,
                                             skip_frames=context_len)
            gen_emb = embed(evaluator, gen_feats).cpu().numpy()[0]
            seed_embs.append(gen_emb)
            all_gen_acts.append(gen_emb)
            all_gen_feats.append(gen_feats)
            all_intent_vecs.append(intent_vec.unsqueeze(0))

            if compute_pen:
                pd = compute_pen_depth(gen_sd, seq_path, fk_device)
                if pd is not None:
                    pen_depths_per_seed[si].append(pd)

        gen_acts_per_gt.append(seed_embs)
        gen_acts_per_cond.append(np.stack(seed_embs))

    gt_acts_np = np.stack(gt_acts)
    gt_labels_np = np.array(gt_labels)
    all_gen_acts_np = np.stack(all_gen_acts)

    print("Computing metrics …")
    prec = compute_precision_accuracy(all_gen_feats, all_intent_vecs, evaluator, device)
    gt_ref = compute_gt_metrics(gt_acts_np, gt_labels_np)
    results: dict = {
        "fid": frechet_distance(gt_acts_np, all_gen_acts_np),
        "diversity": compute_diversity(all_gen_acts_np),
        "multimodality": compute_multimodality(gen_acts_per_cond),
        "mmdist": compute_mmdist(gt_acts_np, gen_acts_per_gt),
        "precision_accuracy_top1": prec["top1"],
        "precision_accuracy_top3": prec["top3"],
        "n_sequences": len(common_paths),
        "n_seeds": len(infer_dirs),
        **gt_ref,
    }

    if compute_pen:
        # per-seed mean pen depth, then mean±std across seeds
        seed_pen_means = [float(np.mean(d)) for d in pen_depths_per_seed if d]
        all_pen = [v for d in pen_depths_per_seed for v in d]
        results["pen_depth_mean"] = float(np.mean(all_pen)) if all_pen else None
        results["pen_depth_std"] = float(np.std(seed_pen_means)) if len(seed_pen_means) > 1 else None

    # Per-seed FID and accuracy for mean±std
    seed_fids, seed_top1, seed_top3 = [], [], []
    for si in range(len(infer_dirs)):
        seed_embs_arr = np.stack([gen_acts_per_gt[i][si] for i in range(len(common_paths))])
        seed_fids.append(frechet_distance(gt_acts_np, seed_embs_arr))
        s_feats = [all_gen_feats[i * len(infer_dirs) + si] for i in range(len(common_paths))]
        s_ivecs = [all_intent_vecs[i * len(infer_dirs) + si] for i in range(len(common_paths))]
        s_prec = compute_precision_accuracy(s_feats, s_ivecs, evaluator, device)
        seed_top1.append(s_prec["top1"])
        seed_top3.append(s_prec["top3"])

    results["fid_mean"] = float(np.mean(seed_fids))
    results["fid_std"] = float(np.std(seed_fids))
    results["precision_accuracy_top1_mean"] = float(np.mean(seed_top1))
    results["precision_accuracy_top1_std"] = float(np.std(seed_top1))
    results["precision_accuracy_top3_mean"] = float(np.mean(seed_top3))
    results["precision_accuracy_top3_std"] = float(np.std(seed_top3))

    print("\n=== Results ===")
    for k, v in results.items():
        print(f"  {k}: {v}")

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to {out_path}")
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluator_dir", type=str, required=True)
    parser.add_argument("--infer_dirs", type=str, nargs="+", required=True)
    parser.add_argument("--grab_dataset_path", type=str, default=GRAB_DATA_PATH)
    parser.add_argument("--out_path", type=str, required=True)
    parser.add_argument("--seq_len", type=int, default=60,
                        help="Frames used for embedding (should match evaluator training seq_len)")
    parser.add_argument("--context_len", type=int, default=0,
                        help="Prefix frames to skip in generated sequences before embedding "
                             "(set to the model's context_len so only predicted frames are evaluated)")
    parser.add_argument("--compute_pen", action="store_true")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    run_evaluation(
        evaluator_dir=args.evaluator_dir,
        infer_dirs=args.infer_dirs,
        grab_dataset_path=args.grab_dataset_path,
        out_path=args.out_path,
        seq_len=args.seq_len,
        context_len=args.context_len,
        compute_pen=args.compute_pen,
        debug=args.debug,
    )


if __name__ == "__main__":
    main()
