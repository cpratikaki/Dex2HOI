"""HuMoTo evaluation pipeline.

Computes FID, diversity, multimodality, mmdist, R-precision@1/2/3, MM_dist,
and (optionally) penetration depth for Dex2HOI HuMoTo inference outputs.

Each test sequence is expected to have been inferred N_SEEDS times (saved to
separate seed directories by run_eval_humoto.sh).  Mean and std are reported
across seeds where applicable.

Generated .pt files (from humoto_inference.py) must contain:
    armature_pose_params : {bone_name: ndarray (T, 7)}
    object_pose_params   : {obj_name:  ndarray (T, 7)}
    object_names         : list[str]   — ordered: moving objects first
    metadata             : dict with 'sequence_path' or 'sequence_name'

Usage:
    python -m eval.eval_humoto_metrics \
        --evaluator_dir   outputs/humoto_evaluator \
        --infer_dirs      outputs/MODEL/seed_0 outputs/MODEL/seed_1 ... \
        --humoto_dataset_path /path/to/humoto_0805_2moving_random1cut_v3 \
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

from eval.humoto_eval_utils import load_humoto_sequence
from eval.humoto_joints_evaluator import (
    HumotoJointsMotionTextEncoder,
    compute_r_precision,
    compute_matching_score,
)
from eval.train_humoto_evaluator import (
    load_evaluator,
    extract_fk_features,
    MIXAMO_BONE_NAMES,
    N_BONES,
)
from model.diffusion_planner.utils import dist_util
from human_model.human_model import HUMAN_MODEL_DIR, HumanModelDifferentiable
from utils.load_humoto import load_object_model, get_transformed_object
from utils.rotation_helper import quaternion_to_matrix


# ── FK model (singleton per device) ──────────────────────────────────────────

_fk_model_cache: Dict[str, HumanModelDifferentiable] = {}


def _get_fk_model(device: torch.device) -> HumanModelDifferentiable:
    key = str(device)
    if key not in _fk_model_cache:
        path = os.path.join(HUMAN_MODEL_DIR, "human_model_mixamo_bone_yup.json")
        m = HumanModelDifferentiable(character_data_path=path, device="cpu")
        m.eval()
        _fk_model_cache[key] = m
    return _fk_model_cache[key]


# ── feature extraction ────────────────────────────────────────────────────────

def feats_from_sample(
    arm: Dict,
    obj: Dict,
    obj_names: List[str],
    fk_model: HumanModelDifferentiable,
    num_object_slots: int,
    seq_len: int,
    device: torch.device,
    feat_mean: Optional[torch.Tensor],
    feat_std: Optional[torch.Tensor],
    skip_frames: int = 0,
) -> torch.Tensor:
    """(arm, obj, names) → (1, T, n_features) normalised, on device."""
    if skip_frames > 0:
        arm = {k: v[skip_frames:] for k, v in arm.items()}
        obj = {k: v[skip_frames:] for k, v in obj.items()}

    feats = extract_fk_features(
        arm, obj, obj_names,
        fk_model=fk_model,
        seq_len=seq_len,
        num_object_slots=num_object_slots,
        deterministic=True,
        noise_std=0.0,
    )  # (T, D)

    feats_t = feats.unsqueeze(0).to(device)  # (1, T, D)
    if feat_mean is not None:
        feats_t = (feats_t - feat_mean) / feat_std
    return feats_t


@torch.no_grad()
def embed_motion(
    model: HumotoJointsMotionTextEncoder,
    feats: torch.Tensor,
) -> torch.Tensor:
    """(1, T, D) → (1, shared_dim) motion embedding."""
    return model.encode_motion(feats)


@torch.no_grad()
def embed_text(
    model: HumotoJointsMotionTextEncoder,
    text: str,
) -> torch.Tensor:
    """str → (1, shared_dim) text embedding."""
    return model.encode_text([text])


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
    """Mean pairwise embedding distance across seeds for the same condition."""
    dists = []
    for embs in gen_acts_per_cond:
        n = len(embs)
        for i in range(n):
            for j in range(i + 1, n):
                dists.append(float(np.linalg.norm(embs[i] - embs[j])))
    return float(np.mean(dists)) if dists else 0.0


def compute_mmdist(gt_acts: np.ndarray, gen_acts_per_gt: List[List[np.ndarray]]) -> float:
    dists = []
    for gt_act, gen_acts in zip(gt_acts, gen_acts_per_gt):
        for gen_act in gen_acts:
            dists.append(float(np.linalg.norm(gt_act - gen_act)))
    return float(np.mean(dists)) if dists else 0.0


# ── penetration depth ─────────────────────────────────────────────────────────

_human_model_cache: Dict[str, HumanModelDifferentiable] = {}


def _get_human_model(device: torch.device) -> HumanModelDifferentiable:
    key = str(device)
    if key not in _human_model_cache:
        path = os.path.join(HUMAN_MODEL_DIR, "human_model_mixamo_bone_yup.json")
        _human_model_cache[key] = HumanModelDifferentiable(
            character_data_path=path, device=key
        )
    return _human_model_cache[key]


_obj_model_cache: Dict[str, dict] = {}


def _get_obj_model(obj_name: str, object_model_path: str) -> Optional[dict]:
    if obj_name not in _obj_model_cache:
        obj_path = os.path.join(object_model_path, obj_name, f"{obj_name}.obj")
        model = load_object_model(obj_path, object_modality=["mesh"])
        _obj_model_cache[obj_name] = model if model else {}
    return _obj_model_cache[obj_name] or None


@torch.no_grad()
def compute_pen_depth_humoto(
    armature_pose_params: Dict[str, np.ndarray],
    object_pose_params: Dict[str, np.ndarray],
    object_names: List[str],
    object_model_path: str,
    device: torch.device,
    context_len: int = 0,
    table_eps: float = 0.05,
) -> Optional[float]:
    """Mean per-frame hand-object penetration depth for a HuMoTo generated sequence.

    Uses LBS-skinned Mixamo body mesh (y-up) vs transformed object mesh.
    Sign convention: negative = object vertex inside body = penetrating.
    Returns None on failure.
    """
    try:
        human_model = _get_human_model(device)

        pose_quat: Dict[str, torch.Tensor] = {}
        for bone, arr in armature_pose_params.items():
            t = torch.from_numpy(arr.astype(np.float32)).to(device)  # (T, 7)
            pose_quat[bone] = quaternion_to_matrix(t)  # (T, 4, 4)

        body_verts, _ = human_model(pose_quat)  # (T, V, 3)

        if context_len > 0 and body_verts.shape[0] > context_len:
            body_verts = body_verts[context_len:]
            object_pose_params = {k: v[context_len:] for k, v in object_pose_params.items()}

        T = body_verts.shape[0]
        body_faces = human_model.triangulated_faces_torch.to(device)

        meshes = Meshes(
            verts=[body_verts[i] for i in range(T)],
            faces=[body_faces for _ in range(T)],
        )
        vert_normals = meshes.verts_normals_padded()  # (T, V, 3)

        pen_values: List[float] = []

        for obj_name in object_names[:2]:
            obj_model = _get_obj_model(obj_name, object_model_path)
            if obj_model is None or "mesh" not in obj_model:
                continue

            pose_arr = object_pose_params.get(obj_name)
            if pose_arr is None:
                continue
            pose_t = torch.from_numpy(pose_arr.astype(np.float32)).to(device)

            obj_model_torch = {
                "mesh": (
                    torch.from_numpy(obj_model["mesh"][0]).to(device),
                    torch.from_numpy(obj_model["mesh"][1]).to(device),
                )
            }
            transformed = get_transformed_object(obj_model_torch, pose_t)
            if "mesh" not in transformed:
                continue
            obj_verts_T, _ = transformed["mesh"]  # (T, V_obj, 3)

            # Use y-axis (index 1) for height in y-up data
            obj_y_min = obj_verts_T[:, :, 1].min(dim=1).values  # (T,)
            table_h = obj_y_min[0].item()
            valid = obj_y_min > (table_h + table_eps)
            if valid.sum() == 0:
                continue

            bv = body_verts[valid]
            ov = obj_verts_T[valid]
            T_v = bv.shape[0]

            knn = knn_points(ov, bv, K=1)
            nn_idx = knn.idx.squeeze(-1)
            nn_dist = knn.dists.squeeze(-1).sqrt()

            t_idx = torch.arange(T_v, device=device)[:, None].expand_as(nn_idx)
            nn_pts = bv[t_idx, nn_idx]
            nn_nrm = vert_normals[valid][t_idx, nn_idx]
            dot = ((ov - nn_pts) * nn_nrm).sum(dim=-1)
            sign = torch.where(dot >= 0, torch.ones_like(dot), -torch.ones_like(dot))
            signed_dist = sign * nn_dist

            frame_min = signed_dist.min(dim=1).values
            pen = frame_min[frame_min < 0]
            if len(pen) > 0:
                pen_values.append(float(pen.mean().item()))

        return float(np.mean(pen_values)) if pen_values else 0.0

    except Exception as e:
        print(f"[warn] pen_depth_humoto failed: {e}")
        return None


# ── generated sample loading ──────────────────────────────────────────────────

def load_generated_samples(infer_dir: str) -> Dict[str, str]:
    """Return {sequence_key: pt_file_path} for all sample_*.pt in infer_dir."""
    result = {}
    for fname in sorted(os.listdir(infer_dir)):
        if not (fname.startswith("sample_") and fname.endswith(".pt")):
            continue
        fpath = os.path.join(infer_dir, fname)
        try:
            d = torch.load(fpath, map_location="cpu", weights_only=False)
            meta = d.get("metadata", {})
            key = meta.get("sequence_name") or meta.get("sequence_path") or fname
            result[key] = fpath
        except Exception:
            continue
    return result


def smpldata_from_pt(pt_path: str) -> Tuple[Dict, Dict, List[str], str]:
    """Load a generated sample .pt → (arm, obj, obj_names, sequence_key)."""
    d = torch.load(pt_path, map_location="cpu", weights_only=False)
    arm = d.get("armature_pose_params", {})
    arm = {k: (v.numpy() if isinstance(v, torch.Tensor) else np.array(v))
           for k, v in arm.items()}
    obj = d.get("object_pose_params", {})
    obj = {k: (v.numpy() if isinstance(v, torch.Tensor) else np.array(v))
           for k, v in obj.items()}
    obj_names = list(d.get("object_names", []))
    meta = d.get("metadata", {})
    key = meta.get("sequence_name") or meta.get("sequence_path") or ""
    return arm, obj, obj_names, key


# ── GT dataset loading ────────────────────────────────────────────────────────

def _read_text_from_yaml(pkl_path: str) -> str:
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


def load_gt_test_set(
    humoto_dataset_path: str,
    lim: Optional[int],
) -> List[Tuple[str, Dict, Dict, List[str], str]]:
    """Load ground-truth test sequences.

    Returns list of (sequence_key, arm, obj, obj_names, text).
    """
    test_txt = os.path.join(humoto_dataset_path, "test.txt")
    if os.path.isfile(test_txt):
        with open(test_txt) as f:
            seq_dirs = [l.strip() for l in f if l.strip()]
        seq_dirs = sorted(seq_dirs)
    else:
        test_dir = os.path.join(humoto_dataset_path, "test")
        seq_dirs = sorted(os.listdir(test_dir))
    if lim is not None:
        seq_dirs = seq_dirs[:lim]

    entries = []
    for seq_dir in tqdm(seq_dirs, desc="loading GT test set"):
        seq_path = os.path.join(humoto_dataset_path, seq_dir)
        if not os.path.isdir(seq_path):
            continue
        pkl_path = None
        for fname in os.listdir(seq_path):
            if fname.endswith(".pkl"):
                pkl_path = os.path.join(seq_path, fname)
                break
        if pkl_path is None:
            continue

        arm, obj, obj_names, _ = load_humoto_sequence(pkl_path)
        text = _read_text_from_yaml(pkl_path)
        key = os.path.basename(seq_dir)
        entries.append((key, arm, obj, obj_names, text))

    return entries


# ── main evaluation ───────────────────────────────────────────────────────────

def run_evaluation(
    evaluator_dir: str,
    infer_dirs: List[str],
    humoto_dataset_path: str,
    out_path: str,
    seq_len: int = 60,
    context_len: int = 0,
    compute_pen: bool = False,
    object_model_path: str = "",
    debug: bool = False,
) -> dict:
    device = dist_util.dev()
    print(f"Device: {device}  seq_len={seq_len}  context_len={context_len}")

    model, feat_mean, feat_std = load_evaluator(evaluator_dir, device)
    num_object_slots = 2
    fk_model = _get_fk_model(device)

    print("Loading HuMoTo GT test set …")
    gt_entries = load_gt_test_set(humoto_dataset_path, lim=20 if debug else None)
    gt_by_key: Dict[str, tuple] = {e[0]: e for e in gt_entries}
    print(f"  {len(gt_by_key)} GT sequences")

    seed_maps: List[Dict[str, str]] = [load_generated_samples(d) for d in infer_dirs]
    for i, (d, m) in enumerate(zip(infer_dirs, seed_maps)):
        print(f"  seed {i}: {len(m)} generated samples in {d}")

    common_keys = sorted(
        set(gt_by_key.keys()).intersection(*[set(m.keys()) for m in seed_maps])
    )
    print(f"Evaluating {len(common_keys)} sequences × {len(infer_dirs)} seeds")
    if len(common_keys) == 0:
        raise RuntimeError(
            "No sequences matched between GT and generated samples.\n"
            "  GT keys (first 5):  " + str(sorted(gt_by_key.keys())[:5]) + "\n"
            "  Seed 0 keys (first 5): " + str(sorted(seed_maps[0].keys())[:5]) + "\n"
            "Ensure inference has finished and sample_*.pt files exist in each seed dir."
        )

    gt_motion_embs: List[np.ndarray] = []
    gt_text_embs: List[np.ndarray] = []
    gen_motion_embs_per_gt: List[List[np.ndarray]] = []
    gen_motion_embs_per_cond: List[np.ndarray] = []
    all_gen_motion_embs: List[np.ndarray] = []
    pen_depths_per_seed: List[List[float]] = [[] for _ in infer_dirs]

    for key in tqdm(common_keys, desc="embedding"):
        _, arm_gt, obj_gt, obj_names_gt, text_gt = gt_by_key[key]

        gt_feats = feats_from_sample(
            arm_gt, obj_gt, obj_names_gt,
            fk_model=fk_model, num_object_slots=num_object_slots,
            seq_len=seq_len, device=device,
            feat_mean=feat_mean, feat_std=feat_std,
            skip_frames=0,
        )
        gt_m_emb = embed_motion(model, gt_feats).cpu().numpy()[0]
        gt_t_emb = embed_text(model, text_gt).cpu().numpy()[0]
        gt_motion_embs.append(gt_m_emb)
        gt_text_embs.append(gt_t_emb)

        seed_embs: List[np.ndarray] = []
        for si, smap in enumerate(seed_maps):
            arm_gen, obj_gen, obj_names_gen, _ = smpldata_from_pt(smap[key])
            gen_feats = feats_from_sample(
                arm_gen, obj_gen, obj_names_gen,
                fk_model=fk_model, num_object_slots=num_object_slots,
                seq_len=seq_len, device=device,
                feat_mean=feat_mean, feat_std=feat_std,
                skip_frames=context_len,
            )
            gen_m_emb = embed_motion(model, gen_feats).cpu().numpy()[0]
            seed_embs.append(gen_m_emb)
            all_gen_motion_embs.append(gen_m_emb)

            if compute_pen and object_model_path:
                pd = compute_pen_depth_humoto(
                    arm_gen, obj_gen, obj_names_gen,
                    object_model_path=object_model_path,
                    device=device,
                    context_len=context_len,
                )
                if pd is not None:
                    pen_depths_per_seed[si].append(pd)

        gen_motion_embs_per_gt.append(seed_embs)
        gen_motion_embs_per_cond.append(np.stack(seed_embs))

    gt_m_np = np.stack(gt_motion_embs)      # (N, D)
    gt_t_np = np.stack(gt_text_embs)        # (N, D)
    all_gen_np = np.stack(all_gen_motion_embs)  # (N*seeds, D)

    print("Computing metrics …")

    # R-precision and MM_dist on generated motions vs GT texts
    gt_m_t = torch.from_numpy(gt_m_np)
    gt_t_t = torch.from_numpy(gt_t_np)
    all_gen_t = torch.from_numpy(all_gen_np)

    # Use one generated embedding per GT sequence (first seed) for R-prec
    gen_per_seq = np.stack([gen_motion_embs_per_gt[i][0] for i in range(len(common_keys))])
    gen_per_seq_t = torch.from_numpy(gen_per_seq)

    rp_gen = compute_r_precision(gen_per_seq_t, gt_t_t)
    rp_gt = compute_r_precision(gt_m_t, gt_t_t)
    mm_dist_gen = compute_matching_score(gen_per_seq_t, gt_t_t)
    mm_dist_gt = compute_matching_score(gt_m_t, gt_t_t)

    results: dict = {
        "fid": frechet_distance(gt_m_np, all_gen_np),
        "diversity": compute_diversity(all_gen_np),
        "multimodality": compute_multimodality(gen_motion_embs_per_cond),
        "R_precision_top_1": rp_gen["R_precision_top_1"],
        "R_precision_top_2": rp_gen["R_precision_top_2"],
        "R_precision_top_3": rp_gen["R_precision_top_3"],
        "MM_dist": mm_dist_gen,
        "gt_R_precision_top_1": rp_gt["R_precision_top_1"],
        "gt_R_precision_top_2": rp_gt["R_precision_top_2"],
        "gt_R_precision_top_3": rp_gt["R_precision_top_3"],
        "gt_MM_dist": mm_dist_gt,
        "gt_diversity": compute_diversity(gt_m_np),
        "n_sequences": len(common_keys),
        "n_seeds": len(infer_dirs),
    }

    if compute_pen:
        seed_pen_means = [float(np.mean(d)) for d in pen_depths_per_seed if d]
        all_pen = [v for d in pen_depths_per_seed for v in d]
        results["pen_depth_mean"] = float(np.mean(all_pen)) if all_pen else None
        results["pen_depth_std"] = float(np.std(seed_pen_means)) if len(seed_pen_means) > 1 else None

    # Per-seed FID and R-precision mean±std
    seed_fids, seed_rp1, seed_rp3 = [], [], []
    for si in range(len(infer_dirs)):
        seed_embs_arr = np.stack([gen_motion_embs_per_gt[i][si] for i in range(len(common_keys))])
        seed_fids.append(frechet_distance(gt_m_np, seed_embs_arr))
        seed_t = torch.from_numpy(seed_embs_arr)
        seed_rp = compute_r_precision(seed_t, gt_t_t)
        seed_rp1.append(seed_rp["R_precision_top_1"])
        seed_rp3.append(seed_rp["R_precision_top_3"])

    results["fid_mean"] = float(np.mean(seed_fids))
    results["fid_std"] = float(np.std(seed_fids))
    results["R_precision_top_1_mean"] = float(np.mean(seed_rp1))
    results["R_precision_top_1_std"] = float(np.std(seed_rp1))
    results["R_precision_top_3_mean"] = float(np.mean(seed_rp3))
    results["R_precision_top_3_std"] = float(np.std(seed_rp3))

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
    parser.add_argument("--humoto_dataset_path", type=str, required=True)
    parser.add_argument("--out_path", type=str, required=True)
    parser.add_argument("--seq_len", type=int, default=60)
    parser.add_argument("--context_len", type=int, default=0)
    parser.add_argument("--compute_pen", action="store_true")
    parser.add_argument("--object_model_path", type=str, default="")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    run_evaluation(
        evaluator_dir=args.evaluator_dir,
        infer_dirs=args.infer_dirs,
        humoto_dataset_path=args.humoto_dataset_path,
        out_path=args.out_path,
        seq_len=args.seq_len,
        context_len=args.context_len,
        compute_pen=args.compute_pen,
        object_model_path=args.object_model_path,
        debug=args.debug,
    )


if __name__ == "__main__":
    main()
