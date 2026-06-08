import os
from functools import partial
from typing import List, Optional, Tuple
from copy import deepcopy
import numpy as np
import torch

import torch.distributed as dist_torch
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm
from model.body_model_utils.geometry import axis_angle_to_matrix
from model.body_model_utils.smplrifke_feats import FeatureType, SMPLFeatureProcessor
from model.hoi.obj_slot_utils import (
    compute_gt_mixture_weights,
    compute_gt_relative_offsets,
)
from model.datasets.data_loaders.get_data import worker_init_fn
from model.diffusion_planner.utils import dist_util
from model.hoi.hoi_utils import transform_smpldata
from model.hoi.samplers.samplers import BaseSampler, InferenceJob, KitchenSampler
from model.datasets.smpldata import SmplData
from model.normalizer import Normalizer
from model.datasets.grab.grab_data_interface import GrabDataInterface, MotionDataUtils


class TfmsManager:
    "Helps to retrieve the root transformation in every auto-regressive step"

    def __init__(
        self,
        feature_processor: SMPLFeatureProcessor,
        tfms_processor_lst: List[torch.Tensor],
        normalizer: Optional[Normalizer] = None,
    ):
        self.feature_processor = feature_processor
        self.tfms_processor_lst = tfms_processor_lst
        self.normalizer = normalizer
        self.bs = len(tfms_processor_lst)

    def get_global_tfms_from_features(self, features: torch.Tensor):
        """
        When using with features, it should be the entire sequence length from the beginning of the sequence
        which corresponds to the the tfms_processor which is the initial alignment of the processor
        features: (bs, n_feats, 1, seq_len)
        """
        assert features.shape[0] == self.bs
        tfms_root_global = []
        for b in range(self.bs):
            features_b = (
                features[b].squeeze(1).T
            )  # (n_feats, 1, seq_len) --> (seq_len, n_feats)
            if self.normalizer is not None:
                features_b = self.normalizer.denormalize(features_b)
            smpldata_decoded = self.feature_processor.decode(
                features_b, self.tfms_processor_lst[b]
            )
            tfms_root_global.append(
                get_mat4x4_seq(smpldata_decoded.poses[:, :3], smpldata_decoded.trans)
            )
        return torch.stack(tfms_root_global, dim=0)

    # def get_global_tfms_from_smpldata(self, smpldata: SmplData):
    #     pass


def encode_cphoi_smpldata(smpldata, feature_processor):
    features, tfms_processor = feature_processor.encode(smpldata, return_tfms=True)
    smpldata_decoded = feature_processor.decode(features, tfms_processor[0])
    tfms_root_global = get_mat4x4_seq(
        smpldata_decoded.poses[:, :3], smpldata_decoded.trans
    )
    return features, tfms_processor, smpldata_decoded, tfms_root_global


def _get_feature_slice(
    feature_processor: SMPLFeatureProcessor, feature_type: FeatureType
) -> Optional[Tuple[int, int]]:
    start = 0
    for feat, size in zip(feature_processor.features, feature_processor.sizes):
        end = start + int(size)
        if feat == feature_type:
            return start, end
        start = end
    return None


def apply_xy_plane_aug(smpldata: SmplData) -> SmplData:
    dev, dt = smpldata.poses.device, smpldata.poses.dtype

    def get_random_transform():
        theta = torch.tensor(
            np.random.uniform(0, 2 * np.pi), device=dev, dtype=dt
        )  # scalar
        rot_mat = axis_angle_to_matrix(theta.new_tensor([0.0, 0.0, theta]))  # (3,3)
        # XY translation only (Z stays 0)
        trans_xy = torch.tensor(
            [np.random.uniform(-2, 2), np.random.uniform(-2, 2), 0.0],
            device=dev,
            dtype=dt,
        )
        return rot_mat, trans_xy

    rot_mat, trans_xyz = get_random_transform()
    smpldata_new = transform_smpldata(smpldata, rot_mat, trans_xyz)
    return smpldata_new


def get_first_hand_object_contact_frame(
    smpldata: SmplData,
    contact_threshold: float = 0.0,
) -> Optional[int]:
    """
    Return the first frame index with any hand-object contact (either hand).

    We use contact anchors from ``smpldata.contact``. If contacts are unavailable
    or no frame passes threshold, return None.
    """
    contact = smpldata.contact
    if contact is None:
        return None
    if contact.ndim != 2 or contact.shape[0] == 0:
        return None
    has_contact = (contact > contact_threshold).any(dim=1)
    inds = torch.nonzero(has_contact, as_tuple=False).flatten()
    if inds.numel() == 0:
        return None
    return int(inds[0].item())


class CphoiDataset(Dataset):
    def __init__(
        self,
        grab_dataset_path,
        seq_len=60,
        use_cache=True,
        lim=None,
        cut_by_table_proximity=True,
        features_string="cphoi",
        n_points=1000,
        grab_seq_paths=None,
        grab_split=None,
        pcd_augment_rot_z=False,
        pcd_augment_jitter=False,
        fps=20,
        augment_xy_plane_prob=0.0,
        deterministic_overfit: bool = False,
        start_from_first_contact: bool = False,
        contact_threshold: float = 0.0,
        use_object_displacement: bool = False,
        object_translation_relative_to_root: bool = False,
        use_root_displacement: bool = False,
        x0_as_condition: bool = False,
        object_slot_size: int = 9,
    ):
        super().__init__()
        self.data_interface = GrabDataInterface(grab_dataset_path)
        self.normalizer: Normalizer | None = None
        self.split = grab_split
        self.seq_len = seq_len
        self.augment_xy_plane_prob = augment_xy_plane_prob
        self.deterministic_overfit = deterministic_overfit
        self.start_from_first_contact = start_from_first_contact
        self.contact_threshold = contact_threshold
        self.use_object_displacement = use_object_displacement
        self.object_translation_relative_to_root = object_translation_relative_to_root
        self.use_root_displacement = use_root_displacement
        self.x0_as_condition = x0_as_condition
        self.object_slot_size = object_slot_size
        seq_filter = self.data_interface.ensure_sequence_filter(
            grab_seq_paths, grab_split, lim
        )
        grab_seq_paths = self.data_interface.get_sequence_paths(seq_filter)
        self.obj_pcd_dataset = self.data_interface.get_object_point_cloud_dataset(
            n_points=n_points,
            use_cache=True,
            augment_rot_z=pcd_augment_rot_z,
            augment_jitter=pcd_augment_jitter,
        )
        ext_smpldata_lst = self.data_interface.load_extended_smpldata_list(
            grab_seq_paths, fk_device=dist_util.dev(), use_cache=use_cache
        )

        self.feature_processor = SMPLFeatureProcessor(
            n_pose_joints=ext_smpldata_lst[0]["smpldata"].n_joints,
            n_contact_verts=ext_smpldata_lst[0]["smpldata"].contact.shape[1],
            features_string=features_string,
        )
        self._root_height_slice = _get_feature_slice(
            self.feature_processor, FeatureType.ROOT_HEIGHT
        )
        self._root_trans_slice = _get_feature_slice(
            self.feature_processor, FeatureType.ROOT_TRANS_GLOBAL
        )
        self._object_trans_slice = _get_feature_slice(
            self.feature_processor, FeatureType.OBJECT_TRANS_GLOBAL
        )
        self._object_vel_slice = _get_feature_slice(
            self.feature_processor, FeatureType.OBJECT_VELOCITY_GLOBAL
        )

        df_prompts = self.data_interface.get_prompts()

        self.datapoints = []
        for ext_smpldata in tqdm(
            ext_smpldata_lst, total=len(ext_smpldata_lst), desc="Loading GRAB dataset"
        ):
            seq_path = ext_smpldata["grab_seq_path"]
            smpldata = ext_smpldata["smpldata"]
            object_name = ext_smpldata["object_name"]
            intent_vec = ext_smpldata["intent_vec"]

            if lim is not None and len(self.datapoints) == lim:
                break

            if cut_by_table_proximity:
                start, end = MotionDataUtils.cut_by_proximity(smpldata)
                smpldata = smpldata.cut(start, end)

            if len(smpldata) < self.seq_len:
                continue

            first_contact_frame = get_first_hand_object_contact_frame(
                smpldata, contact_threshold=self.contact_threshold
            )
            if self.start_from_first_contact:
                if first_contact_frame is None:
                    continue
                if len(smpldata) - first_contact_frame < self.seq_len:
                    continue

            features, tfms_processor, smpldata_decoded, tfms_root_global = (
                encode_cphoi_smpldata(smpldata, self.feature_processor)
            )
            self.datapoints.append(
                {
                    "grab_seq_path": seq_path,
                    "features": features,
                    "_smpldata": smpldata,
                    "smpldata": smpldata_decoded,  # the decoded version is aligned with the object and the scene together with the smplx results
                    "text": df_prompts.loc[self.data_interface.seq_path_to_id(seq_path)][
                        "Prompt"
                    ],
                    "object_name": object_name,
                    "intent_vec": intent_vec,
                    "tfms_processor": tfms_processor,
                    "tfms_root_global": tfms_root_global,
                    "first_contact_frame": first_contact_frame,
                }
            )

    def set_normalizer(self, normalizer: Normalizer):
        self.normalizer = normalizer

    @property
    def n_joints(self):
        return self.feature_processor.n_pose_joints

    @property
    def n_feats(self):
        base = sum(self.feature_processor.sizes)
        if self.object_slot_size == 18:
            base += 9  # rel_left(3) + rel_right(3) + weight_logits(3)
        return base

    def __len__(self):
        return len(self.datapoints)

    def get_object_pcd(self, obj_name: str):
        pcd_ds_idx = self.obj_pcd_dataset.name2idx[obj_name]
        return self.obj_pcd_dataset[pcd_ds_idx]

    def __getitem__(self, idx: int | Tuple[int, int]):
        if isinstance(idx, tuple):
            idx, start_frame = idx
        else:
            start_frame = None

        data = self.datapoints[idx]
        if (
            self.augment_xy_plane_prob > 0.0
            and np.random.rand() < self.augment_xy_plane_prob
        ):
            smpldata_raw = apply_xy_plane_aug(deepcopy(data["_smpldata"]))
            features_seq, tfms_processor, smpldata, tfms_root_global = (
                encode_cphoi_smpldata(smpldata_raw, self.feature_processor)
            )
        else:
            features_seq = data["features"]
            tfms_root_global = data["tfms_root_global"]
            tfms_processor = data["tfms_processor"]
            smpldata = data["smpldata"]
            smpldata_raw = data["_smpldata"]

        if start_frame is not None:
            start = start_frame
        elif self.start_from_first_contact:
            first_contact_frame = data.get("first_contact_frame")
            if first_contact_frame is None:
                # Defensive fallback; this datapoint should have been filtered out.
                start = 0
            else:
                start = int(first_contact_frame)
        elif self.deterministic_overfit:
            start = 0
        else:
            start = np.random.randint(len(features_seq) - self.seq_len + 1)
        end = start + self.seq_len
        features = features_seq[start:end].clone()
        tfms_root_global = tfms_root_global[start]
        tfm_processor = tfms_processor[start]

        obj_x0 = None
        root_x0 = None
        if self.use_root_displacement:
            # Preferred path for reduced "humoto" representation:
            # root_trans_global is displaced from frame-0.
            if self._root_trans_slice is not None:
                r0, r1 = self._root_trans_slice
                root_trans0 = features[0:1, r0:r1].clone()
                # Store the raw feature value (same reference used for displacement)
                # so that restoration via root_x0 + decoded displacement is consistent.
                root_x0 = features[0, r0:r1].clone()
                if self.x0_as_condition:
                    features[:, r0:r1] = features[:, r0:r1] - root_trans0
                else:
                    features[1:, r0:r1] = features[1:, r0:r1] - root_trans0
            # Backward compatibility for velocity-based root representation.
            elif self._root_height_slice is not None:
                h0, h1 = self._root_height_slice
                root_height0 = features[0:1, h0:h1].clone()
                if self.x0_as_condition:
                    features[:, h0:h1] = features[:, h0:h1] - root_height0
                else:
                    features[1:, h0:h1] = features[1:, h0:h1] - root_height0

        if self.object_translation_relative_to_root and self._object_trans_slice is not None:
            t0, t1 = self._object_trans_slice
            root_trans_abs = smpldata.trans[start:end].clone()
            features[:, t0:t1] = features[:, t0:t1] - root_trans_abs
            if self._object_vel_slice is not None:
                v0, v1 = self._object_vel_slice
                root_vel_abs = torch.zeros_like(root_trans_abs)
                root_vel_abs[1:] = root_trans_abs[1:] - root_trans_abs[:-1]
                features[:, v0:v1] = features[:, v0:v1] - root_vel_abs

        if self.use_object_displacement and self._object_trans_slice is not None:
            t0, t1 = self._object_trans_slice
            obj_x0 = features[0, t0:t1].clone()
            if self.x0_as_condition:
                features[:, t0:t1] = features[:, t0:t1] - obj_x0.unsqueeze(0)
            else:
                features[1:, t0:t1] = features[1:, t0:t1] - obj_x0.unsqueeze(0)

        # ── 18D extra: append wrist-relative offsets + weight logits ──────
        if self.object_slot_size == 18:
            # smpldata_raw has real joint positions from SMPLX FK
            obj_trans = smpldata_raw.trans_obj[start:end]  # (T, 3)
            joints = smpldata_raw.joints
            if joints.ndim == 2:
                joints = joints.reshape(-1, 52, 3)
            joints = joints[start:end]  # (T, 52, 3)
            poses = smpldata_raw.poses
            if poses.ndim == 2:
                poses = poses.reshape(-1, 52, 3)
            poses = poses[start:end]  # (T, 52, 3)

            left_wrist_pos = joints[:, 20, :]   # (T, 3)
            right_wrist_pos = joints[:, 21, :]  # (T, 3)
            left_wrist_rot = axis_angle_to_matrix(poses[:, 20, :])   # (T, 3, 3)
            right_wrist_rot = axis_angle_to_matrix(poses[:, 21, :])  # (T, 3, 3)

            rel_left, rel_right, _ = compute_gt_relative_offsets(
                obj_trans, left_wrist_pos, left_wrist_rot,
                right_wrist_pos, right_wrist_rot,
            )
            gt_weights = compute_gt_mixture_weights(
                obj_trans, left_wrist_pos, right_wrist_pos,
            )
            gt_logits = torch.log(gt_weights.clamp(min=1e-8))

            extra_18d = torch.cat([rel_left, rel_right, gt_logits], dim=-1)  # (T, 9)
            features = torch.cat([features, extra_18d], dim=-1)

        if self.normalizer is not None:
            features = self.normalizer.normalize(features)

        obj_name = data["object_name"]
        obj_points = self.get_object_pcd(obj_name)

        """
        tfm_processor stores the processor alignment and it's being used to cancel it for inference time
            it's a (4, 4) matrix
        tfms_root_global is root rotation in each frame (after the alignment fix!!!)
            it's a (seq_len, 4, 4) matrix
        So, to sum up, tfm_processor should be used with the when the features are being decoded to cancel the processor alignment
        and then, tfms_root_global should be inserted to the model's condition to inform it about the actual root transformation
        """

        output = {
            "features": features,
            "text": data["text"],
            "obj_points": obj_points,
            "tfms_root_global": tfms_root_global,  # (4, 4)
            "tfm_processor": tfm_processor,  # (4, 4)
            "metadata": {
                "grab_seq_path": data["grab_seq_path"],
                "object_name": data["object_name"],
                "intent_vec": data["intent_vec"],
                "range": (start, end),
                "object_translation_relative_to_root": self.object_translation_relative_to_root,
            },
        }
        if self.x0_as_condition:
            if self.use_root_displacement:
                output["root_x0"] = root_x0.float()
            if self.use_object_displacement and obj_x0 is not None:
                output["obj_x0"] = obj_x0.float()
        return output


def get_mat4x4(rot_axis_angle, trans):
    rot_mat = axis_angle_to_matrix(rot_axis_angle)
    cur_tfm = torch.eye(4, device=rot_mat.device)
    cur_tfm[:3, :3] = rot_mat
    cur_tfm[:3, 3] = trans
    return cur_tfm


def get_mat4x4_seq(rot_axis_angle, trans):
    """
    rot_axis_angle: (T, 3)
    trans: (T, 3)
    """
    rot_mat = axis_angle_to_matrix(rot_axis_angle)
    tfm = torch.eye(4, device=rot_mat.device).repeat(rot_mat.shape[0], 1, 1)
    tfm[:, :3, :3] = rot_mat
    tfm[:, :3, 3] = trans
    return tfm


def get_cphoi_dataloader(
    grab_dataset_path: str,
    batch_size: int,
    experiment_dir: str,
    is_training: bool,
    context_len: int = 20,
    pred_len: int = 40,
    lim: Optional[int] = None,
    n_points: int = 512,
    seed=None,
    use_normalizer: bool = True,
    grab_seq_paths: Optional[List[str]] = None,
    pcd_augment_rot_z: bool = False,
    pcd_augment_jitter: bool = False,
    fps: int = 20,
    feature_names: Optional[List[str] | str] = None,
    grab_split: Optional[str] = "train",
    pred_len_dataset: Optional[int] = None,
    is_enforce_motion_length: bool = False,
    augment_xy_plane_prob: bool = False,
    deterministic_overfit: bool = False,
    start_from_first_contact: bool = False,
    contact_threshold: float = 0.0,
    use_object_displacement: bool = False,
    object_translation_relative_to_root: bool = False,
    use_root_displacement: bool = False,
    x0_as_condition: bool = False,
    object_slot_size: int = 9,
    distributed: bool = False,
):
    if pred_len_dataset is None:
        pred_len_dataset = pred_len
    total_seq_len_ds = context_len + pred_len_dataset
    total_seq_len_model = context_len + pred_len

    assert fps == 20

    dataset = CphoiDataset(
        grab_dataset_path,
        seq_len=total_seq_len_ds,
        lim=lim,
        n_points=n_points,
        grab_seq_paths=grab_seq_paths,
        pcd_augment_rot_z=pcd_augment_rot_z,
        pcd_augment_jitter=pcd_augment_jitter,
        fps=fps,
        features_string=feature_names,
        grab_split=grab_split,
        use_cache=True,
        augment_xy_plane_prob=augment_xy_plane_prob,
        deterministic_overfit=deterministic_overfit,
        start_from_first_contact=start_from_first_contact,
        contact_threshold=contact_threshold,
        use_object_displacement=use_object_displacement,
        object_translation_relative_to_root=object_translation_relative_to_root,
        use_root_displacement=use_root_displacement,
        x0_as_condition=x0_as_condition,
        object_slot_size=object_slot_size,
    )

    enforce_motion_length = None
    if is_enforce_motion_length:  # :(
        enforce_motion_length = total_seq_len_model
    collate = partial(
        MotionDataUtils.collate_sequences,
        pred_len=pred_len,
        context_len=context_len,
        enforce_motion_length=enforce_motion_length,
    )
    shuffle = seed is None or grab_seq_paths is not None

    _is_ddp = distributed and dist_torch.is_initialized() and dist_torch.get_world_size() > 1
    _is_rank0 = (not _is_ddp) or dist_torch.get_rank() == 0

    def _make_loader(ds, use_dist_sampler: bool = False):
        """Build a DataLoader; use_dist_sampler controls whether DistributedSampler is used."""
        if use_dist_sampler and _is_ddp:
            sampler = DistributedSampler(ds, shuffle=shuffle)
            return DataLoader(
                ds,
                batch_size=batch_size,
                num_workers=8,
                drop_last=True,
                collate_fn=collate,
                sampler=sampler,
                persistent_workers=True,
                worker_init_fn=partial(worker_init_fn, seed=seed),
            )
        return DataLoader(
            ds,
            batch_size=batch_size,
            num_workers=8,
            drop_last=True,
            collate_fn=collate,
            shuffle=shuffle,
            persistent_workers=True,
            worker_init_fn=partial(worker_init_fn, seed=seed),
        )

    if use_normalizer:
        if is_training:
            # Normalizer must be computed from the full dataset (not a shard).
            # Only rank 0 computes and saves; other ranks wait then load.
            if _is_rank0:
                norm_loader = _make_loader(dataset, use_dist_sampler=False)
                mean, std = MotionDataUtils.compute_mean_and_std(
                    norm_loader, sample_size=2000
                )
                normalizer = Normalizer(mean, std, eps=1e-5)
                normalizer.save(experiment_dir)
            if _is_ddp:
                dist_torch.barrier()  # wait for rank 0 to finish writing
            normalizer = Normalizer.from_dir(experiment_dir)
        else:
            normalizer = Normalizer.from_dir(experiment_dir)
        dataset.set_normalizer(normalizer)

    # Build the training dataloader with DistributedSampler (or plain shuffle)
    dataloader = _make_loader(dataset, use_dist_sampler=True)
    return dataloader


class LazyInferenceDataset:
    def __init__(
        self,
        grab_dataset_path: str,
        n_points: int,
        normalizer: Normalizer,
        features_string: str,
        start_from_first_contact: bool = False,
        contact_threshold: float = 0.0,
    ):
        self.data_interface = GrabDataInterface(grab_dataset_path)
        self.obj_pcd_dataset = self.data_interface.get_object_point_cloud_dataset(
            n_points=n_points,
            use_cache=True,
            augment_rot_z=False,
            augment_jitter=False,
        )
        self.feature_processor = SMPLFeatureProcessor(
            n_pose_joints=52,
            n_contact_verts=60,
            features_string=features_string,
        )
        self.df_prompts = self.data_interface.get_prompts()
        self.normalizer = normalizer
        self.start_from_first_contact = start_from_first_contact
        self.contact_threshold = contact_threshold

    def get_object_pcd(self, obj_name: str):
        if os.path.exists(obj_name):
            print(f"Loading object from {obj_name}")
            return self.data_interface.get_in_the_wild_object_point_cloud(obj_name)
        else:
            pcd_ds_idx = self.obj_pcd_dataset.name2idx[obj_name]
            return self.obj_pcd_dataset[pcd_ds_idx]

    def get_datapoint(
        self, inference_job: InferenceJob, sampler: Optional[BaseSampler] = None
    ):
        seq_paths = self.data_interface.get_sequence_paths()
        grab_seq_path = inference_job.grab_seq_path or np.random.choice(seq_paths)
        print(f"LazyInferenceDataset: Loading grab sequence from {grab_seq_path}")
        ext_smpldata = self.data_interface.load_single_extended_smpldata(grab_seq_path)
        smpldata = ext_smpldata["smpldata"]
        intent_vec = ext_smpldata["intent_vec"]
        object_name = ext_smpldata["object_name"]

        # set text
        if inference_job.text is not None:
            text = inference_job.text
        else:
            text = self.df_prompts.loc[self.data_interface.seq_path_to_id(grab_seq_path)][
                "Prompt"
            ]

        # set object
        if inference_job.object_name is not None:
            object_name = inference_job.object_name

        if sampler is not None and isinstance(sampler, KitchenSampler):
            _start, _end, _obj_orient, _obj_transl = sampler.get_prefix_values()
            smpldata.poses_obj[_start:_end] = _obj_orient
            smpldata.trans_obj[_start:_end] = _obj_transl

        # set start
        if inference_job.start_frame is not None:
            start = inference_job.start_frame
        elif self.start_from_first_contact:
            start_contact = get_first_hand_object_contact_frame(
                smpldata, contact_threshold=self.contact_threshold
            )
            if start_contact is not None:
                start = start_contact
            else:
                start, _ = MotionDataUtils.cut_by_proximity(smpldata)
            print(f"cutting to frame {start}")
        else:
            start, _ = MotionDataUtils.cut_by_proximity(smpldata)
            assert sampler is None or not isinstance(sampler, KitchenSampler)

    
        features, tfms_processor, smpldata_decoded, tfms_root_global = (
            encode_cphoi_smpldata(smpldata, self.feature_processor)
        )

        features = features[start:]
        tfms_root_global = tfms_root_global[start:]

        if self.normalizer is not None:
            features = self.normalizer.normalize(features)
       
        
        obj_points = self.get_object_pcd(object_name)

        return {
            "features": features,
            "text": text,
            "obj_points": obj_points,
            "tfms_root_global": tfms_root_global,  # (seq_len, 4, 4)
            "tfm_processor": tfms_processor[0],  # (4, 4)
            "metadata": {
                "grab_seq_path": grab_seq_path,
                "intent_vec": intent_vec,
                "object_name": object_name,
                "range": (start, None),
            },
        }
