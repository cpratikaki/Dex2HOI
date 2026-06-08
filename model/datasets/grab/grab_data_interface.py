from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np
from joblib import Memory
from torch import Tensor
from torch.utils.data import DataLoader

from model.datasets.dataset_smplrifke import (
    collate_smplrifke_mdm,
    get_cut_by_proximity_range,
    get_mean_and_std,
    load_grab_df_prompts,
)
from model.datasets.grab.grab_utils import (
    get_all_grab_seq_paths,
    get_grab_split_ids,
    grab_seq_path_to_seq_id,
)
from model.datasets.smpldata_preparation import (
    get_extended_smpldata,
    get_grab_extended_smpldata_lst,
)
from model.general_utils import PROJECT_DIR
from model.object_conditioning.object_pointcloud_dataset import (
    GrabObjPcdDataset,
    get_grab_point_cloud_dataset,
    get_in_the_wild_object_point_cloud,
)


class MotionDataUtils:
    """Utility helpers that bundle commonly used dataset operations."""

    @staticmethod
    def cut_by_proximity(smpldata):
        return get_cut_by_proximity_range(smpldata)

    @staticmethod
    def collate_sequences(batch, **kwargs):
        return collate_smplrifke_mdm(batch, **kwargs)

    @staticmethod
    def compute_mean_and_std(
        dataloader: DataLoader, sample_size: Optional[int] = None
    ) -> Tuple[Tensor, Tensor]:
        return get_mean_and_std(dataloader, sample_size=sample_size)


@dataclass
class GrabSequenceFilter:
    """Configuration holder for filtering GRAB sequence lists."""

    split: Optional[str] = None
    limit: Optional[int] = None
    specific_paths: Optional[Sequence[str]] = None


class GrabDataInterface:
    """Central access point for GRAB-related assets used by CP-HOI."""

    def __init__(self, grab_dataset_path: str, cache_root: Optional[str] = None):
        self.grab_dataset_path = grab_dataset_path
        self.cache_root = cache_root or os.path.join(PROJECT_DIR, "cache")
        self._prompts_df = None
        self._obj_pcd_dataset: Optional[GrabObjPcdDataset] = None
        self._obj_pcd_cfg: Optional[Tuple[int, bool, bool, bool]] = None

    # ------------------------------------------------------------------ #
    # Prompts + metadata
    # ------------------------------------------------------------------ #
    def get_prompts(self):
        if self._prompts_df is None:
            self._prompts_df = load_grab_df_prompts()
        return self._prompts_df

    # ------------------------------------------------------------------ #
    # Sequence listing helpers
    # ------------------------------------------------------------------ #
    def get_sequence_paths(
        self, seq_filter: Optional[GrabSequenceFilter] = None
    ) -> List[str]:
        if seq_filter is None:
            seq_filter = GrabSequenceFilter()
        if seq_filter.specific_paths is not None:
            seq_paths = list(seq_filter.specific_paths)
        else:
            seq_paths = get_all_grab_seq_paths(self.grab_dataset_path)
        if seq_filter.split is not None:
            split_ids = set(get_grab_split_ids(seq_filter.split))
            seq_paths = [
                path for path in seq_paths if grab_seq_path_to_seq_id(path) in split_ids
            ]
        if seq_filter.limit is not None:
            seq_paths = list(np.random.permutation(seq_paths))[: seq_filter.limit]
        return seq_paths

    @staticmethod
    def seq_path_to_id(seq_path: str) -> str:
        return grab_seq_path_to_seq_id(seq_path)

    # ------------------------------------------------------------------ #
    # Extended smpldata loading
    # ------------------------------------------------------------------ #
    def load_extended_smpldata_list(
        self,
        seq_paths: Sequence[str],
        fk_device,
        use_cache: bool = True,
        cache_name: str = "cphoi_extended_smpldata_cache",
    ):
        if use_cache:
            cache_dir = os.path.join(self.cache_root, cache_name)
            loader = Memory(cache_dir).cache(get_grab_extended_smpldata_lst)
        else:
            loader = get_grab_extended_smpldata_lst
        return loader(seq_paths, fk_device=fk_device)

    def load_single_extended_smpldata(self, seq_path: str):
        return get_extended_smpldata(seq_path)

    # ------------------------------------------------------------------ #
    # Object point clouds
    # ------------------------------------------------------------------ #
    def get_object_point_cloud_dataset(
        self,
        n_points: int,
        use_cache: bool = True,
        augment_rot_z: bool = False,
        augment_jitter: bool = False,
    ) -> GrabObjPcdDataset:
        cfg = (n_points, use_cache, augment_rot_z, augment_jitter)
        if self._obj_pcd_dataset is None or self._obj_pcd_cfg != cfg:
            self._obj_pcd_dataset = get_grab_point_cloud_dataset(
                self.grab_dataset_path,
                n_points=n_points,
                use_cache=use_cache,
                augment_rot_z=augment_rot_z,
                augment_jitter=augment_jitter,
            )
            self._obj_pcd_cfg = cfg
        return self._obj_pcd_dataset

    @staticmethod
    def get_in_the_wild_object_point_cloud(object_name: str):
        return get_in_the_wild_object_point_cloud(object_name)

    # ------------------------------------------------------------------ #
    # Convenience wrappers
    # ------------------------------------------------------------------ #
    def ensure_sequence_filter(
        self,
        grab_seq_paths: Optional[Sequence[str]],
        grab_split: Optional[str],
        limit: Optional[int],
    ) -> GrabSequenceFilter:
        return GrabSequenceFilter(
            specific_paths=grab_seq_paths, split=grab_split, limit=limit
        )
