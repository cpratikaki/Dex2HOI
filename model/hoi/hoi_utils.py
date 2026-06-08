from copy import deepcopy
from typing import List
import numpy as np
import torch

from model.body_model_utils.geometry import axis_angle_to_matrix, matrix_to_axis_angle
from model.diffusion_planner.utils import dist_util
from model.datasets.dataset_smplrifke import samples_to_smpldata_lst
from model.datasets.grab.grab_utils import get_MANO_SMPLX_vertex_ids
from model.datasets.smpldata import SmplData, SmplModelsFK
from model.normalizer import Normalizer
from model.objects_fk import ObjectModel


class FeaturesDecoderWrapper:
    def __init__(
        self,
        feature_processor,
        normalizer: Normalizer,
        tfm_processor: torch.Tensor,
    ):
        self.feature_processor = feature_processor
        self.normalizer = normalizer
        self.tfm_processor = tfm_processor

    def decode(self, features) -> List[SmplData]:
        smpldata_lst = samples_to_smpldata_lst(
            features, self.normalizer, self.feature_processor, self.tfm_processor
        )
        return smpldata_lst


def smpldata_to_contact_pairs(smpldata_lst, *args, **kwargs):
    """Stub: ContactPairsSequence has been removed. Returns list of None."""
    if isinstance(smpldata_lst, list):
        return [None] * len(smpldata_lst)
    return None


def transform_smpldata(
    smpldata: SmplData, rot_mat: torch.Tensor, trans_xyz: torch.Tensor
):
    """
    Only transform the body and object.
    """
    assert rot_mat.shape == (3, 3)
    assert trans_xyz.shape == (3,)

    seq_len = len(smpldata)
    rot_mat = rot_mat.expand(seq_len, -1, -1)
    trans_xyz = trans_xyz.unsqueeze(0).expand(seq_len, -1)
    smpldata_new = deepcopy(smpldata)

    # body
    smpldata_new.poses[:, :3] = matrix_to_axis_angle(
        rot_mat @ axis_angle_to_matrix(smpldata_new.poses[:, :3])
    )
    smpldata_new.trans = (
        torch.einsum("bij,bj->bi", rot_mat, smpldata_new.trans) + trans_xyz
    )
    smpldata_new.joints = torch.einsum(
        "bij,bkj->bki", rot_mat, smpldata_new.joints
    ) + trans_xyz.unsqueeze(1).expand(
        len(smpldata_new), smpldata_new.joints.shape[1], 3
    )

    # object (if present)
    smpldata_new.poses_obj = matrix_to_axis_angle(
        rot_mat.transpose(1, 2) @ axis_angle_to_matrix(smpldata_new.poses_obj)
    )
    smpldata_new.trans_obj = (
        torch.einsum("bij,bj->bi", rot_mat, smpldata_new.trans_obj) + trans_xyz
    )
    return smpldata_new
