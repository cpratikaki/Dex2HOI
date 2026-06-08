from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Optional
import torch
from tqdm import tqdm
import numpy as np
from copy import deepcopy
from model.body_model_utils.geometry import axis_angle_to_matrix
from model.diffusion_planner.utils import dist_util
from model.hoi.hoi_utils import transform_smpldata
from model.hoi.samplers.samplers import (
    InferenceJob,
    KitchenSampler,
    surface_loc_to_corners,
)
from model.datasets.grab.grab_utils import (
    get_all_grab_seq_paths,
    get_df_grab_index,
    get_df_prompts,
    get_grab_split_ids,
    get_table_params,
    grab_seq_id_to_seq_path,
    grab_seq_path_to_seq_id,
)
from model.datasets.smpldata import SmplData
from scipy.spatial import distance_matrix as cdist
import numpy as np
from model.datasets.grab.grab_utils import load_mesh
from model.datasets.grab.grab_utils import grab_seq_id_to_seq_path
from model.datasets.smpldata_preparation import get_extended_smpldata
from objects_fk import ObjectModel


