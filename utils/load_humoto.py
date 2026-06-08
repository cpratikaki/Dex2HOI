import pickle
import os
import numpy as np
import copy
from .rotation_helper import quaternion_to_matrix, matrix_to_quaternion
from model.body_model_utils.geometry import rotation_6d_to_matrix
import yaml
import trimesh
from typing import Dict, List, Optional, Any
import torch
import logging

logging.getLogger("trimesh").setLevel(logging.WARNING)

try:
    HUMOTO_OBJECT_DIR = os.environ.get('HUMOTO_OBJECT_DIR')
    HUMOTO_DATASET_DIR = os.environ.get('HUMOTO_DATASET_DIR')
except:
    HUMOTO_OBJECT_DIR = None
    HUMOTO_DATASET_DIR = None

Z_UP_TO_Y_UP = np.array([
    [1, 0, 0, 0],
    [0, 0, 1, 0],
    [0, -1, 0, 0],
    [0, 0, 0, 1]
])


def load_one_humoto_sequence(
    data_path: str,
    include_text: bool = True,
    y_up: bool = False,
    object_model: bool = True, 
    object_model_path: Optional[str] = HUMOTO_OBJECT_DIR, 
    object_modality: List[str] = ['mesh', 'pc'],
    pose_params: bool = True,
    bone_names: Optional[List[str]] = None
) -> Dict[str, Any]:
    """
    Load one HUMOTO sequence from the specified data path.
    
    This function loads a complete HUMOTO sequence including human motion data,
    object poses, optional 3D models, and metadata. It handles coordinate system
    conversions and provides various data modalities.
    
    Args:
        data_path: Path to the sequence directory containing .pkl and .yaml files.
        include_text: Whether to load text metadata from .yaml file.
        y_up: If True, converts from Z-up to Y-up coordinate system.
        object_model: Whether to load 3D object models.
        object_model_path: Path to object model directory (uses HUMOTO_OBJECT_DIR env var if None).
        object_modality: List of object modalities to load ('mesh', 'pc').
        pose_params: Whether to extract pose parameters from armature data.
        bone_names: List of specific bone names to extract (None for all bones).
    
    Returns:
        Dictionary containing the loaded sequence data:
        - armature: List of dictionaries with bone transforms per frame
        - objects: Dictionary mapping object names to pose sequences
        - text: Text metadata (if include_text=True)
        - object_models: 3D object models (if object_model=True)
        - armature_pose_params: Extracted pose parameters (if pose_params=True)
        - object_pose_params: Object pose parameters (if pose_params=True)
    
    Raises:
        FileNotFoundError: If required files are missing.
        ValueError: If data format is invalid.
        KeyError: If required data keys are missing.
    """
    # Input validation
    if not os.path.exists(data_path):
        if HUMOTO_DATASET_DIR is not None:
            data_path = os.path.join(HUMOTO_DATASET_DIR, data_path)
            if not os.path.exists(data_path):
                raise FileNotFoundError(f"Data path does not exist: {data_path}")
        else:
            raise FileNotFoundError(f"Data path does not exist: {data_path}")
    
    if not os.path.isdir(data_path):
        raise ValueError(f"Data path is not a directory: {data_path}")
    
    file_name = data_path.split('/')[-1]
    pk_file_path = os.path.join(data_path, f'{file_name}.pkl')
    
    if not os.path.exists(pk_file_path):
        raise FileNotFoundError(f"Pickle file not found: {pk_file_path}")
    
    # Load the main data
    with open(pk_file_path, 'rb') as f:
        data = pickle.load(f)
    
    # Validate required keys
    required_keys = ['armature', 'objects']
    for key in required_keys:
        if key not in data:
            raise KeyError(f"Required key '{key}' not found in data")
    
    object_names = list(data['objects'].keys())
    if y_up:
        for obj_name in object_names:
            transform = np.array(data['objects'][obj_name], dtype=np.float32)
            transform_matrix = quaternion_to_matrix(transform)
            transform_matrix_y_up = Z_UP_TO_Y_UP @ transform_matrix
            transform_quat = matrix_to_quaternion(transform_matrix_y_up)
            data['objects'][obj_name] = transform_quat
    if object_model:
        if 'object_models' in data:
            if 'pc' in object_modality:
                for obj_name in data['object_models']:
                    v, f = data['object_models'][obj_name]['mesh']
                    obj_mesh = trimesh.Trimesh(v, f)
                    pcs, face_idx = trimesh.sample.sample_surface(obj_mesh, 10000)
                    pcs = np.array(pcs, dtype=np.float32)
                    nrms = np.array(obj_mesh.face_normals[face_idx], dtype=np.float32)
                    data['object_models'][obj_name]['pc'] = np.concatenate([pcs, nrms], axis=-1)
        else:
            if object_model_path is None:
                raise ValueError("object_model_path must be provided when object_model=True")
            
            if not os.path.exists(object_model_path):
                raise FileNotFoundError(f"Object model path does not exist: {object_model_path}")
            
            data['object_models'] = {}
            for obj_name in object_names:
                object_model_name = obj_name.split('.')[0]
                obj_path = os.path.join(object_model_path, object_model_name, f'{object_model_name}.obj')
                if not os.path.exists(obj_path) and HUMOTO_OBJECT_DIR and HUMOTO_OBJECT_DIR != object_model_path:
                    alt_path = os.path.join(HUMOTO_OBJECT_DIR, object_model_name, f'{object_model_name}.obj')
                    if os.path.exists(alt_path):
                        obj_path = alt_path
                object_model = load_object_model(obj_path, object_modality)
                data['object_models'][obj_name] = object_model
    if include_text:
        text_file = os.path.join(data_path, f'{file_name}.yaml')
        if not os.path.exists(text_file):
            print(f"Warning: Text file not found: {text_file}")
            data['text'] = None
        else:
            try:
                with open(text_file, 'r') as f:
                    data['text'] = yaml.safe_load(f)
            except Exception as e:
                print(f"Warning: Failed to load text file: {e}")
                data['text'] = None
    if pose_params:
        data['armature_pose_params'] = get_pose_params(data['armature'], bone_names)
        data['object_pose_params'] = get_object_poses(data['objects'])
    return data
    
def load_object_model(obj_path: str, object_modality: List[str] = ['mesh', 'pc']) -> Dict[str, Any]:
    """
    Load the object model from the specified path.

    Args:
        obj_path: Path to the object model.
        object_modality: List of object modalities to load ('mesh', 'pc').

    Returns:
        Dictionary containing the object model data:
        - mesh: Mesh data (vertices, faces)
        - pc: Point cloud data (N, 3)
    """
    object_model = {}
    if not os.path.exists(obj_path):
        print(f"Warning: Object model not found: {obj_path}")
        return object_model
    try:
        obj_mesh = trimesh.load(obj_path)
        if isinstance(obj_mesh, trimesh.Scene):
            obj_mesh = trimesh.util.concatenate(obj_mesh.dump())
        verts = np.array(obj_mesh.vertices, dtype=np.float32)
        faces = np.array(obj_mesh.faces, dtype=np.int64)
        object_model['mesh'] = (verts, faces)
        
        if 'pc' in object_modality:
            pcs, face_idx = trimesh.sample.sample_surface(obj_mesh, 10000)
            pcs = np.array(pcs, dtype=np.float32)
            nrms = np.array(obj_mesh.face_normals[face_idx], dtype=np.float32)
            object_model['pc'] = np.concatenate([pcs, nrms], axis=-1)
    except Exception as e:
        print(f"Warning: Failed to load object model {obj_path}: {e}")
    return object_model


def list_all_sequences(data_path: str) -> List[str]:
    """
    List all sequence directories in the specified data path.
    
    This function scans the data directory and returns all subdirectories
    that contain HUMOTO sequences.
    
    Args:
        data_path: Path to the directory containing sequence folders.
    
    Returns:
        List of full paths to sequence directories.
    
    Raises:
        FileNotFoundError: If data_path does not exist.
        ValueError: If data_path is not a directory.
    """
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Data path does not exist: {data_path}")
    
    if not os.path.isdir(data_path):
        raise ValueError(f"Data path is not a directory: {data_path}")
    
    IGNORED_DIRS = {"videos", "videos_2moving"}
    sequences = os.listdir(data_path)
    sequences = [os.path.join(data_path, f) for f in sequences if os.path.isdir(os.path.join(data_path, f)) and f not in IGNORED_DIRS]
    return sequences


def get_pose_params(armature_data: List[Dict[str, List[float]]], bone_names: Optional[List[str]] = None) -> Dict[str, np.ndarray]:
    """
    Extract pose parameters from armature data.
    
    This function extracts pose parameters for specified bones from the armature
    data, converting them into a dictionary of NumPy arrays.
    
    Args:
        armature_data: List of dictionaries containing bone transforms per frame.
                      Each dictionary maps bone names to [quat, loc] lists.
        bone_names: List of bone names to extract (None for all bones).
    
    Returns:
        Dictionary mapping bone names to pose parameter arrays of shape [T, 7].
    
    Raises:
        ValueError: If armature_data is empty or bone_names contains invalid names.
        KeyError: If specified bone names are not found in the data.
    """
    if not armature_data:
        raise ValueError("armature_data cannot be empty")
    
    pose_params = {}
    if bone_names is None:
        bone_names = list(armature_data[0].keys())
    
    for bone_name in bone_names:
        if bone_name not in armature_data[0]:
            raise KeyError(f"Bone '{bone_name}' not found in armature data")
        
        transform_data = [armature_data[i][bone_name] for i in range(len(armature_data))]
        transform_data = np.array(transform_data, dtype=np.float32)  # [B, 7]
        pose_params[bone_name] = transform_data
    return pose_params

def get_object_poses(object_data: Dict[str, List[List[float]]]) -> Dict[str, np.ndarray]:
    """
    Extract object pose parameters from object data.
    
    This function extracts pose parameters for all objects from the object
    data, converting them into a dictionary of NumPy arrays.
    
    Args:
        object_data: Dictionary mapping object names to pose sequences.
                    Each pose sequence is a list of [quat, loc] lists.
    
    Returns:
        Dictionary mapping object names to pose parameter arrays of shape [T, 7].
    
    Raises:
        ValueError: If object_data is empty or contains invalid data.
    """
    if not object_data:
        raise ValueError("object_data cannot be empty")
    
    object_pose = {}
    for obj in object_data:
        poses = object_data.get(obj)
        if poses is None:
            print(f"Warning: Empty pose data for object '{obj}'")
            continue
        if isinstance(poses, np.ndarray):
            if poses.size == 0:
                print(f"Warning: Empty pose data for object '{obj}'")
                continue
            transform_data = poses.astype(np.float32, copy=False)
        else:
            if len(poses) == 0:
                print(f"Warning: Empty pose data for object '{obj}'")
                continue
            transform_data = np.array(poses, dtype=np.float32)  # [B, 7]
        object_pose[obj] = transform_data
    return object_pose

def recenter_object(obj_mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """
    Recenter the object mesh. Object mesh in the HUMOTO dataset is centered by the center of its bounding box.
    Args:
        obj_mesh: trimesh.Trimesh
    Returns:
        obj_mesh: trimesh.Trimesh
    """
    obj_bbox = obj_mesh.bounds
    obj_bbox_center = (obj_bbox[0] + obj_bbox[1]) / 2
    obj_mesh.vertices -= obj_bbox_center
    return obj_mesh

def get_transformed_object(object_model: Dict[str, Any], object_pose_params: torch.Tensor) -> Dict[str, Any]:
    """Transform object model vertices using pose parameters.

    Supports multiple pose formats:
    - 7D: quaternion (4) + translation (3)
    - 9D: rot6d (6) + translation (3)
    - 12D: rot6d (6) + translation (3) + velocity (3) - velocity is ignored for transform
    - 18D: rot6d (6) + rel_left (3) + rel_right (3) + free_trans (3) + weight_logits (3)
    """
    object_transformed = {}
    pose_dim = object_pose_params.shape[-1]
    if pose_dim in (9, 12):
        # 6D rotation format (with optional velocity for 12D)
        object_pose_rot_matrix = rotation_6d_to_matrix(object_pose_params[..., :6])
        object_trans = object_pose_params[..., 6:9]
    elif pose_dim == 18:
        # 18D slot: [rot6d(6) | rel_left(3) | rel_right(3) | free_trans(3) | weight_logits(3)]
        object_pose_rot_matrix = rotation_6d_to_matrix(object_pose_params[..., :6])
        object_trans = object_pose_params[..., 12:15]
    else:
        # Quaternion format (7D)
        object_pose_rot_matrix = quaternion_to_matrix(object_pose_params[..., :4])
        object_trans = object_pose_params[..., 4:7]
    if 'mesh' in object_model:
        v, f = object_model['mesh']
        if len(v.shape) == 2:
            v = v.unsqueeze(0)
        if v.shape[0] != object_pose_params.shape[0]:
            v = v.repeat(object_pose_params.shape[0], 1, 1)
        v = torch.matmul(v, object_pose_rot_matrix.transpose(1, 2)) + object_trans[:, None]
        object_transformed['mesh'] = (v, f)
    if 'pc' in object_model:
        pcs = object_model['pc']
        if len(pcs.shape) == 2:
            pcs = pcs.unsqueeze(0)
        if pcs.shape[0] != object_pose_params.shape[0]:
            pcs = pcs.repeat(object_pose_params.shape[0], 1, 1)
        # pc may be 6D (positions + normals); apply transform only to positions
        pos = pcs[..., :3]
        pos = torch.matmul(pos, object_pose_rot_matrix.transpose(1, 2)) + object_trans[:, None]
        if pcs.shape[-1] > 3:
            nrms = torch.matmul(pcs[..., 3:6], object_pose_rot_matrix.transpose(1, 2))
            pcs = torch.cat([pos, nrms], dim=-1)
        else:
            pcs = pos
        object_transformed['pc'] = pcs
    return object_transformed

# --- Humoto Dataset/Dataloader ---
class HumotoSequenceDataset(torch.utils.data.Dataset):
    """PyTorch Dataset for HUMOTO sequences."""

    def __init__(
        self,
        data_root: Optional[str] = None,
        sequence_paths: Optional[List[str]] = None,
        include_text: bool = True,
        y_up: bool = False,
        object_model: bool = False,
        object_model_path: Optional[str] = HUMOTO_OBJECT_DIR,
        object_modality: Optional[List[str]] = None,
        pose_params: bool = True,
        bone_names: Optional[List[str]] = None,
        cache: bool = False,
    ) -> None:
        if object_modality is None:
            object_modality = ['mesh', 'pc']

        if sequence_paths is None:
            if data_root is None:
                if HUMOTO_DATASET_DIR is None:
                    raise ValueError("data_root must be provided when HUMOTO_DATASET_DIR is not set")
                data_root = HUMOTO_DATASET_DIR
            sequence_paths = list_all_sequences(data_root)
            sequence_paths = sorted(sequence_paths)
        else:
            if data_root is not None:
                sequence_paths = [
                    os.path.join(data_root, p) if not os.path.isabs(p) else p
                    for p in sequence_paths
                ]

        self.sequence_paths = sequence_paths
        self.sequence_names = [os.path.basename(p.rstrip(os.sep)) for p in self.sequence_paths]
        self.include_text = include_text
        self.y_up = y_up
        self.object_model = object_model
        if object_model_path:
            self.object_model_path = object_model_path
        else:
            self.object_model_path = HUMOTO_OBJECT_DIR
        self.object_modality = object_modality
        self.pose_params = pose_params
        self.bone_names = bone_names
        self._cache = {} if cache else None

    def __len__(self) -> int:
        return len(self.sequence_paths)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        if self._cache is not None and idx in self._cache:
            return copy.deepcopy(self._cache[idx])

        seq_path = self.sequence_paths[idx]
        data = load_one_humoto_sequence(
            seq_path,
            include_text=self.include_text,
            y_up=self.y_up,
            object_model=self.object_model,
            object_model_path=self.object_model_path,
            object_modality=self.object_modality,
            pose_params=self.pose_params,
            bone_names=self.bone_names,
        )
        data['sequence_name'] = self.sequence_names[idx]
        data['sequence_path'] = seq_path
        if 'armature' in data:
            data['num_frames'] = len(data['armature'])

        if self._cache is not None:
            self._cache[idx] = data
            return copy.deepcopy(data)
        return data


def humoto_collate(batch: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Return a list so variable-length sequences don't get stacked."""
    return batch


def create_humoto_dataloader(
    data_root: Optional[str] = None,
    sequence_paths: Optional[List[str]] = None,
    batch_size: int = 1,
    shuffle: bool = False,
    num_workers: int = 0,
    pin_memory: bool = False,
    persistent_workers: bool = False,
    collate_fn: Optional[Any] = None,
    **dataset_kwargs: Any,
) -> torch.utils.data.DataLoader:
    dataset = HumotoSequenceDataset(
        data_root=data_root,
        sequence_paths=sequence_paths,
        **dataset_kwargs,
    )
    if collate_fn is None:
        collate_fn = humoto_collate
    if persistent_workers and num_workers <= 0:
        persistent_workers = False
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
        collate_fn=collate_fn,
    )


def _summarize_sequence(data: Dict[str, Any]) -> str:
    name = data.get('sequence_name', 'unknown')
    num_frames = data.get('num_frames')
    if num_frames is None and 'armature' in data:
        num_frames = len(data['armature'])
    obj_names = list(data.get('objects', {}).keys())
    has_text = data.get('text') is not None
    return f"{name} frames={num_frames} objects={len(obj_names)} text={'yes' if has_text else 'no'}"


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description='Explore HUMOTO sequences with a PyTorch DataLoader.')
    parser.add_argument('data_root', nargs='?', default=None, help='Root directory of HUMOTO sequences.')
    parser.add_argument(
        '--sequence-paths',
        nargs='*',
        default=None,
        help='Optional explicit sequence directories (absolute or relative to data_root).',
    )
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--num-workers', type=int, default=0)
    parser.add_argument('--shuffle', action='store_true', default=False)
    parser.add_argument('--limit', type=int, default=1, help='Number of batches to show (<=0 for all).')
    parser.add_argument('--no-text', action='store_true', help='Disable loading text metadata.')
    parser.add_argument('--y-up', action='store_true', help='Convert loaded object poses from Z-up to Y-up.')
    parser.add_argument('--object-model', action='store_true', help='Load object models (mesh/pc).')
    parser.add_argument('--object-model-path', default=HUMOTO_OBJECT_DIR)
    parser.add_argument(
        '--object-modality',
        nargs='*',
        default=None,
        help='Object modalities to load (e.g., mesh pc).',
    )
    parser.add_argument('--no-pose-params', action='store_true', help='Disable pose parameter extraction.')
    parser.add_argument(
        '--bone-names',
        type=str,
        default=None,
        help='Comma-separated list of bone names to extract.',
    )
    parser.add_argument('--cache', action='store_true', help='Cache loaded sequences in memory.')
    parser.add_argument('--pin-memory', action='store_true', default=False)
    parser.add_argument('--persistent-workers', action='store_true', default=False)
    parser.add_argument('--show-keys', action='store_true', default=False)

    args = parser.parse_args()

    bone_names = None
    if args.bone_names:
        bone_names = [b.strip() for b in args.bone_names.split(',') if b.strip()]

    data_loader = create_humoto_dataloader(
        data_root=args.data_root,
        sequence_paths=args.sequence_paths,
        batch_size=args.batch_size,
        shuffle=args.shuffle,
        num_workers=args.num_workers,
        pin_memory=args.pin_memory,
        persistent_workers=args.persistent_workers,
        include_text=not args.no_text,
        y_up=args.y_up,
        object_model=args.object_model,
        object_model_path=args.object_model_path,
        object_modality=args.object_modality,
        pose_params=not args.no_pose_params,
        bone_names=bone_names,
        cache=args.cache,
    )

    if len(data_loader.dataset) == 0:
        print('No sequences found.')
        return

    for batch_idx, batch in enumerate(data_loader):
        print(f"batch {batch_idx} size {len(batch)}")
        for item in batch:
            # print(item['armature_pose_params'].keys())
            print(f"- {_summarize_sequence(item)}")
            if args.show_keys:
                print(f"  keys: {sorted(item.keys())}")
        if args.limit > 0 and (batch_idx + 1) >= args.limit:
            break


if __name__ == '__main__':
    main()
