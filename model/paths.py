import os

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

GRAB_DATA_PATH = os.environ.get(
    "GRAB_DATA_PATH",
    os.path.join(PROJECT_ROOT, "data", "datasets", "GRAB", "grab_extracted", "grab"),
)
MANO_SMPLX_VERTEX_IDS_PATH = os.environ.get(
    "MANO_SMPLX_VERTEX_IDS_PATH",
    os.path.join(PROJECT_ROOT, "data", "MANO_SMPLX_vertex_ids.pkl"),
)
SMPL_MODELS_DATA = os.environ.get(
    "SMPL_MODELS_DATA",
    os.path.join(PROJECT_ROOT, "data", "datasets", "smpl_models"),
)
HUMANML3D_DATASET_PATH = os.environ.get(
    "HUMANML3D_DATASET_PATH",
    os.path.join(PROJECT_ROOT, "data", "datasets", "HumanML3D"),
)
