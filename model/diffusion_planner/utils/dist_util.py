"""
Helpers for distributed training.
"""

import os
import socket

import torch as th
import torch.distributed as dist

# Change this to reflect your cluster layout.
# The GPU for a given rank is (rank % GPUS_PER_NODE).
GPUS_PER_NODE = 8

SETUP_RETRY_COUNT = 3

used_device = 0


def setup_dist(device=0):
    """
    Setup a distributed process group.

    When launched via ``torchrun``, the environment variables RANK, WORLD_SIZE,
    LOCAL_RANK, MASTER_ADDR, and MASTER_PORT are already set.  We detect this
    case and initialise NCCL with init_method="env://".

    When launched normally (single process), this is a no-op.
    """
    global used_device
    if dist.is_initialized():
        return

    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        # torchrun / torch.distributed.launch path
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        used_device = local_rank
        th.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", init_method="env://")
    else:
        # Single-GPU / single-process path — just record the device
        used_device = device


def dev():
    """
    Get the device to use for torch.distributed.
    """
    global used_device
    if th.cuda.is_available() and used_device >= 0:
        return th.device(f"cuda:{used_device}")
    return th.device("cpu")


def load_state_dict(path, **kwargs):
    """
    Load a PyTorch file without redundant fetches across MPI ranks.
    """
    return th.load(path, **kwargs)


def sync_params(params):
    """
    Synchronize a sequence of Tensors across ranks from rank 0.
    """
    for p in params:
        with th.no_grad():
            dist.broadcast(p, 0)


def _find_free_port():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.bind(("", 0))
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        return s.getsockname()[1]
    finally:
        s.close()
