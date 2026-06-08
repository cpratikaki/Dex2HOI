import torch
import torch_geometric


def _move_to_device(val, device):
    if torch.is_tensor(val) or isinstance(val, torch_geometric.data.Data):
        return val.to(device)
    if isinstance(val, dict):
        return {k: _move_to_device(v, device) for k, v in val.items()}
    if isinstance(val, list):
        return [_move_to_device(v, device) for v in val]
    if isinstance(val, tuple):
        return tuple(_move_to_device(v, device) for v in val)
    return val


def model_kwargs_to_device(model_kwargs, device):
    model_kwargs["y"] = {
        key: _move_to_device(val, device) for key, val in model_kwargs["y"].items()
    }
