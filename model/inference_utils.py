import math
import torch
from copy import deepcopy
from typing import Callable, Optional

from model.diffusion_planner.utils import dist_util


def auto_regressive_sampler(
    args,
    model,
    required_frames,
    sample_fn,
    shape,
    model_kwargs,
    seed=None,
    post_step_fn: Optional[Callable] = None,
) -> tuple[torch.Tensor, dict]:
    """
    Autoregressive sampling loop.

    Runs ceil((required_frames - context_len) / pred_len) diffusion passes,
    each conditioned on the last context_len frames of the previous pass.

    post_step_fn: optional callback after each AR step.
        Signature: (ar_step: int, sample: Tensor, cur_prefix: Tensor, model_kwargs: dict) -> dict
        Returns updated model_kwargs (e.g. to advance obj_x0 / root_x0 for the next window).
    """
    import inspect

    assert shape[-1] == required_frames
    generator = torch.Generator().manual_seed(seed) if seed is not None else None

    assert args.autoregressive_include_prefix, "Non-prefix AR not supported"
    context_len = args.train.context_len
    pred_len = args.train.pred_len

    n_new_frames = required_frames - context_len
    n_iterations = math.ceil(n_new_frames / pred_len)

    cur_prefix = deepcopy(model_kwargs["y"]["prefix"])
    assert cur_prefix.shape[3] == context_len

    samples_buf_lst = [cur_prefix]

    ar_shape = list(deepcopy(shape))
    ar_shape[-1] = pred_len

    # Inspect sample_fn once to avoid repeated introspection per step
    _sig = inspect.signature(sample_fn).parameters
    _supports_enable_grad = "enable_grad" in _sig
    _supports_return_with_prefix = "return_with_prefix" in _sig

    print(f"AR iterations: {n_iterations} (required: {required_frames}, pred_len: {pred_len})")

    for ar_step in range(n_iterations):
        cur_model_kwargs = deepcopy(model_kwargs)
        cur_model_kwargs["y"]["prefix"] = cur_prefix

        z = torch.randn(ar_shape, generator=generator).to(dist_util.dev())

        kwargs = dict(
            shape=ar_shape,
            noise=z,
            clip_denoised=False,
            model_kwargs=cur_model_kwargs,
            skip_timesteps=0,
            progress=False,
        )
        if _supports_enable_grad:
            kwargs["enable_grad"] = False
        if _supports_return_with_prefix:
            kwargs["return_with_prefix"] = False
        sample = sample_fn(model, **kwargs)

        assert sample.shape[3] == pred_len
        sample = sample.clone().detach()
        samples_buf_lst.append(sample)
        cur_prefix = sample[..., -context_len:].clone().detach()

        if post_step_fn is not None:
            model_kwargs = post_step_fn(ar_step, sample, cur_prefix, model_kwargs)

    full_batch = torch.cat(samples_buf_lst, dim=-1)[..., :required_frames].clone().detach()
    assert full_batch.shape[-1] == required_frames
    return full_batch, {}
