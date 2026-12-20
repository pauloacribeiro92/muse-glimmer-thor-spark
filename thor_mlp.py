"""Size-based MLP dispatch for the single-GPU Muse 1.5 NVFP4 server."""

import os

import torch
from vllm import _custom_ops as ops
from vllm.model_executor.layers.quantization.utils.marlin_utils_fp4 import (
    apply_fp4_marlin_linear,
)
from vllm.model_executor.layers.quantization.utils.nvfp4_utils import swizzle_blockscale

MARLIN_MAX_ROWS = int(os.getenv("MUSE_MARLIN_MAX_ROWS", "64"))
if MARLIN_MAX_ROWS not in (32, 64, 128, 256, 512):
    raise ValueError("Choose a profiled Marlin limit between 32 and 512 rows")


def retain_prefill_weights(layer: torch.nn.Module) -> None:
    # W4A16 layers, including the assistant, have no activation calibration.
    if not hasattr(layer, "input_global_scale_inv"):
        return
    n = layer.output_size_per_partition
    k = layer.input_size_per_partition
    if (n, k) not in {(39936, 6656), (6656, 19968)}:
        raise ValueError(f"Unexpected Muse W4A4 projection {n} x {k}")
    if layer.weight.shape != (n, k // 2) or not hasattr(layer, "alpha"):
        raise ValueError("Expected single-GPU ModelOpt weights with calibrated scales")
    # Marlin's repacker can overwrite the old parameter storage in place.
    layer.register_buffer(
        "thor_packed", layer.weight.detach().clone(), persistent=False
    )
    layer.register_buffer(
        "thor_scales",
        swizzle_blockscale(layer.weight_scale.detach()).clone(),
        persistent=False,
    )


# Keep dispatch inside one op so Dynamo does not specialize a dynamic graph
# at the threshold. Captured decode graphs always have 16 or 32 rows.
@torch.library.custom_op("thor_muse::mlp", mutates_args=())
def project(
    x: torch.Tensor,
    marlin_w: torch.Tensor,
    marlin_s: torch.Tensor,
    marlin_g: torch.Tensor,
    packed: torch.Tensor,
    scales: torch.Tensor,
    inv: torch.Tensor,
    alpha: torch.Tensor,
) -> torch.Tensor:
    n, k = packed.shape[0], packed.shape[1] * 2
    flat = x.reshape(-1, k)
    if flat.shape[0] <= MARLIN_MAX_ROWS:
        return apply_fp4_marlin_linear(x, marlin_w, marlin_s, marlin_g, None, n, k)
    q, sf = ops.scaled_fp4_quant(flat, inv, is_sf_swizzled_layout=True, padded_n=k)
    out = ops.cutlass_scaled_fp4_mm(q, packed, sf, scales, alpha, x.dtype)
    return out.view(*x.shape[:-1], n)


@project.register_fake
def fake_project(x, marlin_w, marlin_s, marlin_g, packed, scales, inv, alpha):
    return x.new_empty((*x.shape[:-1], packed.shape[0]))
