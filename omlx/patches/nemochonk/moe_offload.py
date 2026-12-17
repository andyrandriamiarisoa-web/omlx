# SPDX-License-Identifier: Apache-2.0
"""MoE expert offload for NemoChonk (Mistral 5) LatentMoE layers.

NemoChonk uses ``SwitchSquaredReluMLP`` with two ``QuantizedSwitchLinear``
projections (``w1`` and ``w2``, natively MXFP4). Like the Inkling 2 adapter,
this wraps each MoE layer's ``switch_mlp`` in a shared ``SlotCache`` whose
slots live inside ``w1``/``w2`` and streams missing experts directly from the
checkpoint safetensors via ``CheckpointExpertStore``.

Over-capacity prefills run expert-major chunks of at most ``capacity`` unique
experts, evaluating each chunk before overwriting slots, and scatter outputs
back into the exact original ``(*batch_dims, K, D_latent)`` layout.
"""

from __future__ import annotations

import logging
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from ...scheduler import _sync_and_clear_cache
from ..moe_expert_offload import (
    CheckpointExpertStore,
    _GLUStoreView,
    _is_quantized_switch_linear,
    _minimum_experts,
)
from ..moe_slot_cache import SlotCache

logger = logging.getLogger(__name__)

_PROJS = ("w1", "w2")


class OffloadedSwitchSquaredReluMLP(nn.Module):
    """``SwitchSquaredReluMLP`` backed by a ``SlotCache`` of resident experts."""

    def __init__(self, mlp, capacity: int, view: _GLUStoreView):
        super().__init__()
        self.cache = SlotCache(mlp, capacity, view, projs=_PROJS)

    def __call__(self, x: mx.array, indices: mx.array) -> mx.array:
        c = self.cache
        if c.warm:
            return c.glu(x, mx.take(c.map, indices))

        ids = None
        fits = indices.size <= c.capacity
        if not fits:
            ids = indices.reshape(-1).tolist()
            fits = len(set(ids)) <= c.capacity
        if fits:
            if ids is None:
                c.ensure(indices)
            else:
                c.ensure_ids(ids)
            return c.glu(x, mx.take(c.map, indices))

        orig_shape = indices.shape
        k = orig_shape[-1]
        x_flat = x.reshape(-1, x.shape[-1])
        ids_np = np.asarray(ids, dtype=np.int64)
        resident = np.zeros(c.n_experts, dtype=bool)
        if c.slot_of:
            resident[list(c.slot_of)] = True
        order = np.argsort(ids_np + c.n_experts * ~resident[ids_np], kind="stable")
        sorted_ids = ids_np[order]
        run_starts = np.concatenate(([0], np.flatnonzero(np.diff(sorted_ids)) + 1))
        cuts = run_starts[:: c.capacity].tolist() + [len(ids)]
        outs = []
        for start, end in zip(cuts[:-1], cuts[1:]):
            chunk = sorted_ids[start:end]
            c.ensure_ids(np.unique(chunk).tolist())
            slots = mx.take(c.map, mx.array(chunk, dtype=mx.int32))
            xe = mx.take(x_flat, mx.array(order[start:end] // k, dtype=mx.int32), axis=0)
            o = c.glu(xe, slots[:, None])[:, 0]
            mx.eval(o)
            outs.append(o)
        inverse = mx.array(np.argsort(order, kind="stable"), dtype=mx.int32)
        return mx.take(mx.concatenate(outs, axis=0), inverse, axis=0).reshape(
            *orig_shape, -1
        )


def _is_offloadable_switch_mlp(mlp) -> bool:
    for proj in _PROJS:
        lin = getattr(mlp, proj, None)
        if lin is None or not _is_quantized_switch_linear(lin):
            return False
        if "bias" in lin:
            return False
    return True


def _wrap_target(
    parent,
    checkpoint_path: str,
    store: CheckpointExpertStore,
    resident_fraction: float,
    minimum: int,
) -> tuple[bool, int, int]:
    mlp = getattr(parent, "switch_mlp", None)
    if mlp is None or isinstance(mlp, OffloadedSwitchSquaredReluMLP):
        return False, 0, 0
    if not _is_offloadable_switch_mlp(mlp):
        logger.info("nemochonk moe offload: skipping %s (not quantized)", checkpoint_path)
        return False, 0, 0
    view = _GLUStoreView(store, checkpoint_path)
    if not all(view.has(proj, "weight") and view.has(proj, "scales") for proj in _PROJS):
        logger.info(
            "nemochonk moe offload: skipping %s (missing checkpoint tensors)",
            checkpoint_path,
        )
        return False, 0, 0

    n_experts = mlp.w1["weight"].shape[0]
    capacity = min(n_experts, max(minimum, round(n_experts * resident_fraction)))
    layer_bytes = sum(a.nbytes for _, a in nn.utils.tree_flatten(mlp.parameters()))
    resident_bytes = layer_bytes * capacity // n_experts
    parent.switch_mlp = OffloadedSwitchSquaredReluMLP(mlp, capacity, view)
    _sync_and_clear_cache()
    return True, layer_bytes, resident_bytes


def apply_nemochonk_moe_expert_offload(
    model,
    model_dir: Path,
    resident_fraction: float = 0.25,
    *,
    mtp_resident: bool = False,
) -> int:
    """Wrap NemoChonk's routed ``SwitchSquaredReluMLP`` layers with ``SlotCache``."""
    inner = getattr(model, "model", None)
    layers = getattr(inner, "layers", None)
    if not layers:
        return 0
    store = CheckpointExpertStore(model_dir)
    if not store:
        return 0
    minimum = _minimum_experts(model_dir)
    wrapped = 0
    total_bytes = resident_bytes = 0

    for idx, layer in enumerate(layers):
        if not getattr(layer, "has_moe", False):
            continue
        ok, lb, rb = _wrap_target(
            layer.mlp,
            f"model.layers.{idx}.mlp.switch_mlp",
            store,
            resident_fraction,
            minimum,
        )
        if ok:
            wrapped += 1
            total_bytes += lb
            resident_bytes += rb

    mtp = getattr(model, "mtp", None)
    if mtp is not None and getattr(getattr(mtp, "layer", None), "mlp", None) is not None:
        if mtp_resident:
            logger.info("nemochonk moe offload: keeping MTP head resident: mtp.layer.mlp.switch_mlp")
        else:
            ok, lb, rb = _wrap_target(
                mtp.layer.mlp,
                "mtp.layer.mlp.switch_mlp",
                store,
                resident_fraction,
                minimum,
            )
            if ok:
                wrapped += 1
                total_bytes += lb
                resident_bytes += rb

    if wrapped:
        logger.info(
            "nemochonk moe expert offload: wrapped %d layers at %.1f%% residency "
            "(expert tables: %.2f GB total, %.2f GB resident)",
            wrapped,
            100 * resident_fraction,
            total_bytes / 1e9,
            resident_bytes / 1e9,
        )
    return wrapped


__all__ = [
    "OffloadedSwitchSquaredReluMLP",
    "apply_nemochonk_moe_expert_offload",
]
