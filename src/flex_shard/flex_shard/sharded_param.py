# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import weakref
from typing import TYPE_CHECKING

import torch
from torch.utils.weak import WeakIdKeyDictionary

if TYPE_CHECKING:
    from torch.distributed.device_mesh import DeviceMesh

    from .bucket_storage import ShardedBucketStorage
    from .placement_contract import GlobalLayout, Placement


# Hidden attribute names for FlexShard metadata on local parameter tensors.
_PLACEMENTS_ATTR = "_placements"
_GLOBAL_SHAPE_ATTR = "_global_shape"
_GLOBAL_STRIDE_ATTR = "_global_stride"
_MESH_ATTR = "_mesh"
_OUTER_LAYOUT_ATTR = "_outer_layout"

# Each local shard's and unsharded param's bucket storage, for
# get_bucket_storage. Kept off the tensors, which pickle, and weak both ways:
# an entry goes with its param, and doesn't keep a replaced storage alive.
_BUCKET_STORAGES: WeakIdKeyDictionary = WeakIdKeyDictionary()


def get_placements(tensor: torch.Tensor) -> tuple[Placement, ...] | None:
    """Get FlexShard placements from a tensor, or None if not annotated."""
    return getattr(tensor, _PLACEMENTS_ATTR, None)


def get_global_shape(tensor: torch.Tensor) -> torch.Size | None:
    """Get the global unsharded shape from a tensor, or None if not annotated."""
    return getattr(tensor, _GLOBAL_SHAPE_ATTR, None)


def get_mesh(tensor: torch.Tensor) -> DeviceMesh | None:
    """Get the mesh of the bucket holding a tensor, or None if not annotated."""
    return getattr(tensor, _MESH_ATTR, None)


def get_outer_layout(tensor: torch.Tensor) -> GlobalLayout | None:
    """Return the outer (e.g. TP/EP) layout a FlexShard parameter declared
    before ``flex_shard()``, or ``None``.

    The layout places the parameter's ``get_global_shape`` tensor in the full
    parameter.
    """
    return getattr(tensor, _OUTER_LAYOUT_ATTR, None)


def get_bucket_storage(tensor: torch.Tensor) -> ShardedBucketStorage | None:
    """Return the bucket storage holding a FlexShard parameter, or ``None``.

    ``tensor`` is a local shard or, while its bucket is unsharded, the
    unsharded param that replaces it on its module, so a module's parameter
    finds its bucket either way, e.g. ``get_bucket_storage(lm_head.weight)``.
    Unlike ``FlexShardModule.bucket_storage_of``, it doesn't need the module
    ``flex_shard()`` sharded. The storage takes per-bucket calls, like the
    ``fully_shard`` group of an FSDP2 module. Eager only: a traced forward's
    unsharded params aren't recorded.
    """
    ref = _BUCKET_STORAGES.get(tensor)
    if ref is None:
        return None
    bucket_storage = ref()
    if bucket_storage is None:
        raise ValueError(
            "FlexShard: the bucket storage of this parameter no longer exists, "
            "e.g. relayout_bucket replaced it. Look up the module's current "
            "parameter instead."
        )
    return bucket_storage


def is_flex_shard_param(tensor: torch.Tensor) -> bool:
    """Return whether a tensor represents a FlexShard-managed parameter."""
    return hasattr(tensor, _PLACEMENTS_ATTR)


def set_sharding_info(
    tensor: torch.Tensor,
    placements: tuple[Placement, ...],
    global_shape: torch.Size,
    global_stride: tuple[int, ...],
    mesh: DeviceMesh,
    outer_layout: GlobalLayout | None = None,
) -> None:
    """Annotate a local parameter tensor with its global FlexShard metadata."""
    setattr(tensor, _PLACEMENTS_ATTR, placements)
    setattr(tensor, _GLOBAL_SHAPE_ATTR, global_shape)
    setattr(tensor, _GLOBAL_STRIDE_ATTR, global_stride)
    setattr(tensor, _MESH_ATTR, mesh)
    setattr(tensor, _OUTER_LAYOUT_ATTR, outer_layout)


def set_bucket_storage(
    tensor: torch.Tensor, bucket_storage: ShardedBucketStorage
) -> None:
    """Record the bucket storage holding a local shard or unsharded param."""
    _BUCKET_STORAGES[tensor] = weakref.ref(bucket_storage)


__all__ = [
    "get_bucket_storage",
    "get_global_shape",
    "get_mesh",
    "get_outer_layout",
    "get_placements",
    "is_flex_shard_param",
    "set_bucket_storage",
    "set_sharding_info",
]
