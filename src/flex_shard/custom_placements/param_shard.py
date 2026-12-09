# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, TYPE_CHECKING

import torch
import torch.distributed as dist
import torch.distributed.functional_collectives as funcol
from typing_extensions import override

from ..flex_shard.placement_contract import (
    Placement,
    PlacementPreparedReduceGrad,
    PlacementPreparedUnshard,
    PlacementReduceGradResult,
    PlacementUnshardResult,
)
from ..flex_shard.utils import _record_comm_if_eager, is_graph_tracing
from .shard import Shard
from .utils import (
    _gradient_reduce_scatter_op,
    reduce_grads_on_one_rank,
    reduce_scatter_grads,
)

if TYPE_CHECKING:
    import torch.nn as nn
    from torch.distributed.device_mesh import DeviceMesh

    from ..flex_shard.bucket_storage import ParamInfo, PlacementFn
    from ..flex_shard.placement_contract import GradientReduction


class _Works:
    """The works of a bucket's per-parameter collectives, waited on as one."""

    def __init__(self, works: list[dist.Work]) -> None:
        self._works = works

    def wait(self) -> bool:
        for work in self._works:
            work.wait()
        return True


class ParamShard(Shard):
    """``Shard(0)`` with per-parameter storage and per-parameter collectives.

    Each rank keeps its dim-0 chunk of a parameter as its own tensor
    (``Placement.uses_param_storage``) instead of a view of a bucket byte
    buffer, and each parameter is all-gathered and reduce-scattered on its own
    along dim 0. Nothing is packed into or unpacked from a bucket buffer, so a
    parameter keeps its shape and layout through every collective. Under graph
    capture each collective reads the local shard (or gradient) and its result
    is the full parameter (or gradient shard), with no in-place copies. Values
    and gradients match ``Shard(0)``.

    Requires dim 0 of every parameter to split evenly over the mesh.
    """

    uses_param_storage = True
    # Eager unshards gather straight into the persistent full parameters.
    refills_persistent_buffers_in_finish = False

    @dataclass
    class _UnshardState:
        infos: list[ParamInfo]
        world_size: int
        pg: Any
        debug_fqn: str | None
        # Set by an eager run: the full params it gathered into.
        full_params: list[torch.Tensor] = field(default_factory=list)

    @dataclass(frozen=True)
    class _ReduceGradState:
        infos: list[ParamInfo]
        world_size: int
        pg: Any
        debug_fqn: str | None

    def __init__(self) -> None:
        super().__init__(dim=0)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, ParamShard)

    def __hash__(self) -> int:
        return hash(type(self))

    def __repr__(self) -> str:
        return "ParamShard()"

    @override
    def _check_shardable(self, fqn: str, shape: torch.Size, world_size: int) -> None:
        super()._check_shardable(fqn, shape, world_size)
        if shape[0] % world_size != 0:
            raise NotImplementedError(
                f"{self!r} requires dim 0 of parameter {fqn!r} with shape "
                f"{tuple(shape)} to split evenly over {world_size} ranks."
            )

    # Unshard

    @override
    def prepare_unshard_bucket(
        self,
        tensors: list[torch.Tensor],
        infos: list[ParamInfo],
        mesh: DeviceMesh,
        debug_fqn: str | None,
    ) -> PlacementPreparedUnshard:
        """Cast each local shard to its unsharded dtype, if it differs."""
        send_bufs = [
            local.to(info.unsharded_dtype)
            for local, info in zip(tensors, infos, strict=True)
        ]
        return PlacementPreparedUnshard(
            placement=self,
            buffers=send_bufs,
            placement_state=ParamShard._UnshardState(
                infos=infos,
                world_size=mesh.size(),
                pg=mesh.get_group(),
                debug_fqn=debug_fqn,
            ),
        )

    @override
    def run_prepared_unshard(
        self, prepared: PlacementPreparedUnshard, *, async_op: bool = False
    ) -> dist.Work | None:
        """All-gather each parameter straight into its full parameter (a
        refill's persistent buffer, or a new one)."""
        state = prepared.placement_state
        if is_graph_tracing():
            # Finish gathers with functional collectives.
            return None
        state.full_params = prepared.persistent_buffers or [
            torch.empty(info.global_shape, dtype=buf.dtype, device=buf.device)
            for info, buf in zip(state.infos, prepared.buffers, strict=True)
        ]
        if state.world_size == 1:
            for full, buf in zip(state.full_params, prepared.buffers, strict=True):
                full.copy_(buf)
            return None
        works = []
        with _record_comm_if_eager("FlexShard::all_gather", state.debug_fqn):
            for full, buf in zip(state.full_params, prepared.buffers, strict=True):
                work = dist.all_gather_into_tensor(
                    full, buf, group=state.pg, async_op=async_op
                )
                if work is not None:
                    works.append(work)
        return _Works(works) if async_op else None

    @override
    def finish_prepared_unshard(
        self, prepared: PlacementPreparedUnshard
    ) -> PlacementUnshardResult:
        """Return the full parameters."""
        state = prepared.placement_state
        if is_graph_tracing():
            return PlacementUnshardResult(
                full_params=[
                    funcol.all_gather_single(buf, 0, state.pg)
                    if state.world_size > 1
                    else buf
                    for buf in prepared.buffers
                ]
            )
        # A refill wrote into the persistent buffers it was given, which the
        # caller already holds as the full params.
        refill = prepared.persistent_buffers is not None
        return PlacementUnshardResult(
            full_params=[] if refill else state.full_params,
            persistent_buffers=state.full_params if prepared.persistent else [],
        )

    # Gradient reduction

    @override
    def prepare_reduce_grad(
        self,
        tensors: list[torch.Tensor],
        infos: list[ParamInfo],
        mesh: DeviceMesh,
        debug_fqn: str | None,
    ) -> PlacementPreparedReduceGrad:
        """Cast each full gradient to the reduce dtype, if it differs."""
        send_bufs = [
            grad.to(info.grad_reduce_dtype).contiguous()
            for grad, info in zip(tensors, infos, strict=True)
        ]
        return PlacementPreparedReduceGrad(
            placement=self,
            buffers=send_bufs,
            placement_state=ParamShard._ReduceGradState(
                infos=infos,
                world_size=mesh.size(),
                pg=mesh.get_group(),
                debug_fqn=debug_fqn,
            ),
        )

    @override
    def reduce_prepared_grad(
        self,
        prepared: PlacementPreparedReduceGrad,
        reduction: GradientReduction,
    ) -> PlacementReduceGradResult:
        """Reduce-scatter each gradient on its own, along dim 0."""
        state = prepared.placement_state
        if state.world_size == 1:
            # The buffers may be the gradients themselves; reduce copies.
            grads = [buf.clone() for buf in prepared.buffers]
            for grad in grads:
                reduce_grads_on_one_rank(grad, reduction)
            return PlacementReduceGradResult(grads)
        if is_graph_tracing():
            return PlacementReduceGradResult(
                _traced_reduce_scatter(prepared.buffers, state, reduction)
            )
        sharded_grads = []
        with _record_comm_if_eager("FlexShard::post_backward_reduce", state.debug_fqn):
            for buf, info in zip(prepared.buffers, state.infos, strict=True):
                sharded_grad = buf.new_empty(info.local_shape)
                reduce_scatter_grads(sharded_grad, buf, reduction, state.pg)
                sharded_grads.append(sharded_grad)
        return PlacementReduceGradResult(sharded_grads)


def _traced_reduce_scatter(
    grads: list[torch.Tensor],
    state: ParamShard._ReduceGradState,
    reduction: GradientReduction,
) -> list[torch.Tensor]:
    """Reduce-scatter each gradient with a functional collective whose result
    is its gradient shard, so graph passes see each reduction feed a gradient
    output directly. Gradients keep their shape (a flattened reduce-scatter may
    lower to an all-reduce plus slice)."""
    reduce_op, pre_factor, post_factor = _gradient_reduce_scatter_op(
        reduction, state.world_size, grads[0].dtype
    )
    if reduce_op not in (dist.ReduceOp.SUM, dist.ReduceOp.AVG):
        raise NotImplementedError(
            "ParamShard graph capture supports SUM and AVG reductions only."
        )
    op = "sum" if reduce_op == dist.ReduceOp.SUM else "avg"
    # Fold any post-division into the input: an op after the collective would
    # separate it from the gradient output.
    factor = (pre_factor or 1.0) * (post_factor or 1.0)
    return [
        funcol.reduce_scatter_single(
            grad / factor if factor != 1.0 else grad, op, 0, state.pg
        )
        for grad in grads
    ]


def make_param_shard_placement_fn() -> PlacementFn:
    """Return a placement function assigning ``ParamShard()`` to every parameter."""

    def placement_fn(
        named_params: list[tuple[str, nn.Parameter]],
        mesh: DeviceMesh,
    ) -> dict[str, tuple[Placement, ...]]:
        del mesh
        return {fqn: (ParamShard(),) for fqn, _ in named_params}

    return placement_fn


__all__ = ["make_param_shard_placement_fn", "ParamShard"]
