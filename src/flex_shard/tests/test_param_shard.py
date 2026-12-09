# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""``ParamShard`` buckets against ``Shard`` buckets, bit for bit.

``ParamShard()`` stores each parameter's local shard as its own tensor, with
no bucket byte buffer, and gathers and reduces each parameter with its own
collective along dim 0. It must train exactly as ``Shard(0)`` does. Runs on
CPU with gloo, so it needs no accelerator.
"""

import copy
import itertools
from datetime import timedelta

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.device_mesh import init_device_mesh
from torch.testing._internal.common_distributed import MultiProcessTestCase
from torch.testing._internal.common_utils import run_tests

from .. import BucketSpec, flex_shard
from ..custom_placements.param_shard import ParamShard
from ..custom_placements.shard import Shard

_WORLD_SIZE = 4
# Every dim 0 divides by the world size: ParamShard splits evenly only.
_VOCAB = 16
_DIM = 8
_HIDDEN = 12
_BATCH = 6
_STEPS = 3


class _StackedLinear(nn.Module):
    """Projections stacked as torchtitan stores them: weight ``[N, F, D]`` and
    bias ``[N, F]``."""

    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(_WORLD_SIZE, _HIDDEN, _DIM))
        self.bias = nn.Parameter(torch.randn(_WORLD_SIZE, _HIDDEN))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (torch.einsum("bd,nfd->bnf", x, self.weight) + self.bias).sum(1)


class _Block(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.randn(_DIM))
        self.stacked = _StackedLinear()
        self.proj = nn.Linear(_HIDDEN, _DIM)
        # Frozen and unused: no grad, so no reduction either way.
        self.unused = nn.Linear(_DIM, 4)
        self.unused.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # scale is used twice, so its grad accumulates two uses in a backward.
        return x + self.proj(torch.relu(self.stacked(x * self.scale))) * self.scale


class _Decoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.tok_embeddings = nn.Embedding(_VOCAB, _DIM)
        self.layers = nn.ModuleList(_Block() for _ in range(2))
        self.norm = nn.LayerNorm(_DIM)
        self.lm_head = nn.Linear(_DIM, _VOCAB, bias=False)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        h = self.tok_embeddings(tokens)
        for layer in self.layers:
            h = layer(h)
        return self.lm_head(self.norm(h))


def _placement_fn(placement_cls: type):
    def placement_fn(named_params, mesh):
        del mesh
        placement = ParamShard() if placement_cls is ParamShard else Shard(0)
        return {fqn: (placement,) for fqn, _ in named_params}

    return placement_fn


def _apply(
    model: _Decoder,
    mesh,
    placement_cls: type,
    reshard_after_forward: bool,
    use_side_streams: bool = True,
) -> None:
    def bucket(patterns: list[str]) -> BucketSpec:
        return BucketSpec(
            patterns,
            placement_fn=_placement_fn(placement_cls),
            mesh=mesh,
            reshard_after_forward=reshard_after_forward,
        )

    flex_shard(
        model,
        buckets=[
            bucket(["tok_embeddings"]),
            *(bucket([f"layers.{i}"]) for i in range(len(model.layers))),
            bucket(["norm", "lm_head"]),
        ],
    )
    model.set_use_side_streams(use_side_streams)


def _train(
    model: _Decoder,
    *,
    rank: int,
    microbatches: int,
    no_sync: bool,
) -> list[dict[str, object]]:
    optim = torch.optim.AdamW(model.parameters(), lr=1e-2, foreach=True)
    history: list[dict[str, object]] = []
    for step in range(_STEPS):
        losses = []
        for microbatch in range(microbatches):
            if no_sync:
                is_last = microbatch == microbatches - 1
                model.set_reshard_after_backward(is_last)
                model.set_requires_gradient_sync(is_last)
            generator = torch.Generator().manual_seed(
                10_000 * step + 100 * microbatch + rank
            )
            tokens, targets = (
                torch.randint(_VOCAB, (_BATCH,), generator=generator)
                for _ in range(2)
            )
            loss = F.cross_entropy(model(tokens), targets)
            loss.backward()
            losses.append(loss.detach().clone())
        grads = {
            fqn: None if param.grad is None else param.grad.detach().clone()
            for fqn, param in model.named_parameters()
        }
        optim.step()
        optim.zero_grad()
        params = {
            fqn: param.detach().clone() for fqn, param in model.named_parameters()
        }
        history.append({"losses": losses, "grads": grads, "params": params})
    return history


class TestParamShardMatchesShard(MultiProcessTestCase):
    @property
    def world_size(self) -> int:
        # Sums of four values make the reduction order observable.
        return _WORLD_SIZE

    def setUp(self) -> None:
        super().setUp()
        self._spawn_processes()

    def _init_pg(self) -> None:
        dist.init_process_group(
            "gloo",
            init_method=f"file://{self.file_name}",
            rank=self.rank,
            world_size=self.world_size,
            timeout=timedelta(seconds=60),
        )

    def _assert_bitwise_equal(
        self, expected: torch.Tensor | None, actual: torch.Tensor | None, context: str
    ) -> None:
        if expected is None or actual is None:
            self.assertIs(expected, actual, msg=context)
            return
        self.assertEqual(expected.dtype, actual.dtype, msg=context)
        self.assertEqual(expected.shape, actual.shape, msg=context)
        self.assertTrue(torch.equal(expected, actual), msg=context)

    def _assert_same_history(self, expected_history, actual_history, context) -> None:
        for step, (expected, actual) in enumerate(
            zip(expected_history, actual_history, strict=True)
        ):
            for expected_loss, actual_loss in zip(
                expected["losses"], actual["losses"], strict=True
            ):
                self._assert_bitwise_equal(
                    expected_loss, actual_loss, f"{context} step {step} loss"
                )
            for kind in ("grads", "params"):
                self.assertEqual(list(expected[kind]), list(actual[kind]))
                for fqn in expected[kind]:
                    self._assert_bitwise_equal(
                        expected[kind][fqn],
                        actual[kind][fqn],
                        f"{context} step {step} {kind} {fqn}",
                    )

    def _assert_per_param_storage(self, model: _Decoder) -> None:
        """Each local shard is a plain tensor of its own dtype that owns its
        storage, not a view of a bucket byte buffer."""
        storages = set()
        for fqn, param in model.named_parameters():
            storage = param.untyped_storage()
            self.assertEqual(param.storage_offset(), 0, msg=fqn)
            self.assertTrue(param.is_contiguous(), msg=fqn)
            self.assertEqual(
                storage.nbytes(), param.numel() * param.element_size(), msg=fqn
            )
            self.assertNotIn(storage.data_ptr(), storages, msg=fqn)
            storages.add(storage.data_ptr())

    def test_matches_shard(self) -> None:
        self._init_pg()
        try:
            mesh = init_device_mesh("cpu", (self.world_size,))
            torch.manual_seed(0)
            reference = _Decoder()
            for reshard_after_forward, (microbatches, no_sync) in itertools.product(
                (True, False), ((1, False), (2, False), (2, True))
            ):
                context = (
                    f"reshard_after_forward={reshard_after_forward} "
                    f"microbatches={microbatches} no_sync={no_sync}"
                )
                histories = []
                # ParamShard also without side streams, as on TPU.
                for placement_cls, use_side_streams in (
                    (Shard, True),
                    (ParamShard, True),
                    (ParamShard, False),
                ):
                    model = copy.deepcopy(reference)
                    _apply(
                        model,
                        mesh,
                        placement_cls,
                        reshard_after_forward,
                        use_side_streams,
                    )
                    if placement_cls is ParamShard:
                        self._assert_per_param_storage(model)
                    histories.append(
                        _train(
                            model,
                            rank=self.rank,
                            microbatches=microbatches,
                            no_sync=no_sync,
                        )
                    )
                for history in histories[1:]:
                    self._assert_same_history(histories[0], history, context)
        finally:
            dist.destroy_process_group()


if __name__ == "__main__":
    run_tests()
