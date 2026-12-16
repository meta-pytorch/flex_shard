# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import contextlib
import copy
import dataclasses
import gc
import warnings
from unittest.mock import Mock, patch

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    checkpoint_wrapper,
)
from torch.fx.experimental.proxy_tensor import make_fx
from torch.nn.utils.stateless import _reparametrize_module
from torch.testing._internal.common_utils import run_tests, TestCase

from .. import (
    BucketSpec,
    flex_shard,
    FlexShardModule,
    is_flex_shard_param,
    MixedPrecisionPolicy,
    relayout_bucket,
)
from ..custom_placements.block_shard import (
    BucketedBlockShard,
    make_bucketed_block_placement_fn,
)
from ..custom_placements.mixed_bucket import MixedBucketPlacement
from ..custom_placements.shard import per_param_placements
from ..flex_shard import bucket_runtime
from .common import (
    alloc_grads_in_param_layout,
    flex_shard_cuda,
    reshard_all,
    flex_shard_transformer_model,
    make_transformer_model,
    single_rank_cuda_mesh,
    transformer_inputs,
)


class _TEStyleScaleFn(torch.autograd.Function):
    """Like TransformerEngine: ``module.parameters()`` are the autograd inputs,
    and backward reads ``module.weight`` instead of saving it."""

    @staticmethod
    def forward(ctx, x, module, *params):
        assert params[0] is module.weight
        ctx.save_for_backward(x)
        ctx.module = module
        ctx.param = params[0]
        return x * module.weight

    @staticmethod
    def backward(ctx, grad_output):
        (x,) = ctx.saved_tensors
        weight = ctx.module.weight
        # With one rank the local shard equals the full param, so check identity.
        assert weight is ctx.param and weight.untyped_storage().size() > 0
        return grad_output * weight, None, (grad_output * x).sum(0)


@dataclasses.dataclass
class _Output:
    value: torch.Tensor


class _TEStyleScale(nn.Module):
    def __init__(self, dim: int, dataclass_output: bool = False) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(dim))
        self.dataclass_output = dataclass_output

    def forward(self, x: torch.Tensor) -> torch.Tensor | _Output:
        out = _TEStyleScaleFn.apply(x, self, *self.parameters())
        return _Output(out) if self.dataclass_output else out


class _ViewHead(nn.Module):
    """Returns a view, and leaves one linear unused like an unrouted expert."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.used = nn.Linear(dim, dim)
        self.unused = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.used(x).view(-1)


class _PersistentParamsNet(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [_TEStyleScale(dim, dataclass_output=True)]
            + [_TEStyleScale(dim) for _ in range(2)]
        )
        self.head = _ViewHead(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.layers[0](x).value
        x = self.layers[2](self.layers[1](x))
        # The head runs in two parallel branches, and the later branch's view
        # output is modified in place.
        out = self.head(x)
        later = self.head(2 * x)
        later.mul_(2)
        return out + later


class _TwoStageBlock(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.first = nn.Linear(dim, dim)
        self.second = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.second(self.first(x))


class _SkipNet(nn.Module):
    """Three linears; ``skip`` leaves the middle one out of the forward."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.layers = nn.ModuleList(nn.Linear(dim, dim) for _ in range(3))
        self.skip = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.layers[0](x)
        if not self.skip:
            x = self.layers[1](x)
        return self.layers[2](x)


class _ChunkedHeadNet(nn.Module):
    """A layer, then a norm and an output projection; with ``skip_head``, the
    forward returns the norm's output, as torchtitan's decoder does under its
    chunked loss."""

    def __init__(self, dim: int, vocab: int) -> None:
        super().__init__()
        self.layer = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, vocab, bias=False)
        self.skip_head = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(self.layer(x))
        return h if self.skip_head else self.head(h)


def _chunked_loss_backward(
    model: _ChunkedHeadNet,
    x: torch.Tensor,
    targets: torch.Tensor,
    num_chunks: int,
    head_storage=None,
    after_chunk_backward=None,
) -> None:
    """torchtitan's ChunkedLossWrapper sequence: the head on each detached
    chunk of the hidden states with a backward per chunk, then one backward
    through the model. With ``head_storage``, the head's bucket stays
    unsharded across the chunks and reduce-scatters at the last one."""
    model.skip_head = True
    hidden = model(x)
    if head_storage is not None:
        reshard_after_forward = head_storage.reshard_after_forward
        reshard_after_backward = head_storage.reshard_after_backward
        head_storage.set_reshard_after_forward(False)
        head_storage.set_reshard_after_backward(False)
        head_storage.set_requires_gradient_sync(False)
        head_storage.unshard()
    chunks = [chunk.detach().requires_grad_() for chunk in hidden.chunk(num_chunks)]
    for idx, (chunk, target) in enumerate(
        zip(chunks, targets.chunk(num_chunks), strict=True)
    ):
        if head_storage is not None and idx == num_chunks - 1:
            head_storage.set_requires_gradient_sync(True)
        F.cross_entropy(model.head(chunk), target, reduction="sum").backward()
        if after_chunk_backward is not None:
            after_chunk_backward(idx)
    if head_storage is not None:
        head_storage.set_reshard_after_forward(reshard_after_forward)
        head_storage.set_reshard_after_backward(reshard_after_backward)
        head_storage.reshard()
    hidden.backward(torch.cat([chunk.grad for chunk in chunks]))


class _TiedChunkedHeadNet(nn.Module):
    """``_ChunkedHeadNet`` behind an embedding whose weight the head shares, as
    in torchtitan's decoders with tied weights."""

    def __init__(self, dim: int, vocab: int) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, dim)
        self.layer = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, vocab, bias=False)
        self.head.weight = self.embed.weight
        self.skip_head = False

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        h = self.norm(self.layer(self.embed(tokens)))
        return h if self.skip_head else self.head(h)


def _chunked_loss_with_overrides(
    model: nn.Module,
    x: torch.Tensor,
    targets: torch.Tensor,
    num_chunks: int,
    head=None,
    *,
    reduce_at_last_chunk: bool = False,
    after_chunk=None,
) -> None:
    """``_chunked_loss_backward`` as torchtitan's ChunkedLossWrapper runs it
    on FSDP2's overrides (pytorch/torchtitan#5946), on ``head``, the head
    module, a FlexShardModule whose calls act on its bucket as an
    FSDPModule's act on its group: the bucket stays gathered across the
    chunks, whose backwards keep the head's
    grads for the model's backward to reduce-scatter. With
    ``reduce_at_last_chunk``, the last chunk's backward reduce-scatters them,
    as FSDP2 does under torchtitan's chunked loss today. Without grad, the
    forwards run only; when the hidden states need no grad (a frozen decoder),
    the overrides end before the last chunk's backward, which finishes the
    step. Without ``head``, for an unsharded reference, the same calls run
    without overrides."""
    model.skip_head = True
    hidden = model(x)
    run_backward = torch.is_grad_enabled()
    outer_backward = hidden.requires_grad
    chunks = [
        chunk.detach().requires_grad_(outer_backward)
        for chunk in hidden.chunk(num_chunks)
    ]

    def release_head():
        head.set_partial_backward(False)
        head.set_defer_gradient_reduction(False)
        head.set_manual_reshard(False)

    if head is not None:
        head.set_manual_reshard(True)
        if run_backward:
            head.set_defer_gradient_reduction(True)
            head.set_partial_backward(True)
        head.unshard()
    for idx, (chunk, target) in enumerate(
        zip(chunks, targets.chunk(num_chunks), strict=True)
    ):
        loss = F.cross_entropy(model.head(chunk), target, reduction="sum")
        if run_backward:
            if head is not None and idx == num_chunks - 1:
                if not outer_backward:
                    release_head()
                elif reduce_at_last_chunk:
                    head.set_defer_gradient_reduction(False)
            loss.backward()
        if after_chunk is not None:
            after_chunk(idx)
    if head is not None:
        release_head()
        if not run_backward:
            head.reshard()
    if outer_backward:
        hidden.backward(torch.cat([chunk.grad for chunk in chunks]))


@contextlib.contextmanager
def _count_collectives(buckets):
    """For each bucket, mocks wrapping its ``begin_unshard`` and
    ``reduce_grads``: one all-gather and one reduce-scatter each, which a
    1-rank mesh skips."""
    with contextlib.ExitStack() as stack:
        yield [
            tuple(
                stack.enter_context(
                    patch.object(bucket, name, wraps=getattr(bucket, name))
                )
                for name in ("begin_unshard", "reduce_grads")
            )
            for bucket in buckets
        ]


class _TiedNet(nn.Module):
    """The head shares the embedding's weight, so one bucket holds both names."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.embed = nn.Linear(dim, dim, bias=False)
        self.mid = nn.Linear(dim, dim)
        self.head = nn.Linear(dim, dim, bias=False)
        self.head.weight = self.embed.weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(torch.relu(self.mid(self.embed(x))))


class _ReentrantCheckpointNet(nn.Module):
    """A block under reentrant activation checkpointing: its forward runs
    without grad, and backward recomputes it, as Megatron's recompute does."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.block = _TwoStageBlock(dim)
        self.head = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.utils.checkpoint.checkpoint(self.block, x, use_reentrant=True)
        return self.head(x)


def _bucket(patterns, mesh, reshard_after_forward, placement_fn=per_param_placements):
    return BucketSpec(
        patterns,
        placement_fn=placement_fn,
        mesh=mesh,
        reshard_after_forward=reshard_after_forward,
    )


def _buckets(model: nn.Module):
    return [
        bucket
        for context in model._flex_shard_eager_comm_contexts.values()
        for bucket in context.buckets
    ]


class TestFlexShardEagerRuntime(TestCase):
    def test_local_shard_shares_parameter_version_counter(self):
        module = nn.Linear(2, 2, bias=False)
        runtime = bucket_runtime.BucketRuntime(
            bucket_storage=Mock(),
            bucket_params=[
                bucket_runtime.BucketParam(
                    param_owner=bucket_runtime.ParamOwnerRef(module, "weight"),
                    param_info=Mock(),
                    sharded_param=module.weight,
                )
            ],
            context=Mock(),
            debug_fqn=None,
        )

        (local_shard,) = runtime._local_shards(use_autograd=False)
        original_version = local_shard._version
        with torch.no_grad():
            module.weight.add_(1)

        self.assertFalse(local_shard.requires_grad)
        self.assertEqual(local_shard._version, original_version + 1)

    def test_meta_to_empty_materializes_bucket_storage_and_runtime(self):
        with single_rank_cuda_mesh() as mesh:
            with torch.device("meta"):
                args, model = make_transformer_model()
            model.output.weight.grad_dtype = torch.bfloat16

            flex_shard_cuda(model, mesh)
            for storage in model.sharded_bucket_storages:
                self.assertEqual(storage.byte_storage.device.type, "meta")

            # The second to_empty() replaces the params the runtime captured.
            for _ in range(2):
                model.to_empty(device="cuda")
                for storage in model.sharded_bucket_storages:
                    self.assertEqual(storage.byte_storage.device.type, "cuda")
                for param in model.parameters():
                    self.assertTrue(is_flex_shard_param(param))
                    nn.init.uniform_(param, -0.1, 0.1)
                    param.grad = None
                output_weight = model.output._parameters["weight"]
                self.assertEqual(output_weight.grad_dtype, torch.bfloat16)

                loss = model(transformer_inputs(args, device="cuda")).sum()
                loss.backward()

                for param in model.parameters():
                    self.assertIsNotNone(param.grad)
                self.assertEqual(output_weight.grad.dtype, torch.bfloat16)

    def test_meta_to_empty_keeps_tied_weights_shared(self):
        # to_empty() from meta gives each slot of a shared parameter its own new
        # parameter; FlexShard re-installs one sharded parameter in every slot.
        with single_rank_cuda_mesh() as mesh:
            with torch.device("meta"):
                args, model = make_transformer_model(weight_tying=True)
            flex_shard_cuda(model, mesh)
            for _ in range(2):
                model.to_empty(device="cuda")
                self.assertIs(model.output.weight, model.tok_embeddings.weight)
                for param in model.parameters():
                    nn.init.uniform_(param, -0.1, 0.1)
                    param.grad = None
                model(transformer_inputs(args, device="cuda")).sum().backward()
                self.assertIs(model.output.weight, model.tok_embeddings.weight)
                self.assertIsNotNone(model.tok_embeddings.weight.grad)

    def test_torch_compile_tied_weights(self):
        # Under compile, _BucketUnshard's outputs swap into every slot of a
        # shared parameter, so the tied output layer reads the gathered weight.
        # The tied bucket is hooked on the root, around the per-layer buckets.
        with single_rank_cuda_mesh() as mesh:
            torch.manual_seed(0)
            args, model = make_transformer_model(
                device="cuda", n_layers=2, weight_tying=True
            )
            reference = copy.deepcopy(model)
            spec = dict(
                placement_fn=per_param_placements,
                mesh=mesh,
                reshard_after_forward=False,
            )
            flex_shard_cuda(
                model,
                mesh,
                buckets=[
                    BucketSpec(
                        [
                            "tok_embeddings.*",
                            "pos_embeddings.*",
                            "norm.*",
                            "output.*",
                        ],
                        **spec,
                    ),
                    *(
                        BucketSpec([f"layers.{idx}.*"], **spec)
                        for idx in range(args.n_layers)
                    ),
                ],
            )
            compiled_model = torch.compile(model, backend="eager", fullgraph=True)
            x = transformer_inputs(args, device="cuda")
            loss = compiled_model(x).sum()
            ref_loss = reference(x).sum()
            self.assertEqual(loss, ref_loss)
            loss.backward()
            ref_loss.backward()
            self.assertIs(model.output.weight, model.tok_embeddings.weight)
            self.assertEqual(
                model.tok_embeddings.weight.grad, reference.tok_embeddings.weight.grad
            )

    def test_module_patterns(self):
        # Patterns naming sibling modules make a bucket of their params, hooked
        # on them rather than on their parent: it unshards in the first one's
        # forward and reshards after the last one's, before the next module
        # runs. Backward re-gathers it from the last one's outputs and reduces
        # once the first one's input grads are computed; training matches an
        # unsharded reference. Patterns may not mix modules with parameters or
        # name a container without a forward.
        with single_rank_cuda_mesh() as mesh:
            torch.manual_seed(0)
            model = nn.Sequential(
                nn.Linear(8, 8), nn.ReLU(), nn.Linear(8, 8), nn.ReLU(), nn.Linear(8, 8)
            )
            reference = copy.deepcopy(model).cuda()
            for invalid, bucket_patterns, error in (
                (copy.deepcopy(model), (["0", "2.*"], ["4.*"]), "mix module FQNs"),
                (
                    nn.Sequential(nn.ModuleList([nn.Linear(8, 8)])),
                    (["0"],),
                    "no forward",
                ),
            ):
                with self.assertRaisesRegex(ValueError, error):
                    flex_shard(
                        invalid,
                        buckets=[
                            _bucket(patterns, mesh, reshard_after_forward=True)
                            for patterns in bucket_patterns
                        ],
                    )
            flex_shard(
                model,
                buckets=[
                    _bucket(["0", "2"], mesh, reshard_after_forward=True),
                    _bucket(["4"], mesh, reshard_after_forward=True),
                ],
            )
            layers, _ = _buckets(model)
            unsharded_in = {}
            for idx in (2, 4):
                model[idx].register_forward_pre_hook(
                    lambda module, args, idx=idx: unsharded_in.update(
                        {idx: layers.is_unsharded}
                    )
                )
            optim = torch.optim.SGD(model.parameters(), lr=0.1)
            ref_optim = torch.optim.SGD(reference.parameters(), lr=0.1)
            for _ in range(2):
                optim.zero_grad()
                ref_optim.zero_grad()
                x = torch.randn(4, 8, device="cuda", requires_grad=True)
                model(x * 2).sum().backward()
                reference(x * 2).sum().backward()
                self.assertEqual(unsharded_in, {2: True, 4: False})
                for param, ref_param in zip(
                    model.parameters(), reference.parameters(), strict=True
                ):
                    torch.testing.assert_close(param.grad, ref_param.grad)
                optim.step()
                ref_optim.step()

    def test_persistent_unsharded_params(self):
        for reshard_after_forward in (False, True):
            with (
                self.subTest(reshard_after_forward=reshard_after_forward),
                single_rank_cuda_mesh() as mesh,
            ):
                self._check_persistent_unsharded_params(mesh, reshard_after_forward)

    def _check_persistent_unsharded_params(self, mesh, reshard_after_forward):
        torch.manual_seed(0)
        model = _PersistentParamsNet(8)
        reference = copy.deepcopy(model).cuda()
        model.layers[0].weight.custom_tag = "kept"
        seen_weights = []
        # Registered before flex_shard(), whose pre-forward hook still runs first.
        model.layers[0].register_forward_pre_hook(
            lambda module, args: seen_weights.append(module.weight)
        )
        mixed = MixedBucketPlacement({})

        def head_placements(named_params, mesh):
            return {
                fqn: (
                    # BlockShard refills with torch.cat(out=), which bumps
                    # version counters of weights autograd saved.
                    mixed.block_shard(blocks_per_rank=(1,))
                    if fqn.endswith("weight")
                    else mixed.shard0,
                )
                for fqn, _ in named_params
            }

        flex_shard(
            model,
            buckets=[
                # One module at a dotted path, and a bucket spanning a
                # ModuleList, which has no forward of its own.
                _bucket(["layers.0.*"], mesh, reshard_after_forward),
                _bucket(
                    ["layers.1.*", "layers.2.*"],
                    mesh,
                    reshard_after_forward,
                    make_bucketed_block_placement_fn(dims=(0,), blocks_per_rank=(1,)),
                ),
                _bucket(["head.*"], mesh, reshard_after_forward, head_placements),
            ],
        )
        buckets = _buckets(model)
        for bucket, hook_module in zip(
            buckets, (model.layers[0], model, model.head), strict=True
        ):
            self.assertEqual(bucket.bucket_storage.hook_modules(), [hook_module])
        head_resharded = []

        def probe(module, args, output):
            # Runs after the head's and layers[2]'s backward, before layers[1]'s.
            if output.requires_grad:
                output.register_hook(
                    lambda grad: head_resharded.append(not buckets[2].is_unsharded)
                )

        model.layers[1].register_forward_hook(probe)

        x = torch.randn(4, 8, device="cuda")
        with torch.inference_mode():  # the first unshard runs in inference mode
            model(x)
        persistent = [param for bucket in buckets for param in bucket.unsharded_params]
        buffers = [buffer for bucket in buckets for buffer in bucket.persistent_buffers]
        optim = torch.optim.SGD(model.parameters(), lr=0.1)
        ref_optim = torch.optim.SGD(reference.parameters(), lr=0.1)
        for step in range(3):
            if step == 1:
                # Freezing a local shard after flex_shard() takes effect. The
                # frozen weight is read in backward after its bucket's other
                # grads have landed.
                model.layers[1].weight.requires_grad_(False)
                reference.layers[1].weight.requires_grad_(False)
            optim.zero_grad()
            ref_optim.zero_grad()
            loss = model(x).sum()
            self.assertTrue(
                all(
                    (buffer.untyped_storage().size() == 0) == reshard_after_forward
                    for buffer in buffers
                )
            )
            loss.backward()
            reference(x).sum().backward()
            for param, ref_param in zip(
                model.parameters(), reference.parameters(), strict=True
            ):
                # Trainable params unused in forward get zero grads, as on main.
                ref_grad = ref_param.grad
                if ref_grad is None and ref_param.requires_grad:
                    ref_grad = torch.zeros_like(ref_param)
                torch.testing.assert_close(param.grad, ref_grad)
            optim.step()
            ref_optim.step()
            # The same persistent params, their storage freed after backward.
            self.assertTrue(
                all(
                    a is b
                    for a, b in zip(
                        (p for bucket in buckets for p in bucket.unsharded_params),
                        persistent,
                        strict=True,
                    )
                )
            )
            self.assertTrue(all(b.untyped_storage().size() == 0 for b in buffers))
        self.assertEqual(head_resharded, [True] * 3)
        self.assertTrue(all(weight is persistent[0] for weight in seen_weights))
        self.assertEqual(persistent[0].custom_tag, "kept")
        with torch.inference_mode():
            torch.testing.assert_close(model(x), reference(x))
        model(x)  # a forward whose backward will not run
        reshard_all(model)
        self.assertTrue(all(b.untyped_storage().size() == 0 for b in buffers))

        # FlexShard does not recover from errors: after a backward that raises
        # partway, the next forward and reshard() raise too.
        def fail(grad):
            raise RuntimeError("injected backward failure")

        model.layers[1].register_forward_hook(
            lambda module, args, output: output.register_hook(fail) and None
        )
        with self.assertRaisesRegex(RuntimeError, "injected backward failure"):
            model(x).sum().backward()
        with self.assertRaisesRegex(RuntimeError, "a previous backward raised"):
            model(x)
        with self.assertRaisesRegex(RuntimeError, "a previous backward raised"):
            model.reshard()

    def test_reshard_after_forward_holds_one_bucket(self):
        # Each bucket is freed before the next one is re-gathered, in forward
        # and in backward, as in FSDP2.
        with single_rank_cuda_mesh() as mesh:
            model = nn.Sequential(*(nn.Linear(8, 8) for _ in range(3)))
            flex_shard(
                model,
                buckets=[
                    _bucket([f"{idx}.*"], mesh, reshard_after_forward=True)
                    for idx in range(3)
                ],
            )
            buckets = _buckets(model)
            others_unsharded = []
            finish_unshard = bucket_runtime.BucketRuntime.finish_unshard

            def counting_finish_unshard(bucket, result):
                others_unsharded.append(
                    sum(b.is_unsharded for b in buckets if b is not bucket)
                )
                return finish_unshard(bucket, result)

            with patch.object(
                bucket_runtime.BucketRuntime, "finish_unshard", counting_finish_unshard
            ):
                model(torch.randn(4, 8, device="cuda")).sum().backward()
            self.assertEqual(others_unsharded, [0] * 6)

    def test_prefetch_follows_learned_order(self):
        # BucketSpec lists the buckets in reverse execution order. From the
        # second step, prefetch follows the order learned in the first, and the
        # recompute inside backward consumes the checkpointed block's backward
        # prefetch: one unshard per bucket in forward and backward, none wasted.
        with single_rank_cuda_mesh() as mesh:
            model = nn.Sequential(
                nn.Linear(8, 8), checkpoint_wrapper(_TwoStageBlock(8))
            )
            block = "1._checkpoint_wrapped_module"
            flex_shard(
                model,
                buckets=[
                    _bucket([pattern], mesh, reshard_after_forward=True)
                    for pattern in (f"{block}.second.*", f"{block}.first.*", "0.*")
                ],
            )
            x = torch.randn(4, 8, device="cuda")
            model(x).sum().backward()
            begin_unshard = bucket_runtime.BucketRuntime.begin_unshard
            take = bucket_runtime.BucketCommContext.take_pending_unshard
            hits = []

            def counting_take(context, bucket):
                result = take(context, bucket)
                hits.append(result is not None)
                return result

            with (
                patch.object(
                    bucket_runtime.BucketRuntime,
                    "begin_unshard",
                    autospec=True,
                    side_effect=begin_unshard,
                ) as unshards,
                patch.object(
                    bucket_runtime.BucketCommContext,
                    "take_pending_unshard",
                    counting_take,
                ),
            ):
                model(x).sum().backward()
            self.assertEqual(unshards.call_count, 6)
            # All but the first unshard of forward and of backward were prefetched.
            self.assertEqual(sum(hits), 4)

    def test_explicit_prefetch_replaces_learned_order(self):
        # As torchtitan sets FSDP2's explicit prefetch: in forward, the first
        # bucket prefetches the next two; in backward, the last bucket the
        # previous two; the buckets in between prefetch nothing. Every unshard
        # after the first of each pass is then prefetched, two in flight at a
        # time, none released, and training matches a plain model.
        with single_rank_cuda_mesh() as mesh:
            model = nn.Sequential(*(nn.Linear(8, 8) for _ in range(4)))
            reference = copy.deepcopy(model).cuda()
            flex_shard(
                model,
                buckets=[
                    _bucket([f"{idx}.*"], mesh, reshard_after_forward=True)
                    for idx in range(4)
                ],
            )
            storages = model.sharded_bucket_storages
            storages[0].set_buckets_to_forward_prefetch(storages[1:3])
            storages[2].set_buckets_to_forward_prefetch([storages[3]])
            storages[3].set_buckets_to_backward_prefetch([storages[2], storages[1]])
            storages[1].set_buckets_to_backward_prefetch([storages[0]])
            for idx in (1, 3):
                storages[idx].set_buckets_to_forward_prefetch([])
            for idx in (0, 2):
                storages[idx].set_buckets_to_backward_prefetch([])
            optim = torch.optim.SGD(model.parameters(), lr=0.1)
            ref_optim = torch.optim.SGD(reference.parameters(), lr=0.1)
            x = torch.randn(4, 8, device="cuda")
            begin_unshard = bucket_runtime.BucketRuntime.begin_unshard
            finish_unshard = bucket_runtime.BucketRuntime.finish_unshard
            take = bucket_runtime.BucketCommContext.take_pending_unshard
            hits = []
            in_flight = []

            def counting_take(context, bucket):
                result = take(context, bucket)
                hits.append(result is not None)
                return result

            def counting_finish_unshard(bucket, result):
                in_flight.append(len(bucket.context.pending_unshards))
                return finish_unshard(bucket, result)

            for _ in range(2):
                optim.zero_grad()
                ref_optim.zero_grad()
                with (
                    patch.object(
                        bucket_runtime.BucketRuntime,
                        "begin_unshard",
                        autospec=True,
                        side_effect=begin_unshard,
                    ) as unshards,
                    patch.object(
                        bucket_runtime.BucketRuntime,
                        "finish_unshard",
                        counting_finish_unshard,
                    ),
                    patch.object(
                        bucket_runtime.BucketCommContext,
                        "take_pending_unshard",
                        counting_take,
                    ),
                ):
                    output = model(x)
                    output.sum().backward()
                reference_output = reference(x)
                torch.testing.assert_close(output, reference_output)
                reference_output.sum().backward()
                optim.step()
                ref_optim.step()
                self.assertEqual(unshards.call_count, 8)
            # Each step, every unshard but the first of forward and of backward
            # was prefetched, and the second bucket of each pass finished while
            # the third's prefetch was in flight, which the learned order's one
            # prefetch at a time does not do.
            self.assertEqual(sum(hits), 12)
            self.assertEqual(in_flight, [0, 1, 0, 0] * 4)
            torch.testing.assert_close(model(x).detach(), reference(x).detach())

    def test_prefetch_targets_must_be_bucket_storages(self):
        with single_rank_cuda_mesh() as mesh:
            model = nn.Sequential(nn.Linear(8, 8), nn.Linear(8, 8))
            flex_shard(
                model,
                buckets=[_bucket([f"{idx}.*"], mesh, True) for idx in range(2)],
            )
            with self.assertRaisesRegex(TypeError, "sharded_bucket_storages"):
                model.sharded_bucket_storages[0].set_buckets_to_forward_prefetch(
                    [model[1]]
                )

    def test_bucket_unshard_reshard(self):
        # A bucket storage takes FSDPModule's unshard(), reshard() and
        # set_reshard_after_forward() for its group, and bucket_storage_of()
        # finds it from its local shard or unsharded param.
        with single_rank_cuda_mesh() as mesh:
            model = nn.Sequential(nn.Linear(8, 8), nn.ReLU(), nn.Linear(8, 8))
            flex_shard(
                model,
                buckets=[_bucket([idx], mesh, True) for idx in ("0", "2")],
            )
            first, second = model.sharded_bucket_storages
            first_bucket, second_bucket = _buckets(model)
            local_shard = model[2].weight
            self.assertIs(model.bucket_storage_of(local_shard), second)
            with self.assertRaisesRegex(ValueError, "not in any bucket"):
                model.bucket_storage_of(nn.Parameter(torch.zeros(1)))

            second.unshard()
            self.assertTrue(second_bucket.is_unsharded)
            self.assertFalse(first_bucket.is_unsharded)
            self.assertIsNot(model[2].weight, local_shard)
            self.assertIs(model.bucket_storage_of(model[2].weight), second)
            second.reshard()
            self.assertFalse(second_bucket.is_unsharded)
            self.assertIs(model[2].weight, local_shard)

            # reshard() releases the bucket's prefetched unshard.
            first_bucket.context.prefetch(second_bucket)
            second.reshard()
            self.assertEqual(first_bucket.context.pending_unshards, [])
            self.assertFalse(second_bucket.is_unsharded)

            # Without reshard after forward, only that bucket keeps its params
            # after the forward, until its backward.
            self.assertTrue(second.reshard_after_forward)
            self.assertTrue(second.reshard_after_backward)
            second.set_reshard_after_forward(False)
            self.assertFalse(second.reshard_after_forward)
            output = model(torch.randn(4, 8, device="cuda", requires_grad=True))
            self.assertFalse(first_bucket.is_unsharded)
            self.assertTrue(second_bucket.is_unsharded)
            output.register_hook(lambda grad: second.unshard())
            with self.assertRaisesRegex(RuntimeError, "cannot run in backward"):
                output.sum().backward()

    def test_flex_shard_modules(self):
        # flex_shard() makes the root and each module a bucket's hooks sit on
        # FlexShardModules, as fully_shard makes FSDPModules, with one class
        # per module class. As an FSDPModule's, their unshard() and reshard()
        # act on their own buckets only, and their setters, with recurse, also
        # on those of FlexShardModule submodules.
        with single_rank_cuda_mesh() as mesh:
            model = nn.Sequential(
                nn.Sequential(nn.Linear(8, 8), nn.ReLU()),
                nn.Linear(8, 8),
                nn.Linear(8, 8),
                nn.Linear(8, 8),
            )
            flex_shard(
                model,
                buckets=[
                    _bucket(patterns, mesh, True)
                    for patterns in (["0"], ["0.1", "1"], ["2"], ["3.*"])
                ],
            )
            storages = model.sharded_bucket_storages
            for module, own in (
                (model, []),
                (model[0], [storages[0]]),
                (model[0][1], [storages[1]]),
                (model[1], [storages[1]]),
                (model[2], [storages[2]]),
                # The deepest module containing a parameter pattern's params.
                (model[3], [storages[3]]),
            ):
                self.assertIsInstance(module, FlexShardModule)
                self.assertEqual(module._bucket_storages(recurse=False), own)
            self.assertNotIsInstance(model[0][0], FlexShardModule)
            self.assertEqual(model._bucket_storages(recurse=True), storages)
            self.assertEqual(model[1].sharded_bucket_storages, [])
            self.assertIs(type(model[1]), type(model[2]))
            self.assertIs(type(model[2]), type(model[3]))
            self.assertEqual(type(model[1]).__name__, "Linear")

            buckets = {id(b.bucket_storage): b for b in _buckets(model)}
            model.unshard()
            model[2].unshard()
            self.assertEqual(
                [buckets[id(s)].is_unsharded for s in storages],
                [False, False, True, False],
            )
            model[2].reshard()
            self.assertFalse(buckets[id(storages[2])].is_unsharded)

            model[0].set_reshard_after_forward(False, recurse=False)
            self.assertEqual(
                [s.reshard_after_forward for s in storages], [False, True, True, True]
            )
            model[0].set_reshard_after_forward(False)
            self.assertEqual(
                [s.reshard_after_forward for s in storages], [False, False, True, True]
            )
            model.set_reshard_after_forward(False)
            self.assertEqual([s.reshard_after_forward for s in storages], [False] * 4)

            # Calls for the whole flex_shard() call work from any of them.
            self.assertIs(model[2].bucket_storage_of(model[3].weight), storages[3])
            (context,) = model._flex_shard_eager_comm_contexts.values()
            model[2].set_max_pending_reduce_grads(3)
            self.assertEqual(context.max_pending_reduce_grads, 3)
            model[2].set_manual_backward_finalization(True)
            self.assertTrue(context.manual_backward_finalization)

    def test_flex_shard_module_new_and_deepcopy(self):
        # As with FSDP2's FSDPModule, a new module of a FlexShardModule's class,
        # e.g. a slice of a sharded nn.Sequential, is built as the original
        # class, and deepcopy raises instead of making a copy whose methods
        # would act on the original's buckets.
        with single_rank_cuda_mesh() as mesh:
            model = nn.Sequential(
                nn.Sequential(nn.Linear(4, 4), nn.ReLU(), nn.Linear(4, 4)),
                nn.Linear(4, 4),
            ).cuda()
            flex_shard(
                model, buckets=[_bucket([name], mesh, True) for name in ("0", "1")]
            )
            self.assertIsInstance(model[0], FlexShardModule)
            for container in (model, model[0]):
                piece = container[:1]
                self.assertIs(type(piece), nn.Sequential)
                self.assertIs(piece[0], container[0])
            for module in (model, model[0]):
                with self.assertRaisesRegex(RuntimeError, "deepcopy of a FlexShard"):
                    copy.deepcopy(module)

    def test_flex_shard_module_under_activation_checkpointing(self):
        # Under activation checkpointing, a block's parameters and its name
        # give the same FlexShardModule, its CheckpointWrapper, as fully_shard
        # shards the wrapper, and its methods act on the block's bucket.
        for patterns in (["0"], ["0.*"]):
            with self.subTest(patterns=patterns), single_rank_cuda_mesh() as mesh:
                torch.manual_seed(0)
                reference = nn.Sequential(
                    nn.Sequential(nn.Linear(8, 8), nn.ReLU(), nn.Linear(8, 8)),
                    nn.Linear(8, 8),
                ).cuda()
                model = copy.deepcopy(reference)
                model[0] = checkpoint_wrapper(model[0])
                flex_shard(
                    model,
                    buckets=[_bucket(patterns, mesh, True), _bucket(["1"], mesh, True)],
                )
                block_bucket = _buckets(model)[0]
                self.assertIsInstance(model[0], FlexShardModule)
                self.assertNotIsInstance(
                    model[0]._checkpoint_wrapped_module, FlexShardModule
                )
                model[0].unshard()
                self.assertTrue(block_bucket.is_unsharded)
                model[0].reshard()
                self.assertFalse(block_bucket.is_unsharded)
                x = torch.randn(4, 8, device="cuda")
                model(x).sum().backward()
                reference(x).sum().backward()
                for (fqn, param), ref_param in zip(
                    model.named_parameters(), reference.parameters(), strict=True
                ):
                    torch.testing.assert_close(param.grad, ref_param.grad, msg=fqn)

    def test_relayout_bucket_takes_the_root(self):
        # Only the root holds the bucket storages, so relayout_bucket names it
        # rather than the module a bucket hooks.
        with single_rank_cuda_mesh() as mesh:
            model = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 4)).cuda()
            flex_shard(
                model, buckets=[_bucket([name], mesh, True) for name in ("0", "1")]
            )
            storage = model.sharded_bucket_storages[0]
            with self.assertRaisesRegex(ValueError, "takes the module flex_shard"):
                relayout_bucket(model[0], storage, per_param_placements)

    def test_flex_shard_module_does_not_keep_the_root_alive(self):
        # Before materialization, when no runtime hook refers to a bucket, a
        # FlexShardModule holds its root only weakly.
        with single_rank_cuda_mesh() as mesh:
            with torch.device("meta"):
                model = nn.Sequential(nn.Linear(8, 8), nn.Linear(8, 8))
            flex_shard(model, buckets=[_bucket([idx], mesh, True) for idx in "01"])
            module = model[0]
            del model
            gc.collect()
            with self.assertRaisesRegex(RuntimeError, "no longer exists"):
                module.reshard()

    def test_chunked_head(self):
        # torchtitan's chunked loss with the norm and the head in one bucket:
        # the forward skips the head, so the root's post-forward completes the
        # bucket, whose re-gather in the final backward serves the norm. Each
        # call of the head on a detached (leaf) chunk triggers its own
        # post-backward, keeping the head's grads until the last chunk's
        # reduce-scatter. The chunk backwards, which re-gather nothing, leave
        # the layer bucket to the final backward. Training matches an
        # unsharded reference.
        num_chunks = 3
        for head_reshard_after_forward in (False, True):
            with (
                self.subTest(head_reshard_after_forward=head_reshard_after_forward),
                single_rank_cuda_mesh() as mesh,
            ):
                torch.manual_seed(0)
                model = _ChunkedHeadNet(8, 16)
                reference = copy.deepcopy(model).cuda()
                flex_shard(
                    model,
                    buckets=[
                        _bucket(["layer"], mesh, reshard_after_forward=False),
                        # As torchtitan's: params without a grad stay out of
                        # the reduce-scatter.
                        dataclasses.replace(
                            _bucket(
                                ["norm", "head"],
                                mesh,
                                reshard_after_forward=head_reshard_after_forward,
                            ),
                            fsdp2_compatible=True,
                        ),
                    ],
                )
                head_storage = model.bucket_storage_of(model.head.weight)
                head_shard, norm_shard = model.head.weight, model.norm.weight
                layer_bucket, head_bucket = _buckets(model)
                optim = torch.optim.SGD(model.parameters(), lr=0.1)
                ref_optim = torch.optim.SGD(reference.parameters(), lr=0.1)
                for _ in range(2):
                    optim.zero_grad()
                    ref_optim.zero_grad()
                    x = torch.randn(6, 8, device="cuda")
                    targets = torch.randint(16, (6,), device="cuda")
                    observed = []

                    def after_chunk_backward(idx):
                        observed.append(
                            (
                                layer_bucket.is_unsharded,
                                head_bucket.is_unsharded,
                                head_shard.grad is not None,
                                norm_shard.grad is not None,
                            )
                        )

                    _chunked_loss_backward(
                        model,
                        x,
                        targets,
                        num_chunks,
                        head_storage,
                        after_chunk_backward,
                    )
                    _chunked_loss_backward(reference, x, targets, num_chunks)
                    # The layer stays gathered through the chunk backwards. The
                    # head reduce-scatters its grads alone at the last chunk;
                    # the norm's come with the final backward.
                    self.assertEqual(
                        observed,
                        [(True, True, False, False)] * (num_chunks - 1)
                        + [(True, False, True, False)],
                    )
                    self.assertFalse(layer_bucket.is_unsharded)
                    self.assertFalse(head_bucket.is_unsharded)
                    self.assertEqual(
                        head_storage.reshard_after_forward, head_reshard_after_forward
                    )
                    for param, ref_param in zip(
                        model.parameters(), reference.parameters(), strict=True
                    ):
                        torch.testing.assert_close(param.grad, ref_param.grad)
                    optim.step()
                    ref_optim.step()

    def test_chunked_head_releases_hidden_states(self):
        # The post-backward trigger on the head's leaf chunk inputs must not
        # keep them, or the hidden states their storage is part of, alive
        # after the step. torchtitan turns automatic garbage collection off,
        # so a reference cycle through the trigger would keep one hidden state
        # per step until the next collection.
        with single_rank_cuda_mesh() as mesh:
            torch.manual_seed(0)
            model = _ChunkedHeadNet(64, 16)
            flex_shard(
                model,
                buckets=[
                    _bucket(["layer"], mesh, reshard_after_forward=True),
                    dataclasses.replace(
                        _bucket(["norm", "head"], mesh, reshard_after_forward=False),
                        fsdp2_compatible=True,
                    ),
                ],
            )
            head_storage = model.bucket_storage_of(model.head.weight)
            optim = torch.optim.SGD(model.parameters(), lr=0.1)
            x = torch.randn(1024, 64, device="cuda")
            targets = torch.randint(16, (1024,), device="cuda")
            allocated = []
            gc.collect()
            gc.disable()
            try:
                for _ in range(3):
                    _chunked_loss_backward(model, x, targets, 4, head_storage)
                    optim.step()
                    optim.zero_grad()
                    allocated.append(torch.cuda.memory_allocated())
            finally:
                gc.enable()
            self.assertEqual(allocated[1], allocated[2])

    def _head_model(
        self,
        mesh,
        *,
        tied=False,
        head_alone=False,
        head_reshard_after_forward=False,
        layer_reshard_after_forward=False,
    ):
        """A chunked-head net, its unsharded reference, and its layer and head
        buckets, grouped as torchtitan groups them: the head's bucket also
        holds the norm, and the embedding when tied. With ``head_alone``, the
        head has a bucket of its own, which reduce-scatters every param, with
        zeros for missing grads."""
        torch.manual_seed(0)
        model = _TiedChunkedHeadNet(8, 16) if tied else _ChunkedHeadNet(8, 16)
        reference = copy.deepcopy(model).cuda()
        head_patterns = ["embed", "norm", "head"] if tied else ["norm", "head"]
        layer = _bucket(
            ["layer"], mesh, reshard_after_forward=layer_reshard_after_forward
        )
        head = _bucket(
            head_patterns, mesh, reshard_after_forward=head_reshard_after_forward
        )
        flex_shard(
            model,
            buckets=(
                [
                    layer,
                    _bucket(["norm"], mesh, False),
                    dataclasses.replace(head, patterns=["head"]),
                ]
                if head_alone
                else [layer, dataclasses.replace(head, fsdp2_compatible=True)]
            ),
        )
        buckets = _buckets(model)
        return model, reference, buckets[0], buckets[-1]

    def _assert_grads_match(self, model, reference):
        for (fqn, param), ref_param in zip(
            model.named_parameters(), reference.parameters(), strict=True
        ):
            if ref_param.grad is None:
                self.assertIsNone(param.grad, msg=fqn)
            else:
                torch.testing.assert_close(param.grad, ref_param.grad, msg=fqn)

    def test_reset_iter_state_after_forward_without_backward(self):
        # A forward with grad whose output is dropped leaves its calls counted,
        # which reshard() on every module keeps: the next backward would then
        # finish every bucket only at its end, all of them gathered until then.
        # reset_iter_state() on the root clears them, as FSDP2's does, so the
        # next step reduce-scatters each bucket during backward again.
        with single_rank_cuda_mesh() as mesh:
            torch.manual_seed(0)
            model = nn.Sequential(*(nn.Linear(16, 16) for _ in range(4))).cuda()
            reference = copy.deepcopy(model)
            flex_shard(
                model,
                buckets=[
                    _bucket([str(idx)], mesh, reshard_after_forward=True)
                    for idx in range(4)
                ],
            )
            buckets = _buckets(model)
            context = buckets[0].context
            post_backward = bucket_runtime.BucketRuntime.post_backward

            def step():
                """A training step against the reference; returns the most
                buckets gathered at any post-backward."""
                model.zero_grad()
                reference.zero_grad()
                x = torch.randn(4, 16, device="cuda")
                gathered = []

                def recording_post_backward(bucket, *args, **kwargs):
                    gathered.append(sum(b.is_unsharded for b in buckets))
                    return post_backward(bucket, *args, **kwargs)

                with (
                    patch.object(
                        bucket_runtime.BucketRuntime,
                        "post_backward",
                        recording_post_backward,
                    ),
                    _count_collectives(buckets) as counts,
                ):
                    model(x).sum().backward()
                reference(x).sum().backward()
                self._assert_grads_match(model, reference)
                self.assertEqual([reduces.call_count for _, reduces in counts], [1] * 4)
                return max(gathered)

            self.assertLessEqual(step(), 2)
            model(torch.randn(4, 16, device="cuda"))  # its backward won't run
            self.assertTrue(context.outer_backward_pending)
            reshard_all(model)
            self.assertTrue(any(bucket.backward_calls for bucket in buckets))
            model.reset_iter_state()
            self.assertFalse(context.outer_backward_pending)
            self.assertFalse(
                any(
                    bucket.is_unsharded
                    or bucket.backward_calls
                    or bucket.input_triggers
                    for bucket in buckets
                )
            )
            self.assertLessEqual(step(), 2)
            with self.assertRaisesRegex(RuntimeError, "on the module flex_shard"):
                model[0].reset_iter_state()

    def test_module_without_buckets_checks_raised_backward(self):
        # The root owns no bucket here, so its reshard() and unshard() act on
        # none, but they check what every module's do: they raise in backward,
        # before waiting on a finalize_backward() handle, and after a backward
        # that raised, as reset_iter_state() does then too.
        with single_rank_cuda_mesh() as mesh:
            model = nn.Sequential(nn.Linear(8, 8), nn.Linear(8, 8)).cuda()
            flex_shard(
                model,
                buckets=[_bucket([str(idx)], mesh, True) for idx in range(2)],
            )
            x = torch.randn(4, 8, device="cuda")
            errors = []

            def reshard_in_backward(grad):
                for call in (model.reshard, model.unshard):
                    try:
                        call()
                    except RuntimeError as error:
                        errors.append(str(error))
                return grad

            output = model(x)
            output.register_hook(reshard_in_backward)
            output.sum().backward()
            self.assertEqual(len(errors), 2)
            self.assertTrue(all("cannot run in backward" in e for e in errors))

            model.set_manual_backward_finalization(True)
            model(x).sum().backward()
            handle = model.finalize_backward(async_op=True)
            with self.assertRaisesRegex(RuntimeError, "wait on the finalize_backward"):
                model.reshard()
            handle.wait()
            model.reshard()
            model.set_manual_backward_finalization(False)

            def fail(grad):
                raise RuntimeError("injected backward failure")

            # On the first layer's output, so the backward fails after the
            # second layer's started FlexShard's work.
            model[0].register_forward_hook(
                lambda module, args, output: output.register_hook(fail) and None
            )
            with self.assertRaisesRegex(RuntimeError, "injected backward failure"):
                model(x).sum().backward()
            for call in (model.reshard, model.unshard, model.reset_iter_state):
                with self.assertRaisesRegex(RuntimeError, "a previous backward raised"):
                    call()

    def test_reset_iter_state_then_chunked_head(self):
        # A call of the head on its own with grad whose loss is dropped keeps
        # its bucket gathered through reshard(), since that call's backward
        # could still run. A dropped forward with grad of the whole model
        # leaves it waiting for a backward, so the chunks' calls of the head
        # under a frozen decoder would wait for it too, and nothing would
        # reduce-scatter the head's grads. reset_iter_state() clears both, and
        # torchtitan's chunked loss then trains the head as on the reference.
        num_chunks = 3
        with single_rank_cuda_mesh() as mesh:
            model, reference, _, head_bucket = self._head_model(mesh)
            head_shard = model.head.weight
            x = torch.randn(6, 8, device="cuda")
            targets = torch.randint(16, (6,), device="cuda")
            model.skip_head = True
            with torch.no_grad():
                hidden = model(x)
            chunk = hidden[:2].detach().requires_grad_()
            F.cross_entropy(model.head(chunk), targets[:2])  # dropped
            model.skip_head = False
            reshard_all(model)
            self.assertTrue(head_bucket.is_unsharded)
            model.reset_iter_state()
            self.assertFalse(head_bucket.is_unsharded)
            self.assertIsNone(head_bucket.group_pass)

            model(x)  # its backward won't run
            self.assertTrue(head_bucket.context.outer_backward_pending)
            model.reset_iter_state()
            self.assertFalse(head_bucket.context.outer_backward_pending)

            # A backward of the head under set_partial_backward(True) that no
            # full backward follows makes the next forward raise, unless
            # reset_iter_state() abandons that backward.
            model.skip_head = True
            chunk = model(x).detach().requires_grad_()
            model.head.set_partial_backward(True)
            F.cross_entropy(model.head(chunk), targets).backward()
            model.head.set_partial_backward(False)
            model.skip_head = False
            with self.assertRaisesRegex(RuntimeError, "no full backward followed"):
                model(x)
            model.reset_iter_state()
            for module in (model, reference):
                module.layer.requires_grad_(False)
                module.norm.requires_grad_(False)
            for _ in range(2):
                model.zero_grad()
                reference.zero_grad()
                x = torch.randn(6, 8, device="cuda")
                targets = torch.randint(16, (6,), device="cuda")
                with _count_collectives([head_bucket]) as ((_, head_reduces),):
                    _chunked_loss_with_overrides(
                        model, x, targets, num_chunks, model.head
                    )
                _chunked_loss_with_overrides(reference, x, targets, num_chunks)
                self.assertEqual(head_reduces.call_count, 1)
                torch.testing.assert_close(head_shard.grad, reference.head.weight.grad)

    def test_chunked_head_overrides(self):
        # torchtitan's chunked loss on FSDP2's overrides, on the head's bucket,
        # which also holds the norm (and the embedding, when tied): it stays
        # gathered from the model's forward, or the explicit unshard, through
        # the norm's backward. The chunks' backwards keep the head's grads on
        # the unsharded params and leave every bucket as it was: no reshard,
        # trigger, prefetch (here, of the layer's bucket, which follows the
        # tied bucket in forward) or learned order. The norm's backward then
        # reduce-scatters the head's grads with the norm's, once; with tied
        # weights, the end of backward does, with the embedding's. Reducing at
        # the last chunk instead, as FSDP2 does under torchtitan's chunked loss
        # today, adds one reduce-scatter. A head alone in its bucket runs whole
        # forwards whose backwards end by finishing only it, and its
        # post-backward at the last chunk is its only reduce-scatter. Grads
        # match an unsharded reference.
        num_chunks = 3
        for tied, head_alone, head_reshard_after_forward, reduce_at_last_chunk in (
            (False, False, False, False),
            (False, False, True, True),
            (True, False, False, False),
            (False, True, False, True),
        ):
            with (
                self.subTest(
                    tied=tied,
                    head_alone=head_alone,
                    head_reshard_after_forward=head_reshard_after_forward,
                    reduce_at_last_chunk=reduce_at_last_chunk,
                ),
                single_rank_cuda_mesh() as mesh,
            ):
                model, reference, layer_bucket, head_bucket = self._head_model(
                    mesh,
                    tied=tied,
                    head_alone=head_alone,
                    head_reshard_after_forward=head_reshard_after_forward,
                    layer_reshard_after_forward=tied,
                )
                # The head module's calls act on its bucket.
                self.assertEqual(
                    model.head._bucket_storages(recurse=False),
                    [head_bucket.bucket_storage],
                )
                head_shard = model.head.weight
                context = head_bucket.context
                optim = torch.optim.SGD(model.parameters(), lr=0.1)
                ref_optim = torch.optim.SGD(reference.parameters(), lr=0.1)
                for _ in range(2):
                    optim.zero_grad()
                    ref_optim.zero_grad()
                    x = (
                        torch.randint(16, (6,), device="cuda")
                        if tied
                        else torch.randn(6, 8, device="cuda")
                    )
                    targets = torch.randint(16, (6,), device="cuda")
                    observed = []

                    def after_chunk(idx):
                        observed.append(
                            (
                                layer_bucket.is_unsharded,
                                layer_bucket.backward_calls,
                                layer_bucket.input_triggers_run,
                                head_bucket.is_unsharded,
                                head_bucket.backward_calls,
                                head_bucket.group_pass,
                                len(context.post_forward_order),
                                len(context.pending_unshards),
                                head_shard.grad is not None,
                            )
                        )

                    with _count_collectives([layer_bucket, head_bucket]) as (
                        (layer_gathers, layer_reduces),
                        (head_gathers, head_reduces),
                    ):
                        _chunked_loss_with_overrides(
                            model,
                            x,
                            targets,
                            num_chunks,
                            model.head,
                            reduce_at_last_chunk=reduce_at_last_chunk,
                            after_chunk=after_chunk,
                        )
                    _chunked_loss_with_overrides(reference, x, targets, num_chunks)
                    per_chunk = (not tied, 1, 0, True, int(not head_alone), None)
                    per_chunk += (3 if head_alone else 2, 0)
                    self.assertEqual(
                        observed,
                        [(*per_chunk, False)] * (num_chunks - 1)
                        + [(*per_chunk, reduce_at_last_chunk)],
                    )
                    self.assertEqual(
                        (head_gathers.call_count, head_reduces.call_count),
                        (
                            2 if head_reshard_after_forward else 1,
                            2 if reduce_at_last_chunk and not head_alone else 1,
                        ),
                    )
                    self.assertEqual(
                        (layer_gathers.call_count, layer_reduces.call_count),
                        (2 if tied else 1, 1),
                    )
                    self.assertFalse(head_bucket.is_unsharded)
                    self._assert_grads_match(model, reference)
                    optim.step()
                    ref_optim.step()

    def test_reshard_keeps_a_call_on_its_own_awaiting_backward(self):
        # As FSDP2's reshard() (pytorch/pytorch#207708): a call of the head on
        # its own with grad leaves its bucket's forward open, with no
        # pre-backward hook to re-gather the bucket, so reshard() keeps it
        # unsharded until that call's backward; after it, reshard() reshards.
        for head_reshard_after_forward in (False, True):
            with (
                self.subTest(head_reshard_after_forward=head_reshard_after_forward),
                single_rank_cuda_mesh() as mesh,
            ):
                model, reference, _, head_bucket = self._head_model(
                    mesh, head_reshard_after_forward=head_reshard_after_forward
                )
                x = torch.randn(6, 8, device="cuda")
                targets = torch.randint(16, (6,), device="cuda")
                head_bucket.bucket_storage.set_requires_gradient_sync(False)
                head_bucket.bucket_storage.set_reshard_after_backward(False)
                for module in (model, reference):
                    module.skip_head = True
                    hidden = module(x)
                    chunk = hidden.detach().requires_grad_()
                    loss = F.cross_entropy(module.head(chunk), targets, reduction="sum")
                    if module is model:
                        self.assertIsNotNone(head_bucket.group_pass)
                        model.head.reshard()
                        self.assertTrue(head_bucket.is_unsharded)
                    loss.backward()
                    if module is model:
                        self.assertIsNone(head_bucket.group_pass)
                        model.head.reshard()
                        self.assertFalse(head_bucket.is_unsharded)
                        head_bucket.bucket_storage.set_requires_gradient_sync(True)
                    hidden.backward(chunk.grad)
                self._assert_grads_match(model, reference)

    def test_chunked_head_without_grad_then_training(self):
        # Without grad (validation), each call of the head completes the
        # forward pass it opens, so it leaves nothing open; it reshards, unless
        # set_manual_reshard keeps the bucket gathered across the calls until
        # reshard(). A pass left open would make the next training forward's
        # norm join it, without a post-backward trigger, so the bucket would
        # keep its params and the head's grads until the end of the backward.
        num_chunks = 3
        with single_rank_cuda_mesh() as mesh:
            model, reference, layer_bucket, head_bucket = self._head_model(mesh)
            x = torch.randn(6, 8, device="cuda")
            targets = torch.randint(16, (6,), device="cuda")
            # The forward without grad reshards after the norm, so the calls
            # gather again: each one, or once, before them.
            for head, gathers in ((None, 1 + num_chunks), (model.head, 2)):
                with (
                    torch.no_grad(),
                    _count_collectives([head_bucket]) as (
                        (head_gathers, head_reduces),
                    ),
                ):
                    _chunked_loss_with_overrides(model, x, targets, num_chunks, head)
                self.assertFalse(head_bucket.is_unsharded)
                self.assertIsNone(head_bucket.group_pass)
                self.assertEqual(head_bucket.modules_to_run, set())
                self.assertEqual(head_bucket.backward_calls, 0)
                self.assertEqual(
                    (head_gathers.call_count, head_reduces.call_count), (gathers, 0)
                )

            # The layer's reduce-scatter runs after the norm's backward, by
            # which point the norm's trigger has finished the head's bucket.
            head_resharded_at_layer_reduce = []
            reduce_grads = layer_bucket.reduce_grads

            def layer_reduce(*args, **kwargs):
                head_resharded_at_layer_reduce.append(not head_bucket.is_unsharded)
                return reduce_grads(*args, **kwargs)

            with patch.object(layer_bucket, "reduce_grads", side_effect=layer_reduce):
                _chunked_loss_with_overrides(model, x, targets, num_chunks, model.head)
            _chunked_loss_with_overrides(reference, x, targets, num_chunks)
            self.assertEqual(head_resharded_at_layer_reduce, [True])
            self._assert_grads_match(model, reference)

    def test_chunked_head_overrides_with_frozen_decoder(self):
        # A frozen decoder under a trainable head: the chunks need no grad, so
        # each call completes its forward pass, and its backward re-gathers
        # the bucket and finishes it at its end, only it, under
        # set_partial_backward, keeping its grads. The overrides end before
        # the last chunk's backward, which reduce-scatters the head's grads,
        # once, and reshards. A call with grad whose backward never runs, e.g.
        # for metrics, doesn't keep the chunks' calls from completing.
        num_chunks = 3
        with single_rank_cuda_mesh() as mesh:
            model, reference, _, head_bucket = self._head_model(mesh)
            head_shard = model.head.weight
            for module in (model, reference):
                module.layer.requires_grad_(False)
                module.norm.requires_grad_(False)
            for _ in range(2):
                model.zero_grad()
                reference.zero_grad()
                x = torch.randn(6, 8, device="cuda")
                targets = torch.randint(16, (6,), device="cuda")
                observed = []

                def after_chunk(idx):
                    observed.append(
                        (
                            head_bucket.is_unsharded,
                            head_bucket.backward_calls,
                            head_shard.grad is not None,
                        )
                    )

                with _count_collectives([head_bucket]) as (
                    (head_gathers, head_reduces),
                ):
                    model.head(x)
                    _chunked_loss_with_overrides(
                        model,
                        x,
                        targets,
                        num_chunks,
                        model.head,
                        after_chunk=after_chunk,
                    )
                _chunked_loss_with_overrides(reference, x, targets, num_chunks)
                self.assertEqual(
                    observed,
                    [(True, 0, False)] * (num_chunks - 1) + [(False, 0, True)],
                )
                # The metrics call's, and the explicit unshard's, after the
                # frozen norm's forward reshards.
                self.assertEqual(
                    (head_gathers.call_count, head_reduces.call_count), (2, 1)
                )
                self._assert_grads_match(model, reference)

    def test_bucket_override_errors(self):
        # As FSDP2's: enabling an override twice raises, and so do a backward
        # that finishes the step with one on, a backward that leaves the scope
        # of set_partial_backward, and a forward after a backward in the scope
        # that no full backward followed. Each error leaves FlexShard's state
        # undefined, so each needs its own model.
        with single_rank_cuda_mesh() as mesh:
            x = torch.randn(6, 8, device="cuda")
            model, _, _, head_bucket = self._head_model(mesh)
            storage = head_bucket.bucket_storage
            for setter in (
                storage.set_manual_reshard,
                storage.set_defer_gradient_reduction,
                storage.set_partial_backward,
            ):
                setter(True)
                with self.assertRaisesRegex(RuntimeError, "already enabled"):
                    setter(True)
                setter(False)
            storage.set_manual_reshard(True)
            with self.assertRaisesRegex(
                RuntimeError,
                r"automatic backward finalization cannot run while "
                r"set_manual_reshard\(True\)",
            ):
                model(x).sum().backward()
        with single_rank_cuda_mesh() as mesh:
            x = torch.randn(6, 8, device="cuda")
            model, _, _, head_bucket = self._head_model(mesh)
            model.skip_head = True
            hidden = model(x)
            head_bucket.bucket_storage.set_partial_backward(True)
            # Not detached: the backward goes on into the layer's bucket.
            with self.assertRaisesRegex(RuntimeError, "outside the scope"):
                model.head(hidden).sum().backward()
        with single_rank_cuda_mesh() as mesh:
            x = torch.randn(6, 8, device="cuda")
            model, _, _, head_bucket = self._head_model(mesh)
            model.requires_grad_(False)
            model.head.requires_grad_(True)
            storage = head_bucket.bucket_storage
            model.skip_head = True
            hidden = model(x)
            storage.set_manual_reshard(True)
            storage.set_defer_gradient_reduction(True)
            storage.set_partial_backward(True)
            # A frozen decoder's only chunk, with the overrides still on: no
            # backward reduces the head's grads.
            model.head(hidden).sum().backward()
            storage.set_partial_backward(False)
            storage.set_defer_gradient_reduction(False)
            storage.set_manual_reshard(False)
            with self.assertRaisesRegex(RuntimeError, "no full backward followed"):
                model(x)

    def test_shard_unshard_buffers(self):
        # On a 1-rank mesh Shard skips the all-gather, as FSDP2 does: the only
        # buffer is the bucket's local storage, which finish casts into the
        # unsharded params. A refill allocates the persistent storage only at
        # copy-out, as FSDP2 allocates its unsharded parameters. The in-place
        # all-gather on more ranks is checked in test_flex_shard_training.
        with single_rank_cuda_mesh() as mesh:
            torch.manual_seed(0)
            model = nn.Sequential(nn.Linear(8, 8), nn.ReLU(), nn.Linear(8, 8))
            reference = copy.deepcopy(model).cuda()
            flex_shard(
                model,
                buckets=[
                    BucketSpec(
                        [idx],
                        placement_fn=per_param_placements,
                        mesh=mesh,
                        mp_policy=MixedPrecisionPolicy(param_dtype=torch.bfloat16),
                        reshard_after_forward=True,
                    )
                    for idx in ("0", "2")
                ],
            )
            _, bucket = _buckets(model)
            # The first unshard creates the persistent buffers.
            x = torch.randn(4, 8, device="cuda", dtype=torch.bfloat16)
            model(x).sum().backward()
            handle = bucket.begin_unshard()
            self.assertEqual(len(handle.prepared.buffers), 1)
            self.assertTrue(handle.prepared.placement_state.local_copy_out)
            self.assertTrue(
                all(b.untyped_storage().size() == 0 for b in bucket.persistent_buffers)
            )
            bucket.finish_unshard(handle)
            self.assertTrue(
                all(b.untyped_storage().size() > 0 for b in bucket.persistent_buffers)
            )
            for bucket_param, unsharded in zip(
                bucket.bucket_params, bucket.unsharded_params, strict=True
            ):
                expected = reference.get_parameter(bucket_param.param_info.fqn)
                torch.testing.assert_close(
                    unsharded, expected.to(torch.bfloat16), atol=0, rtol=0
                )
            bucket.reshard()

    def test_released_refill_frees_storage(self):
        # A prefetch that refills a bucket's persistent storage, which begin
        # re-allocates, and is then released unused frees that storage; later
        # steps still match.
        with single_rank_cuda_mesh() as mesh:
            model = _SkipNet(8)
            reference = copy.deepcopy(model).cuda()
            flex_shard(
                model,
                buckets=[_bucket([f"layers.{idx}.*"], mesh, True) for idx in range(3)],
            )
            buckets = _buckets(model)
            optim = torch.optim.SGD(model.parameters(), lr=0.1)
            ref_optim = torch.optim.SGD(reference.parameters(), lr=0.1)
            x = torch.randn(4, 8, device="cuda")
            release = bucket_runtime.BucketRuntime.free_persistent_storage
            released = []

            def recording_release(bucket):
                released.append(bucket)
                return release(bucket)

            for skip in (False, True, False):
                model.skip = reference.skip = skip
                optim.zero_grad()
                ref_optim.zero_grad()
                with patch.object(
                    bucket_runtime.BucketRuntime,
                    "free_persistent_storage",
                    recording_release,
                ):
                    output = model(x)
                    reference_output = reference(x)
                    torch.testing.assert_close(output, reference_output)
                    output.sum().backward()
                reference_output.sum().backward()
                optim.step()
                ref_optim.step()
                self.assertTrue(
                    all(
                        buffer.untyped_storage().size() == 0
                        for bucket in buckets
                        for buffer in bucket.persistent_buffers
                    )
                )
            # Skipping layers.1, layers.0's prefetch of it is released.
            self.assertIn(buckets[1], released)
            # Printing resharded buckets reads no freed storage.
            for bucket in buckets:
                repr(bucket)
            torch.cuda.synchronize()

    def test_gradient_bucket_matches_reference(self):
        # With grads allocated in the parameter layout by a pre-backward hook,
        # the reduce-scatter reads that gradient bucket as is, and grads match
        # an unsharded reference: with a param or a whole bucket frozen after
        # the first step, a shared (tied) param, and a reentrant activation
        # checkpoint, whose forward runs without grad so only its recompute
        # allocates the gradient bucket.
        placement_fn = make_bucketed_block_placement_fn(dims=(0,), blocks_per_rank=(1,))
        cases = {
            "plain": (lambda: nn.Sequential(nn.Linear(8, 8), nn.Linear(8, 8)), ["*"]),
            "frozen": (lambda: nn.Sequential(nn.Linear(8, 8), nn.Linear(8, 8)), ["*"]),
            # A whole bucket frozen: its post-backward reduces no grads.
            "frozen_bucket": (
                lambda: nn.Sequential(nn.Linear(8, 8), nn.Linear(8, 8)),
                ["0.*", "1.*"],
            ),
            "tied": (lambda: _TiedNet(8), ["*"]),
            "reentrant_checkpoint": (
                lambda: _ReentrantCheckpointNet(8),
                ["block.*", "head.*"],
            ),
        }
        gradient_bucket_of = BucketedBlockShard._gradient_bucket_of
        with single_rank_cuda_mesh() as mesh:
            for case, (make_model, patterns) in cases.items():
                for reshard_after_forward in (False, True):
                    with self.subTest(
                        case=case, reshard_after_forward=reshard_after_forward
                    ):
                        torch.manual_seed(0)
                        model = make_model()
                        reference = copy.deepcopy(model).cuda()
                        flex_shard(
                            model,
                            buckets=[
                                BucketSpec(
                                    [pattern],
                                    placement_fn=placement_fn,
                                    mesh=mesh,
                                    reshard_after_forward=reshard_after_forward,
                                    pre_backward_hook=alloc_grads_in_param_layout,
                                )
                                for pattern in patterns
                            ],
                        )
                        optim = torch.optim.SGD(model.parameters(), lr=0.1)
                        ref_optim = torch.optim.SGD(reference.parameters(), lr=0.1)
                        reduced_bucket = []

                        def recording(placement, *args):
                            bucket = gradient_bucket_of(placement, *args)
                            reduced_bucket.append(bucket is not None)
                            return bucket

                        with (
                            patch.object(
                                BucketedBlockShard, "_gradient_bucket_of", recording
                            ),
                            warnings.catch_warnings(),
                        ):
                            warnings.simplefilter("error", UserWarning)
                            for step in range(3):
                                if case == "frozen" and step == 1:
                                    model[0].weight.requires_grad_(False)
                                    reference[0].weight.requires_grad_(False)
                                if case == "frozen_bucket" and step == 1:
                                    for param in (
                                        *model[0].parameters(),
                                        *reference[0].parameters(),
                                    ):
                                        param.requires_grad_(False)
                                optim.zero_grad()
                                ref_optim.zero_grad()
                                x = torch.randn(4, 8, device="cuda", requires_grad=True)
                                output = model(x)
                                reference_output = reference(x)
                                torch.testing.assert_close(output, reference_output)
                                output.square().sum().backward()
                                reference_output.square().sum().backward()
                                for param, ref_param in zip(
                                    model.parameters(),
                                    reference.parameters(),
                                    strict=True,
                                ):
                                    torch.testing.assert_close(
                                        param.grad, ref_param.grad
                                    )
                                optim.step()
                                ref_optim.step()
                        self.assertTrue(reduced_bucket)
                        self.assertTrue(all(reduced_bucket), reduced_bucket)

    def test_torch_compile_forward_backward_on_cuda_mesh(self):
        with single_rank_cuda_mesh() as mesh:
            args, model = flex_shard_transformer_model(mesh)

            compiled_model = torch.compile(model, backend="eager", fullgraph=True)

            loss = compiled_model(transformer_inputs(args, device="cuda")).sum()
            loss.backward()

            for param in model.parameters():
                self.assertIsNotNone(param.grad)

            model.set_requires_gradient_sync(False)
            with self.assertRaisesRegex(Exception, "eager-only"):
                compiled_model(transformer_inputs(args, device="cuda"))

    def test_torch_compile_traces_per_bucket_unshards(self):
        # The multi-rank collectives are checked in test_flex_shard_training.
        with single_rank_cuda_mesh() as mesh:
            args, model = flex_shard_transformer_model(mesh)

            graphs = []

            def capture_backend(gm, example_inputs):
                graphs.append(gm)
                return gm.forward

            compiled_model = torch.compile(
                model, backend=capture_backend, fullgraph=True
            )
            compiled_model(transformer_inputs(args, device="cuda")).sum().backward()

            # fullgraph=True must produce exactly one graph with no breaks.
            self.assertEqual(1, len(graphs))
            root = graphs[0]
            top_targets = [str(node.target) for node in root.graph.nodes]

            # Dynamo traces into the bucket forward pre-hook rather than treating
            # it as opaque, so bucket member params are lifted as graph inputs.
            self.assertTrue(
                any("bucket_params" in target for target in top_targets),
                f"no bucket params lifted as graph inputs: {top_targets}",
            )

            # One unshard autograd function per bucket, not one for the whole model.
            unshards = [t for t in top_targets if t == "autograd_function_apply"]
            self.assertEqual(len(model.sharded_bucket_storages), len(unshards))

            # On a 1-rank mesh Shard runs no collectives, as FSDP2 does.
            subgraph_targets = set()
            for _, submodule in root.named_modules():
                if isinstance(submodule, torch.fx.GraphModule):
                    subgraph_targets.update(
                        str(node.target) for node in submodule.graph.nodes
                    )
            self.assertNotIn(
                "_c10d_functional.all_gather_into_tensor", subgraph_targets
            )
            self.assertNotIn("_c10d_functional.reduce_scatter_tensor", subgraph_targets)

    def test_compile_preserves_fp32_output_grad_dtype(self):
        class FP32WeightGrad(torch.autograd.Function):
            @staticmethod
            def forward(ctx, weight):
                ctx.shape = weight.shape
                return weight.float().sum()

            @staticmethod
            def backward(ctx, grad):
                return grad.expand(ctx.shape)

        class WeightGradModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = nn.Parameter(torch.zeros(8, 8, device="cuda"))

            def forward(self):
                return FP32WeightGrad.apply(self.weight) * 1.0001

        for tracing_mode in ("dynamo", "make_fx"):
            with (
                self.subTest(tracing_mode=tracing_mode),
                single_rank_cuda_mesh() as mesh,
            ):
                model = WeightGradModel()
                flex_shard(
                    model,
                    buckets=[
                        BucketSpec(
                            ["*"],
                            placement_fn=per_param_placements,
                            mesh=mesh,
                            mp_policy=MixedPrecisionPolicy(
                                param_dtype=torch.bfloat16,
                                reduce_dtype=torch.float32,
                            ),
                        )
                    ],
                )
                if tracing_mode == "dynamo":
                    torch.compile(model, backend="eager", fullgraph=True)().backward()
                    grad = model.weight.grad
                else:
                    params = dict(model.named_parameters())

                    def forward_backward(params):
                        with _reparametrize_module(model, params):
                            return torch.autograd.grad(model(), tuple(params.values()))

                    graph = make_fx(forward_backward, tracing_mode="fake")(params)
                    (grad,) = graph(params)
                # The FP32 gradient must not round to the BF16 output dtype.
                self.assertEqual(grad, torch.full_like(grad, 1.0001), rtol=0, atol=0)

    def test_torch_compile_frozen_params_do_not_widen_reduce_dtype(self):
        with single_rank_cuda_mesh() as mesh:
            model = nn.Sequential(
                nn.Linear(8, 8, bias=False),
                nn.Linear(8, 8, bias=False),
            ).to(device="cuda", dtype=torch.bfloat16)
            # Explicit None stores the reduced grad in the reduce dtype.
            model[0].weight.grad_dtype = None
            model[1].weight.grad_dtype = torch.float32
            model[1].weight.requires_grad_(False)
            flex_shard_cuda(model, mesh)
            compiled_model = torch.compile(model, backend="eager", fullgraph=True)

            x = torch.ones(2, 8, dtype=torch.bfloat16, device="cuda")
            compiled_model(x).float().sum().backward()

            # Compile backward gets the frozen param's zero grad; like eager,
            # its fp32 grad_dtype does not widen the bucket's bf16.
            params = dict(model.named_parameters())
            self.assertIsNone(params["1.weight"].grad)
            self.assertEqual(params["0.weight"].grad.dtype, torch.bfloat16)


if __name__ == "__main__":
    run_tests()
