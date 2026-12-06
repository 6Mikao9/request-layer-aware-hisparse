"""Preserve logical index ownership while separating resident and host-backed MLA."""
import os

from runtime.vllm_glm_layer_policy import check_config


def side_mode():
    """0 stages natively, 1 moves the follower gathers to the side stream, 2 moves their resolve there too."""
    value = os.environ.get("VLLM_GLM_SIDESTREAM", "0")
    if value not in ("0", "1", "2"):
        raise ValueError("VLLM_GLM_SIDESTREAM must be 0, 1 or 2")
    return int(value)


class FollowerPrefetch:
    """Resolve once and wait separately at each attention consumer."""

    def __init__(self, cuda, stream, side_resolve=False):
        self.cuda = cuda
        self.stream = stream
        self.side_resolve = side_resolve
        self.plan_ready = cuda.Event()
        self.layer_ready = []
        self.remaining = 0
        self.indices = None
        self.counts = None

    def register_consumer(self):
        self.layer_ready.append(self.cuda.Event())

    def submit(self, group, topk, metadata):
        if self.remaining or len(group.caches) != len(self.layer_ready):
            raise RuntimeError("GLM follower prefetch plan was not fully consumed")
        leader = group.cache(0)
        runtime = leader.runtime
        if leader.source_block_table is None or runtime.hot.block_size != metadata.block_size:
            raise RuntimeError("GLM follower prefetch needs a bound native KV layout")
        rows = runtime._step_rows(topk.shape[0])

        def resolve():
            runtime._resolve_residency(
                resident=leader,
                req_id_per_token=group.request_ids[:topk.shape[0]],
                block_table=leader.source_block_table,
                topk_indices=topk,
                block_size=metadata.block_size,
                source_block_size=metadata.block_size,
                return_valid_counts=True,
                shared_rows=rows,
            )

        if not self.side_resolve:
            resolve()
        shared = runtime.index_group.shared_topk
        self.indices = shared.physical_topk_indices[rows]
        self.counts = shared.valid_topk_counts[rows]
        self.plan_ready.record(self.cuda.current_stream(runtime.device))
        with self.cuda.stream(self.stream):
            self.stream.wait_event(self.plan_ready)
            if self.side_resolve:
                # The resolve reads the owner's Top-K and this group's slot state.
                # The compute stream next writes them at the next owner's indexer
                # and in the post-forward invalidation. Both follow the waits of
                # this group's consumers, which follow the resolve on this stream.
                resolve()
            for cache, ready in zip(group.caches, self.layer_ready):
                cache.runtime._swap_rows(rows)
                ready.record(self.stream)
        self.remaining = len(self.layer_ready)

    def consume(self, index, device, rows, return_valid_counts):
        if not self.remaining or index != len(self.layer_ready) - self.remaining:
            raise RuntimeError("GLM follower consumed a stale or out-of-order prefetch plan")
        if self.indices.shape[0] != rows:
            raise RuntimeError("GLM follower batch changed after resolving its prefetch plan")
        self.cuda.current_stream(device).wait_event(self.layer_ready[index])
        result = (self.indices, self.counts) if return_valid_counts else self.indices
        self.remaining -= 1
        if not self.remaining:
            # The next resolve follows the waits and attention consumers on
            # the compute stream. The backing workspace is persistent.
            self.indices = self.counts = None
        return result


class LayerRegistration:
    def __init__(self, backbone, prefix):
        self.backbone = backbone
        self.prefix = prefix

    def register_layer(self, is_index_producing_layer, cfg, **kwargs):
        from vllm.v1.attention.backends.mla.index_group import SparseMLAIndexGroupBuilder

        plan, owners = check_config(cfg)
        layer = plan.layer_id(self.prefix)
        owner = owners[layer]
        hot = layer in plan.hot
        if is_index_producing_layer != (layer == owner):
            raise ValueError(f"runtime selector disagrees with checkpoint at {self.prefix}")
        groups = getattr(self.backbone, "_glm_layer_groups", None)
        if groups is None:
            groups = self.backbone._glm_layer_groups = {}
        if (owner, hot) not in groups:
            groups[owner, hot] = SparseMLAIndexGroupBuilder(
                self.backbone.logical_topk_indices, self.backbone.max_decode_rows)
            groups[owner, hot]._glm_offloaded = hot
        builder = groups[owner, hot]
        group, idx = builder.register_layer(is_index_producing_layer, cfg, **kwargs)
        if layer != owner and (owner, owner in plan.hot) not in groups:
            raise ValueError("GLM follower registered before its logical owner")
        # One resident physical conversion per owner, one distinct offloaded
        # physical conversion per owner. Both read the model's actual index buffer.
        if hot and owner not in plan.hot:
            leader = groups[owner, False].current_group
            leader._glm_hot_followers = group
            group._glm_resident_owner = True
            mode = side_mode()
            if mode:
                from torch import cuda

                if not hasattr(self.backbone, "_glm_decode_stream"):
                    device = group.cache(0).runtime.device
                    self.backbone._glm_decode_stream = cuda.Stream(device=device)
                if not hasattr(group, "_glm_prefetch"):
                    group._glm_prefetch = FollowerPrefetch(cuda, self.backbone._glm_decode_stream, mode == 2)
                group._glm_prefetch.register_consumer()
        return group, idx


def pure_single_decode(metadata):
    return (metadata.num_decode_tokens > 0
            and metadata.num_decode_tokens == metadata.num_actual_tokens
            and metadata.decode_max_query_len == 1)


def stage_at_resident_owner(group, idx, topk, metadata):
    followers = getattr(group, "_glm_hot_followers", None)
    if followers is None or idx != 0 or not pure_single_decode(metadata):
        return
    rows = metadata.num_decode_tokens
    followers.prepare_for_batch(0, metadata)
    prefetch = getattr(followers, "_glm_prefetch", None)
    if prefetch is not None:
        prefetch.submit(followers, topk[:rows], metadata)
        return
    # Use the follower's *own* bound host/resident/hot block tables. Its native
    # resolver issues a single plan and gathers bytes into each follower's view.
    # A resolve before the owner indexer produces topk would read the previous tick.
    followers.convert_logical_to_physical_topk(
        0, topk[:rows], metadata, block_stride_rows=None, return_valid_counts=True,
        req_id_per_token=followers.request_ids[:rows])
    # Some metadata versions omit num_reqs. Native then stages only its leader.
    # The other physical layers still need their rows before the first consumer.
    for cache in followers.caches[1:]:
        if not cache.runtime._swap_staged:
            cache.runtime._stage_this_layer(slice(0, rows))
    followers._glm_early_ready = True


def early_result(group, idx, topk, metadata, return_valid_counts):
    if not getattr(group, "_glm_resident_owner", False) or not pure_single_decode(metadata):
        return None
    prefetch = getattr(group, "_glm_prefetch", None)
    if prefetch is not None:
        return prefetch.consume(idx, group.cache(idx).runtime.device, topk.shape[0], return_valid_counts)
    if idx != 0:
        return None
    if not getattr(group, "_glm_early_ready", False):
        raise RuntimeError("resident GLM owner did not stage this follower group")
    group._glm_early_ready = False
    # GPU buffers are filled inside the captured graph at the resident owner's
    # landmark. Views only. Never resolve a second time at the first follower.
    state = group.cache(0).runtime.index_group.shared_topk
    rows = topk.shape[0]
    physical = state.physical_topk_indices[:rows]
    return (physical, state.valid_topk_counts[:rows]) if return_valid_counts else physical
