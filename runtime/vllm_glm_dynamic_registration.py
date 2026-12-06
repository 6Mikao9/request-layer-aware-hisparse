"""Dynamic GLM index-group registration (fork step 3 skeleton).

Static GLM binds a layer to one (owner, hot) conversion at registration time.
The dynamic layout allocates both resident and hot views for every layer, so a
layer can keep one cache handle and switch its route flag when the gear moves.
This class is the registration-side counterpart of that design.
"""
import os

from runtime.vllm_glm_layer_policy import check_config


class DynamicLayerRegistration:
    def __init__(self, backbone, prefix):
        self.backbone = backbone
        self.prefix = prefix

    def register_layer(self, is_index_producing_layer, cfg, **kwargs):
        from vllm.v1.attention.backends.mla.index_group import SparseMLAIndexGroupBuilder

        from runtime.vllm_glm_dynamic_config import load_config

        static = check_config(cfg)
        plan, owners = static
        layer = plan.layer_id(self.prefix)
        owner = owners[layer]
        if is_index_producing_layer != (layer == owner):
            raise ValueError(f"runtime selector disagrees with checkpoint at {self.prefix}")
        dynamic = load_config()
        if layer not in dynamic["layer_order"]:
            raise ValueError("dynamic order does not contain this model layer")
        groups = getattr(self.backbone, "_glm_dynamic_groups", None)
        if groups is None:
            groups = self.backbone._glm_dynamic_groups = {}
        if owner not in groups:
            groups[owner] = SparseMLAIndexGroupBuilder(
                self.backbone.logical_topk_indices, self.backbone.max_decode_rows)
            groups[owner]._glm_dynamic_owner = owner
        builder = groups[owner]
        group, idx = builder.register_layer(
            is_index_producing_layer, cfg, **kwargs)
        offloaded_owners = {owners[l] for l in dynamic["layer_order"][:int(dynamic["tiers"][0])]}
        group._glm_offloaded = owner in offloaded_owners
        group._glm_dynamic_owner = owner
        return group, idx
