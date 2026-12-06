"""Opt-in pinned GLM MLA overlays for online prefill and decode."""
import hashlib
import importlib.abc
import importlib.machinery
import os
from pathlib import Path
import sys


CORE = "vllm.v1.core.kv_cache_utils"
MLA = "vllm.model_executor.layers.attention.mla_attention"
GROUP = "vllm.v1.attention.backends.mla.index_group"
FLASH = "vllm.v1.attention.backends.mla.flashmla_sparse"
COMMON = "vllm.model_executor.layers.attention.sparse_mla_attention"
CONNECTOR = "benchmarks.vllm_hma_wave_connector"
SCHEDULER = "vllm.v1.core.sched.scheduler"
PINS = {
    CORE: "36cc21acbf82211c51d520bafd20602b066d05bf22a509394d6f5953ded9e51f",
    MLA: "f5c73c6e845ab3b475cba4e570e4e30581a12def93a5dc689e528fc3b114adae",
    GROUP: "c373790146221466a91de219024acbcdc38e960ffb408703e30b161f54a0f68d",
    FLASH: "dcf501fcea5676769db2e85545b7814259a849dc21ff58153af3f375721d145a",
    COMMON: "97804c8a4f30745419a68f3f992855fa7692efecc600b1925ca61b83908598eb",
}


def replace(src, old, new):
    if src.count(old) != 1:
        raise ValueError(f"unexpected GLM overlay anchor {old[:70]!r}")
    return src.replace(old, new)


def patch_source(name, raw, *, runtime="runtime.vllm_glm_layer_runtime"):
    """Patch one pinned module. ``runtime`` provides LayerRegistration,
    stage_at_resident_owner and early_result to the patched modules."""
    if hashlib.sha256(raw).hexdigest() != PINS[name]:
        raise ValueError(f"unexpected vLLM GLM source revision for {name}")
    src = raw.decode("utf-8")
    if name == CORE:
        from benchmarks.vllm_minimax_host import patch
        src = patch(name, raw)
        anchor = "    specs: dict[str, KVCacheSpec] = dict(source_specs)"
        src = replace(src, anchor,
                      "    from runtime.vllm_glm_layer_policy import split_main_specs, hot_units as glm_hot_units\n"
                      "    source_specs = split_main_specs(vllm_config, source_specs, indexer_specs, regular_groups)\n" + anchor)
        begin = src.index("    hot_units: list[list[tuple[str, KVCacheSpec]]] = []")
        end = src.index("    resident_groups: list[KVCacheGroupSpec]", begin)
        src = src[:begin] + "    hot_units = glm_hot_units(vllm_config, host_specs, gpu_block_size)\n\n" + src[end:]
        begin = src.index("    return KVCacheConfig(", src.index("    hot_units = glm_hot_units"))
        end = src.index("\n\ndef _hisparse_gpu_memory_usage(", begin)
        src = (src[:begin] + src[begin:end].replace("    return KVCacheConfig(", "    layout = KVCacheConfig(", 1)
               + "    from runtime.vllm_glm_layer_policy import verify_layout\n"
               "    receipt = verify_layout(vllm_config, layout)\n"
               "    if log_layout:\n"
               "        logger.info('GLM fixed MLA layout %s', receipt)\n"
               "    return layout\n" + src[end:])
        begin = src.index("    outer_model_type =", src.index("def _hisparse_gpu_memory_usage("))
        end = src.index("\n\ndef get_kv_cache_config_from_groups", begin)
        src = (src[:begin] + "    from runtime.vllm_glm_layer_policy import max_request_bytes\n"
               "    return max_request_bytes(vllm_config, kv_cache_groups, _get_hisparse_hma_config)\n"
               + src[end:])
        src = replace(src, "    check_memory = [\n"
                      "        avail_mem - _pool_bytes_per_block(groups) if groups else avail_mem\n",
                      "    from runtime.vllm_glm_layer_policy import reserved_page_bytes\n"
                      "    check_memory = [\n"
                      "        avail_mem - reserved_page_bytes(vllm_config, groups, _get_hisparse_hma_config) if groups else avail_mem\n")
    elif name == MLA:
        src = replace(src,
                      '                extra_impl_args["index_group_builder"] = index_group_builder',
                      '                if self.attn_backend.get_name() != "FLASHMLA_SPARSE":\n'
                      '                    raise ValueError("GLM placement requires the pinned sparse MLA backend")\n'
                      f'                from {runtime} import LayerRegistration\n'
                      '                extra_impl_args["index_group_builder"] = LayerRegistration(index_group_builder, prefix)')
    elif name == COMMON:
        # The pinned SM80 sparse backend may have no dense prefill backend.
        # Build native host staging independently of dense attention capability.
        src = replace(src, "        layer_prefill_backend = attention_layer.prefill_backend",
                      "        self._glm_host_backed = getattr(attention_layer, 'hisparse_cache', None) is not None\n"
                      "        layer_prefill_backend = attention_layer.prefill_backend")
        src = replace(src, "        if num_prefills > 0 and self._prefill_backend is not None:",
                      "        if num_prefills > 0 and (self._prefill_backend is not None or self._glm_host_backed):")
        src = replace(src, "            if self.vllm_config.attention_config.hisparse_config is not None:",
                      "            if self._glm_host_backed:")
        src = replace(src, "            self._prefill_backend.prepare_metadata(prefill)",
                      "            if self._prefill_backend is not None:\n"
                      "                self._prefill_backend.prepare_metadata(prefill)")
    elif name == FLASH:
        begin = src.index("    def _forward_bf16_kv(")
        at = src.index("        index_group = self.index_group\n", begin)
        src = (src[:at] + f"        from {runtime} import stage_at_resident_owner\n"
               "        stage_at_resident_owner(self.index_group, self.index_group_index, topk_indices, attn_metadata)\n"
               + src[at:])
    else:
        src = replace(src,
                      "                if vllm_config is not None\n"
                      "                and vllm_config.attention_config.hisparse_config is not None",
                      "                if self._glm_offloaded")
        begin = src.index("    def convert_decode_logical_to_physical_topk(")
        at = src.index("        num_tokens = logical_topk_indices.shape[0]", begin)
        src = (src[:at] + f"        from {runtime} import early_result\n"
               "        ready = early_result(self, layer_index, logical_topk_indices, attn_metadata, return_valid_counts)\n"
               "        if ready is not None:\n"
               "            return ready\n" + src[at:])
    compile(src, name, "exec")
    return src


class Finder(importlib.abc.MetaPathFinder):
    def __init__(self, fixed):
        self.modules = set(PINS) if fixed else {COMMON}
        if fixed and os.environ.get("VLLM_HMA_SSD_WAVE"):
            self.modules.add(CONNECTOR)
        if os.environ.get("VLLM_GLM_INITIAL_BATCH_GATE") == "1" and os.environ.get("VLLM_GLM_TEACHER_PARITY"):
            self.modules.add(SCHEDULER)

    def find_spec(self, fullname, path=None, target=None):
        if fullname not in self.modules:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if not spec or not spec.origin or not spec.loader:
            raise ImportError(f"missing pinned vLLM module {fullname}")
        original, origin = spec.loader, spec.origin

        class Loader(importlib.abc.Loader):
            def create_module(self, spec):
                return original.create_module(spec)

            def exec_module(self, module):
                if fullname == SCHEDULER:
                    original.exec_module(module)
                    from benchmarks.vllm_glm_teacher_parity import install_initial_batch_gate
                    install_initial_batch_gate(module)
                    return
                if fullname == CONNECTOR:
                    original.exec_module(module)
                    from benchmarks.vllm_glm_layer_pd import install as install_pd
                    install_pd(module)
                    return
                source = patch_source(fullname, Path(origin).read_bytes())
                exec(compile(source, origin, "exec"), module.__dict__)
                if fullname == FLASH and os.environ.get("VLLM_GLM_TEACHER_PARITY"):
                    from benchmarks.vllm_glm_teacher_parity import install_flashmla_sparse
                    install_flashmla_sparse(module)

        spec.loader = Loader()
        return spec


def install():
    from runtime.vllm_glm_layer_policy import policy
    fixed = "VLLM_GLM_LAYER_CONFIG" in os.environ
    if fixed:
        policy()
    if os.environ.get("VLLM_PER_LAYER_CONFIG") or any(name in sys.modules for name in PINS):
        raise ValueError("install one GLM placement before importing vLLM")
    if not any(isinstance(finder, Finder) for finder in sys.meta_path):
        sys.meta_path.insert(0, Finder(fixed))
