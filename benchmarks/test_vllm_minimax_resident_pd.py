import json
from dataclasses import replace
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from benchmarks.vllm_hma_geometry import MINIMAX
from benchmarks.vllm_hma_ssd import Identity, capture, digest
from benchmarks.vllm_minimax_resident_pd import (
    export_source_layout, install_plain_admission_guard, plain_regions,
    resident_command, transfer_plain, validate_source_layout,
)
from benchmarks.vllm_test_geometry_fixtures import minimax_config


def geometry():
    layers, tensors, native_specs, source_layout = [], {}, {}, []
    specs = {
        "main": type("FullAttentionSpec", (), {}),
        "index": type("MLAAttentionSpec", (), {}),
    }
    for group, field in enumerate(("main", "index")):
        names = []
        for layer in range(60):
            channels = 256 if field == "main" else 128
            name = f"model.layers.{layer}.self_attn.{field}"
            names.append(name)
            spec = specs[field]()
            spec.head_size = spec.head_size_v = spec.block_size = 128
            spec.num_kv_heads = 1
            spec.cache_role = NS(value="indexer")
            spec.dtype = torch.bfloat16
            native_specs[field] = spec
            # Guard the real token axis of standard vLLM [block, head, token, content].
            tensors[name] = torch.zeros((3, 1, 128, channels), dtype=torch.bfloat16)
            source_layout.append([group, [field, layer], name, 128, channels * 2, "torch.bfloat16",
                                  [128, channels], [128 * channels, channels, 1]])
        layers.append(NS(role=NS(value="default"), kv_cache_spec=native_specs[field], layer_names=names))
    worker = NS(vllm_config=NS(attention_config=NS(hisparse_config=None),
                              parallel_config=NS(tensor_parallel_size=4)),
                kv_cache_config=NS(kv_cache_groups=layers, hisparse_host_num_blocks=None),
                compilation_config=NS(static_forward_context={name:NS(hisparse_cache=None) for name in tensors}),
                kernel_block_sizes=[128, 128])
    return worker, tensors, layout_digest(source_layout), source_layout


def layout_digest(layout):
    return digest(json.dumps(layout,separators=(",",":")).encode())


def test_cpu_bridge_checks_both_layouts_and_retains_rank_payload(tmp_path):
    worker, tensors, source_sha, layout = geometry()
    ident = Identity("a"*64,"b"*64,source_sha,"c"*64,130,5,4)
    regions, destination_sha = plain_regions(worker,tensors,[[2,1],[1,2]],130)
    assert destination_sha != source_sha
    data = {}
    for field, layer in MINIMAX.keys():
        width = MINIMAX.main_width if field=="main" else MINIMAX.index_width
        values = np.repeat(np.arange(130,dtype=np.uint8)[:,None],width,axis=1)
        data[(field,layer)] = values,np.arange(130)
    capture(tmp_path,ident,2,data)
    transfer_plain(tmp_path,ident,2,regions,layout)
    for key, (view, rows) in regions.items():
        np.testing.assert_array_equal(view[rows],data[key][0])
    with pytest.raises(ValueError,match="sealed TP4"):
        validate_source_layout(layout,replace(ident,runtime_layout_sha256="1"*64))
    with pytest.raises(ValueError,match="aliased"):
        plain_regions(worker,tensors,[[2,2],[1,2]],130)
    worker.vllm_config.attention_config.hisparse_config = {}
    with pytest.raises(ValueError,match="HiSparse disabled"):
        plain_regions(worker,tensors,[[2,1],[1,2]],130)


def test_resident_command_preserves_native_backend_and_removes_only_hisparse(tmp_path):
    model=tmp_path/"model"
    cmd=resident_command(["python","-m","vllm","serve","original","--attention-config",
                          '{"hisparse_config":{"host_pool_gib":16},"backend":"TRITON_ATTN"}',
                          "--gpu-memory-utilization","0.94"],model,8,15000)
    assert json.loads(cmd[cmd.index("--attention-config")+1])=={"backend":"TRITON_ATTN"}
    assert cmd[cmd.index("--gpu-memory-utilization")+1]=="0.94"
    assert cmd[cmd.index("--tensor-parallel-size")+1]=="4"
    compilation=json.loads(cmd[cmd.index("--compilation-config")+1])
    assert compilation["cudagraph_mode"]=="FULL_DECODE_ONLY"
    assert compilation["max_cudagraph_capture_size"]==8
    assert json.loads(cmd[cmd.index("--kv-transfer-config")+1])["kv_connector"]=="MiniMaxResidentSSDConnector"


def test_fixed_cohort_admission_fails_only_on_marked_async_external_no_fit():
    class Manager:
        def allocate_slots(self,request,num_new_tokens,**kwargs):
            return request.result

    install_plain_admission_guard(Manager)
    wrapper=Manager.allocate_slots
    install_plain_admission_guard(Manager)
    assert Manager.allocate_slots is wrapper
    manager=Manager()
    config=dict(delay_cache_blocks=True,num_external_computed_tokens=128)
    request=NS(result=None,_minimax_plain_ssd_import=True)
    with pytest.raises(ValueError,match="does not fit"):
        manager.allocate_slots(request,0,**config)
    request.result=object()
    assert manager.allocate_slots(request,0,**config) is request.result
    request.result=None
    assert manager.allocate_slots(request,1,delay_cache_blocks=False,num_external_computed_tokens=128) is None
    assert manager.allocate_slots(request,1,delay_cache_blocks=True,num_external_computed_tokens=0) is None
    assert manager.allocate_slots(NS(result=None),0,**config) is None


def test_exports_only_a_matching_metadata_witness(tmp_path):
    worker,tensors,expected,layout=geometry()
    worker.vllm_config.model_config=NS(hf_text_config=minimax_config())
    worker.vllm_config.attention_config.hisparse_config={}
    worker.block_tables=NS(kernel_block_sizes=[128,128])
    main,index=worker.kv_cache_config.kv_cache_groups
    main.kv_cache_spec=type("HiSparseResidentSpec",(),{})()
    index.role.value="hisparse_indexer"
    tensors={name:tensor.squeeze(1) for name,tensor in tensors.items()}
    output=tmp_path/"source-layout.json"
    with pytest.raises(ValueError,match="sealed TP4"):
        export_source_layout(worker,tensors,output,"0"*64)
    assert not output.exists()
    assert export_source_layout(worker,tensors,output,expected)==expected
    assert json.loads(output.read_bytes())==layout
    with pytest.raises(FileExistsError):
        export_source_layout(worker,tensors,output,expected)
