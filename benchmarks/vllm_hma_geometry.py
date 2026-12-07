"""Native r29 HMA region geometry for the GLM-5.1 quantized TP8 wave and MiniMax."""
from dataclasses import dataclass
from hashlib import sha256
import argparse
import json
from pathlib import Path


@dataclass(frozen=True)
class Geometry:
    family: str
    layers: int
    index_layers: tuple
    main_width: int
    index_width: int

    @property
    def schema(self):
        return f"vllm-{self.family}-hma-rows-v{2 if self.family == 'glm51' else 1}"

    def keys(self):
        return [(role,i) for i in range(self.layers) for role in ("main","index")
                if role=="main" or i in self.index_layers]


MINIMAX=Geometry("minimax",60,tuple(range(60)),512,256)


def geometry(config):
    def value(k,default=None):
        return config.get(k,default) if isinstance(config,dict) else getattr(config,k,default)
    arch=value("architectures")
    if arch==["MiniMaxM3SparseForConditionalGeneration"]:
        config=value("text_config")
        arch=value("architectures")
        if arch!=["MiniMaxM3SparseForCausalLM"]:
            raise ValueError("invalid MiniMax wrapper text_config architecture")
    if arch==["MiniMaxM3SparseForCausalLM"]:
        dims=tuple(value(k) for k in ("num_hidden_layers","head_dim","num_key_value_heads","hidden_size","num_attention_heads"))
        if dims!=(60,128,4,6144,64):
            raise ValueError(f"unsupported MiniMax text dimensions {dims}")
        return MINIMAX
    if arch==["DeepseekV4ForCausalLM"]:
        from benchmarks.vllm_dsv4_pd import family
        return family(config)
    if arch!=["GlmMoeDsaForCausalLM"]:
        raise ValueError(f"unsupported native HMA architecture {arch}")
    n=value("num_hidden_layers")
    if (n,value("kv_lora_rank"),value("qk_rope_head_dim"),value("index_head_dim"))!=(78,512,64,128):
        raise ValueError("requires GLM-5.1 78-layer MLA 512+64 and 128-D index geometry")
    pattern=value("index_topk_pattern")
    freq=value("index_topk_freq",1)
    offset=value("index_skip_topk_offset",2)
    if not isinstance(freq,int) or freq<=0:
        raise ValueError("invalid native indexer frequency")
    # Mirrors r29 deepseek_v32/attention.py at model construction.
    leaders=tuple(i for i in range(n) if
                  (max(i-offset+1,0)%freq==0 if pattern is None else i>=len(pattern) or pattern[i]!="S"))
    return Geometry("glm51",n,leaders,1152,132)


def live(worker):
    model=getattr(getattr(worker,"vllm_config",None),"model_config",None)
    return geometry(getattr(model,"hf_text_config",None))


def registered_tensor(tensor,field,page_size,geom):
    if field=="index" and tensor.ndim==4:
        if tensor.shape[1]==1:
            tensor=tensor.squeeze(1)
        elif tensor.shape[-2]==1:
            tensor=tensor.squeeze(-2)
    width=geom.main_width if field=="main" else geom.index_width
    if tensor.ndim<2 or tensor[0].numel()*tensor.element_size()!=width*page_size:
        raise ValueError(f"unsupported {geom.family} {field} row width")
    if tensor.ndim>2 and tensor.shape[1]!=page_size:
        raise ValueError("unsupported native token axis")
    if geom.family=="glm51" and str(tensor.dtype)!=("torch.bfloat16" if field=="main" else "torch.uint8"):
        raise ValueError("GLM requires BF16 MLA and native E4M3+FP32 scale index bytes")
    return tensor,width


def from_model(path):
    file=Path(path)/"config.json"
    return geometry(json.loads(file.read_bytes()))


GLM_PINS={
    "models/deepseek_v32/common/kernels.py":"329977d761cad6418d8addd6cd02dc290023b36db32bd3c739e71d1f6ec8a7ce",
    "models/deepseek_v32/attention.py":"924143560a4ec942e9e44c1ad201c639672b015398ed3d0880db11bdf37d1465",
    "models/deepseek_v32/nvidia/model.py":"7c375b11c5d34557b92fc72a7255bef1956da26d106c3bdba53981dd1a636b3c",
    "model_executor/layers/sparse_attn_indexer.py":"9d5309075fe833dad59d1fe63a9105dd1867870701ff001e90fd067ca35561df",
}


def pin_glm_sources(root):
    for name,expected in GLM_PINS.items():
        if sha256((root/name).read_bytes()).hexdigest()!=expected:
            raise ValueError("different GLM loader/indexer source: "+name)


def preflight(model, *, metadata_only=False):
    cfg=json.loads((model/"config.json").read_bytes())
    g=geometry(cfg)
    if g.family!="glm51":
        raise ValueError("not GLM-5.1 DSA")
    quant=cfg.get("quantization_config") or {}
    if not quant.get("quant_method"):
        raise ValueError("missing quantized checkpoint configuration")
    weights=json.loads((model/"model.safetensors.index.json").read_bytes())["weight_map"]
    # The cyankiwi AWQ calibration is stored in compressed-tensors pack-quantized format.
    # Native r29 fuses both pairs after loading the component names.
    ignored=set(quant.get("ignore",()))
    groups=list(quant.get("config_groups",{}).values())
    if (quant["quant_method"]!="compressed-tensors" or len(groups)!=1
            or groups[0].get("format")!="pack-quantized"
            or groups[0]["weights"].get("num_bits")!=4 or groups[0]["weights"].get("group_size")!=32):
        raise ValueError("expected deployed compressed-tensors W4 group32 packing")
    def verify_linear(prefix):
        suffixes=("weight",) if prefix in ignored else ("weight_packed","weight_scale","weight_shape")
        for suffix in suffixes:
            if prefix+"."+suffix not in weights:
                raise ValueError("missing checkpoint tensor "+prefix+"."+suffix)
        return suffixes==("weight",)
    for layer in range(g.layers):
        prefix=f"model.layers.{layer}.self_attn."
        if verify_linear(prefix+"q_a_proj")!=verify_linear(prefix+"kv_a_proj_with_mqa"):
            raise ValueError("mixed quantization in native fused_qkv_a_proj")
        verify_linear(prefix+"kv_b_proj")
        if layer in g.index_layers:
            if verify_linear(prefix+"indexer.wk")!=verify_linear(prefix+"indexer.weights_proj"):
                raise ValueError("mixed quantization in native wk_weights_proj")
            verify_linear(prefix+"indexer.wq_b")
    routed=0
    for layer in range(cfg["first_k_dense_replace"],g.layers):
        for expert in range(cfg["n_routed_experts"]):
            prefix=f"model.layers.{layer}.mlp.experts.{expert}."
            for proj in ("up_proj","gate_proj","down_proj"):
                verify_linear(prefix+proj)
            routed+=1
    if cfg.get("num_nextn_predict_layers") and not any(".layers.78." in k for k in weights):
        mtp="configured draft weights absent; target-only decode"
    else:
        mtp="target-only decode"
    shards={name for name in weights.values()}
    absent=[s for s in shards if not (model/s).is_file()]
    if absent and not metadata_only:
        raise ValueError(f"{len(absent)} indexed weight shards absent")
    return dict(family=g.family,layers=g.layers,index_leaders=g.index_layers,rank_regions=len(g.keys()),
                main_bf16_bytes=g.main_width,index_e4m3_plus_f32_bytes=g.index_width,
                quant_method=quant["quant_method"],group_size=32,routed_expert_instances=routed,mtp=mtp,weight_shards=len(shards),absent_shards=len(absent),gpu_loader_verified=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",required=True,type=Path)
    p.add_argument("--vllm-root",type=Path)
    p.add_argument("--metadata-only",action="store_true")
    args=p.parse_args()
    if args.vllm_root:
        pin_glm_sources(args.vllm_root)
    print(json.dumps(preflight(args.model,metadata_only=args.metadata_only),indent=2))
