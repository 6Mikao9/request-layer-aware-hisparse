"""Model metadata used by native HMA CPU fixtures."""


def minimax_config():
    return dict(architectures=["MiniMaxM3SparseForConditionalGeneration"],
                text_config=dict(architectures=["MiniMaxM3SparseForCausalLM"],num_hidden_layers=60,
                                 head_dim=128,num_key_value_heads=4,hidden_size=6144,num_attention_heads=64))
