# Copyright 2026 Tencent

from copy import deepcopy
from transformers.generation import GenerationMixin
from transformers.utils import ModelOutput
from transformers.models.qwen3.modeling_qwen3 import (Qwen3DecoderLayer, Qwen3ForCausalLM,
                                                      Qwen3Config,
                                                      Optional, Unpack, Union, Cache, TransformersKwargs,
                                                      Qwen3Config, Qwen3PreTrainedModel, check_model_inputs,
                                                      auto_docstring,
                                                      Qwen3RotaryEmbedding, Qwen3RMSNorm, can_return_tuple,
                                                      create_causal_mask, create_sliding_window_causal_mask,
                                                      DynamicCache)
from dataclasses import dataclass
import torch
import torch.nn as nn
import numpy as np


def sinkhorn(x, niter=3, tol=1e-4):
    """Apply Euclidean Sinkhorn normalization to balance matrix rows and columns.

    Args:
        x: Input tensor to normalize.
        niter: Number of Sinkhorn iterations.
        tol: Tolerance for numerical stability.

    Returns:
        Normalized tensor with balanced row and column norms.
    """
    for _ in range(niter):
        x = x / (torch.norm(x, dim=-2, keepdim=True) + tol) * np.sqrt(x.shape[-2] / x.shape[-1])
        x = x / (torch.norm(x, dim=-1, keepdim=True) + tol)
    return x


class Qwen3DecoderLayerWithMemory(Qwen3DecoderLayer):
    """Qwen3 decoder layer with Locas Memory mechanism.

    This layer extends the standard Qwen3DecoderLayer to support external memory
    injection during inference and memory key/gate extraction during training.

    The memory mechanism computes additional hidden states from stored memory
    tensors (key, gate, value) and adds them to the standard MLP output.
    """

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Cache] = None,
        use_cache: Optional[bool] = False,
        memory: Optional[torch.FloatTensor] = None,
        memory_efft_layers: Optional[list[int]] = None,
        cache_position: Optional[torch.LongTensor] = None,
        position_embeddings: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        memorizing: Optional[bool] = False,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass with optional memory injection and extraction.

        Args:
            hidden_states: Input hidden states of shape (batch, seq_len, hidden_size).
            attention_mask: Attention mask for causal attention.
            position_ids: Position indices for rotary embeddings.
            past_key_value: KV cache for incremental decoding.
            use_cache: Whether to return KV cache.
            memory: Memory tensor of shape (batch, memory_size, hidden_size, 3).
            memory_efft_layers: List of layer indices for memory application.
            cache_position: Position indices for cache.
            position_embeddings: Precomputed rotary position embeddings.
            memorizing: If True, extract memory key/gate from activations.
            **kwargs: Additional arguments for attention.

        Returns:
            Tuple of (memory_key, memory_gate, hidden_states).
            memory_key and memory_gate are None when memorizing=False.
        """
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        # Self Attention
        attn_output, _ = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_value=past_key_value,
            use_cache=use_cache,
            cache_position=cache_position,
            position_embeddings=position_embeddings,
            **kwargs,
        )
        hidden_states = residual + attn_output

        # Fully Connected
        residual = hidden_states
        mlp_input_unnormalized = residual

        mlp_input = self.post_attention_layernorm(mlp_input_unnormalized)
        mlp_output = self.mlp(mlp_input)
        hidden_states = residual + mlp_output

        if memorizing:
            with torch.no_grad():
                # TODO(haitaomi): handling TP/PP/SP parallel
                mlp_intermediate = self.mlp.act_fn(self.mlp.gate_proj(mlp_input)) * self.mlp.up_proj(mlp_input)
                activation_importance = mlp_intermediate.abs().mean(dim=1)  # (batch, intermediate_size)
                # Sort by activation magnitude and get indices
                sorted_ = activation_importance.sort(dim=-1, descending=True)  # (batch, intermediate_size)
                sorted_indices = sorted_.indices
                # gate_proj.weight shape: (intermediate_size, hidden_size)
                gate_weight = self.mlp.gate_proj.weight.detach()  # (intermediate_size, hidden_size)
                up_weight = self.mlp.up_proj.weight.detach()  # (intermediate_size, hidden_size)
                # Expand indices for gather: sorted_indices (batch, intermediate_size) -> (batch, intermediate_size, hidden_size)
                expanded_indices = sorted_indices.unsqueeze(-1).expand(-1, -1, gate_weight.shape[-1])
                # Expand weights for gather: (intermediate_size, hidden_size) -> (batch, intermediate_size, hidden_size)
                batch_size = mlp_intermediate.shape[0]
                gate_weight_expanded = gate_weight.unsqueeze(0).expand(batch_size, -1, -1)
                up_weight_expanded = up_weight.unsqueeze(0).expand(batch_size, -1, -1)
                # Extract weights using sorted indices
                memory_key_from_activation = torch.gather(gate_weight_expanded, dim=1,
                                                          index=expanded_indices)  # (batch, intermediate_size, hidden_size)
                memory_gate_from_activation = torch.gather(up_weight_expanded, dim=1,
                                                           index=expanded_indices)  # (batch, intermediate_size, hidden_size)
                memory_key_from_activation = memory_key_from_activation / \
                    memory_key_from_activation.norm(dim=-1, keepdim=True).clamp_min(1.0)
                memory_gate_from_activation = memory_gate_from_activation / \
                    memory_gate_from_activation.norm(dim=-1, keepdim=True).clamp_min(1.0)
        else:
            memory_key_from_activation = None
            memory_gate_from_activation = None

        if memory is not None:
            # TODO(haitaomi): handling TP/PP/SP parallel
            memory = memory.to(self.mlp.gate_proj.weight.dtype)
            if len(memory.shape) == 4:
                memory_query = mlp_input
                memory_key = memory[..., 0]
                memory_key = memory_key / memory_key.norm(dim=-1, keepdim=True).clamp_min(1.0)
                memory_gate = memory[..., 1]
                memory_gate = memory_gate / memory_gate.norm(dim=-1, keepdim=True).clamp_min(1.0)
                memory_value = memory[..., 2]
                memory_value = memory_value / memory_value.norm(dim=-1, keepdim=True).clamp_min(1.0)

                hidden_states_external = self.mlp.act_fn(torch.einsum(
                    "bnd,brd->bnr", memory_query, memory_gate)) * torch.einsum("bnd,brd->bnr", memory_query, memory_key)
                hidden_states_external = torch.einsum(
                    "blr,brd->bld", hidden_states_external, memory_value) / memory_value.shape[1] * self.mlp.down_proj.weight.T.norm(dim=-1).mean()
            else:
                raise NotImplementedError("memory shape not supported")

            hidden_states = hidden_states + hidden_states_external

        return (memory_key_from_activation,
                memory_gate_from_activation,
                hidden_states)


@dataclass
class BaseModelWithMemoryKey(ModelOutput):
    """
    Base class for model's outputs that may also contain a past key/values (to speed up sequential decoding).

    Args:
        last_hidden_state (`torch.FloatTensor` of shape `(batch_size, sequence_length, hidden_size)`):
            Sequence of hidden-states at the output of the last layer of the model.

            If `past_key_values` is used only the last hidden-state of the sequences of shape `(batch_size, 1,
            hidden_size)` is output.
        past_key_values (`Cache`, *optional*, returned when `use_cache=True` is passed or when `config.use_cache=True`):
            It is a [`~cache_utils.Cache`] instance. For more details, see our [kv cache guide](https://huggingface.co/docs/transformers/en/kv_cache).

            Contains pre-computed hidden-states (key and values in the self-attention blocks and optionally if
            `config.is_encoder_decoder=True` in the cross-attention blocks) that can be used (see `past_key_values`
            input) to speed up sequential decoding.
        memory_key (`torch.FloatTensor` of shape `(num_layers, batch_size, sequence_length, hidden_size)`):
            Memory key tensor for Locas Memory.
        memory_gate (`torch.FloatTensor` of shape `(num_layers, batch_size, sequence_length, hidden_size)`):
            Memory gate tensor for Locas Memory.
        hidden_states (`tuple(torch.FloatTensor)`, *optional*, returned when `output_hidden_states=True` is passed or when `config.output_hidden_states=True`):
            Tuple of `torch.FloatTensor` (one for the output of the embeddings + one for the output of each layer) of shape `(batch_size, sequence_length, hidden_size)`.
    """

    last_hidden_state: Optional[torch.FloatTensor] = None
    past_key_values: Optional[Cache] = None
    memory_key: Optional[torch.Tensor] = None
    memory_gate: Optional[torch.Tensor] = None
    activations: Optional[torch.Tensor] = None
    hidden_states: Optional[list[torch.FloatTensor]] = None


@dataclass
class CausalLMOutputWithMemoryKey(ModelOutput):
    """
    Base class for causal language model (or autoregressive) outputs that may also contain a past key/values (to speed up sequential decoding).

    Args:
        loss (`torch.FloatTensor` of shape `(1,)`, *optional*, returned when `labels` is provided):
            Language modeling loss (for next-token prediction).
        logits (`torch.FloatTensor` of shape `(batch_size, sequence_length, config.vocab_size)`):
            Prediction scores (before SoftMax).
        past_key_values (`Cache`, *optional*, returned when `use_cache=True` is passed or when `config.use_cache=True`):
            It is a [`~cache_utils.Cache`] instance. For more details, see our [kv cache guide](https://huggingface.co/docs/transformers/en/kv_cache).
        memory_key (`torch.FloatTensor` of shape `(num_layers, batch_size, sequence_length, hidden_size)`):
            Memory key tensor for Locas Memory.
        hidden_states (`tuple(torch.FloatTensor)`, *optional*, returned when `output_hidden_states=True` is passed or when `config.output_hidden_states=True`):
            Tuple of `torch.FloatTensor` (one for the output of the embeddings + one for the output of each layer) of shape `(batch_size, sequence_length, hidden_size)`.
    """

    loss: Optional[torch.FloatTensor] = None
    logits: Optional[torch.FloatTensor] = None
    past_key_values: Optional[Cache] = None
    memory_key: Optional[torch.Tensor] = None
    memory_gate: Optional[torch.Tensor] = None
    activations: Optional[torch.Tensor] = None
    last_hidden_state: Optional[torch.Tensor] = None
    hidden_states: Optional[list[torch.FloatTensor]] = None


class Qwen3ModelWithMemory(Qwen3PreTrainedModel):
    """Qwen3 model with Locas Memory mechanism.

    This model extends Qwen3PreTrainedModel to support the Locas Memory architecture,
    which enables efficient knowledge injection through external memory tensors.

    The model uses Qwen3DecoderLayerWithMemory layers instead of standard decoder layers,
    allowing memory-augmented computation during the forward pass.
    """

    def __init__(self, config: Qwen3Config):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList(
            [Qwen3DecoderLayerWithMemory(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = Qwen3RotaryEmbedding(config=config)
        self.gradient_checkpointing = False
        self.has_sliding_layers = "sliding_attention" in self.config.layer_types

        # Initialize weights and apply final processing
        self.post_init()

    @check_model_inputs
    @auto_docstring
    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        memory: Optional[torch.FloatTensor] = None,
        memory_efft_layers: Optional[list[int]] = None,
        memorizing: Optional[bool] = False,
        **kwargs: Unpack[TransformersKwargs],
    ) -> BaseModelWithMemoryKey:
        """
        Args:
            memory (`torch.FloatTensor`, *optional*):
                Memory tensor for Locas Memory mechanism. Shape: (num_layers, batch_size, memory_size, hidden_size, 3) or
                (num_layers, memory_size, hidden_size).
            memory_efft_layers (`list[int]`, *optional*):
                List of layer indices where memory should be applied. If None, memory is applied to all layers.
            memorizing (`bool`, *optional*, defaults to `False`):
                Whether the model is in memorizing mode. When True, extracts memory key and gate from activations.
        """
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        if use_cache and past_key_values is None:
            past_key_values = DynamicCache()

        if cache_position is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            cache_position = torch.arange(
                past_seen_tokens, past_seen_tokens + inputs_embeds.shape[1], device=inputs_embeds.device
            )

        if position_ids is None:
            position_ids = cache_position.unsqueeze(0)

        # It may already have been prepared by e.g. `generate`
        if not isinstance(causal_mask_mapping := attention_mask, dict):
            # Prepare mask arguments
            mask_kwargs = {
                "config": self.config,
                "input_embeds": inputs_embeds,
                "attention_mask": attention_mask,
                "cache_position": cache_position,
                "past_key_values": past_key_values,
                "position_ids": position_ids,
            }
            # Create the masks
            causal_mask_mapping = {
                "full_attention": create_causal_mask(**mask_kwargs),
            }
            # The sliding window alternating layers are not always activated depending on the config
            if self.has_sliding_layers:
                causal_mask_mapping["sliding_attention"] = create_sliding_window_causal_mask(**mask_kwargs)

        hidden_states = inputs_embeds

        # create position embeddings to be shared across the decoder layers
        position_embeddings = self.rotary_emb(hidden_states, position_ids)
        memory_keys = []
        memory_gates = []

        all_hidden_state = []
        if memory_efft_layers is None:
            memory_efft_layers = list(range(self.config.num_hidden_layers))

        for decoder_layer_idx, decoder_layer in enumerate(self.layers[: self.config.num_hidden_layers]):
            memory_key, memory_gate, hidden_states = decoder_layer(
                hidden_states,
                attention_mask=causal_mask_mapping[decoder_layer.attention_type],
                position_ids=position_ids,
                past_key_value=past_key_values,
                use_cache=use_cache,
                memory=memory[decoder_layer_idx] if memory is not None and decoder_layer_idx in memory_efft_layers else None,
                memory_efft_layers=memory_efft_layers,
                cache_position=cache_position,
                memorizing=memorizing,
                position_embeddings=position_embeddings,
                **kwargs,
            )
            if use_cache:
                memory_keys.append(memory_key.detach().to(input_ids.device))
                memory_gates.append(memory_gate.detach().to(input_ids.device))
                all_hidden_state.append(hidden_states.to(input_ids.device))

        hidden_states = self.norm(hidden_states)
        return BaseModelWithMemoryKey(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values if use_cache else None,
            memory_key=torch.stack(memory_keys, dim=0) if use_cache else None,
            memory_gate=torch.stack(memory_gates, dim=0) if use_cache else None,
            hidden_states=all_hidden_state if use_cache else None
        )


@auto_docstring(custom_intro=Qwen3ForCausalLM.__doc__)
class Qwen3ForCausalLMWithMemory(Qwen3PreTrainedModel, GenerationMixin):

    """Qwen3 causal language model with Locas Memory mechanism.

    This model extends Qwen3ForCausalLM to support memory-based knowledge injection.
    It provides methods for:
    - memorize(): Extract memory tensors from training data
    - compute_nll(): Compute negative log-likelihood with optional memory
    - to_dense(): Convert memory-augmented model to standard dense Qwen3 model

    The memory mechanism allows storing and retrieving knowledge in a structured way,
    enabling efficient knowledge editing and injection without retraining.
    """

    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}
    _tp_plan = {"lm_head": "colwise_gather_output"}
    _pp_plan = {"lm_head": (["hidden_states"], ["logits"])}

    def __init__(self, config):
        super().__init__(config)
        self.model = Qwen3ModelWithMemory(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        # Initialize weights and apply final processing
        self.post_init()

    def to_dense(self, memory):
        """Convert the memory-augmented model to a standard dense Qwen3ForCausalLM.

        This method creates a new Qwen3ForCausalLM model with expanded intermediate size,
        incorporating the memory tensors directly into the MLP weights. The resulting
        model can be used with standard inference engines like vLLM.

        Args:
            memory: Memory tensor of shape (num_layers, memory_size, hidden_size, 3).

        Returns:
            A standard Qwen3ForCausalLM model with memory weights fused into MLP layers.
        """
        if len(memory.shape) == 5:
            memory = memory[:, 0]

        config = deepcopy(self.config)
        config.intermediate_size = config.intermediate_size + memory.shape[-3]
        new_model = Qwen3ForCausalLM(config=config)
        new_model.model.embed_tokens.weight.data = self.model.embed_tokens.weight.data
        for layer_idx, (target_layer, layer) in enumerate(zip(new_model.model.layers, self.model.layers)):
            target_layer.self_attn.load_state_dict(layer.self_attn.state_dict())
            target_layer.mlp.up_proj.weight.data[0:self.config.intermediate_size] = self.model.layers[layer_idx].mlp.up_proj.weight.data
            target_layer.mlp.up_proj.weight.data[self.config.intermediate_size:] = memory[layer_idx][..., 0]
            target_layer.mlp.gate_proj.weight.data[0:self.config.intermediate_size] = self.model.layers[layer_idx].mlp.gate_proj.weight.data
            target_layer.mlp.gate_proj.weight.data[self.config.intermediate_size:] = memory[layer_idx][..., 1]
            target_layer.mlp.down_proj.weight.data[:,
                                                   0:self.config.intermediate_size] = self.model.layers[layer_idx].mlp.down_proj.weight.data

            # Fusing the \tau factor directly into the extra model weights
            target_layer.mlp.down_proj.weight.data[:, self.config.intermediate_size:] = memory[layer_idx][..., 2].T / memory.shape[-3] * self.model.layers[layer_idx].mlp.down_proj.weight.T.norm(dim=-1).mean()

            target_layer.input_layernorm.load_state_dict(layer.input_layernorm.state_dict())
            target_layer.post_attention_layernorm.load_state_dict(layer.post_attention_layernorm.state_dict())

        new_model.model.norm.load_state_dict(self.model.norm.state_dict())
        new_model.lm_head.load_state_dict(self.lm_head.state_dict())

        return new_model

    def memorize(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        target_mask: Optional[torch.Tensor] = None,
        use_cache: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        memory: Optional[torch.FloatTensor] = None,
        memory_efft_layers: Optional[list[int]] = None,
        memory_init: Optional[str] = "highest",
        logits_to_keep: Union[int, torch.Tensor] = 0,
        keep_top: Optional[int] = None,
        **kwargs: Unpack[TransformersKwargs]
    ):
        """Extract memory tensors from input sequences for knowledge storage.

        This method processes input sequences through the model in memorizing mode,
        extracting memory key and gate tensors from MLP activations. The extracted
        memory can later be used to inject knowledge during inference.

        Args:
            input_ids: Input token IDs to memorize.
            attention_mask: Attention mask for the input.
            position_ids: Position IDs for the input.
            past_key_values: Past key-value cache for incremental decoding.
            inputs_embeds: Pre-computed input embeddings.
            target_mask: Mask for computing weighted loss on specific tokens.
            use_cache: Whether to use KV cache.
            cache_position: Position indices for the cache.
            memory: Existing memory to update (optional).
            memory_efft_layers: Layers where memory should be applied.
            memory_init: Memory initialization strategy. Options:
                - "highest": Use highest-activation neurons (default)
                - "lowest": Use lowest-activation neurons
                - "random": Random initialization
                - "random_index": Randomly permute extracted indices
            logits_to_keep: Number of logits to compute.
            keep_top: Keep only top-k memory entries.
            **kwargs: Additional arguments passed to the model.

        Returns:
            Memory tensor of shape (num_layers, batch_size, memory_size, hidden_size, 3).
        """
        if memory is not None:
            memory = memory.to(self.dtype)

        input_ids = torch.cat(
            [torch.ones_like(input_ids[..., 0:1]) * 151643, input_ids], dim=-1  # <|end_of_text|>
        )

        output = self.forward(input_ids=input_ids, attention_mask=attention_mask,
                              position_ids=position_ids, past_key_values=past_key_values,
                              inputs_embeds=inputs_embeds, use_cache=use_cache, cache_position=cache_position, memorizing=True,
                              memory=memory, memory_efft_layers=memory_efft_layers, logits_to_keep=logits_to_keep, **kwargs)

        labels = input_ids[:, 1:]
        masked_loss = output.logits[:, :-1].to(torch.float32).log_softmax(dim=-
                                                                          1).gather(dim=-1, index=labels.unsqueeze(-1)).squeeze(-1)

        if target_mask is not None:
            masked_loss = (masked_loss * target_mask / target_mask.sum(dim=-
                           1, keepdim=True).clamp_min(1.)).sum(dim=-1).sum()
        else:
            masked_loss = masked_loss.mean(dim=-1).sum()

        memory_key = output.memory_key.to(torch.float32)
        memory_gate = output.memory_gate.to(torch.float32)
        if memory_init == "random":
            memory_key = torch.randn_like(memory_key)
            memory_gate = torch.randn_like(memory_gate)
        elif memory_init == "lowest":
            memory_key = torch.flip(memory_key, dims=[2])
            memory_gate = torch.flip(memory_gate, dims=[2])
        elif memory_init == "random_index":
            memory_index = torch.randperm(memory_key.shape[2])
            memory_key = memory_key[:, :, memory_index]
            memory_gate = memory_gate[:, :, memory_index]

        memory_value = torch.zeros_like(memory_key)

        memory = torch.stack(
            [memory_key, memory_gate, memory_value], dim=-1
        ).contiguous()

        if keep_top is not None:
            return memory[:, :, :keep_top]
        return memory

    def compute_nll(self, input_ids, memory=None, memory_efft_layers=None):
        """Compute negative log-likelihood for input sequences.

        This method computes the per-token negative log-likelihood for the given
        input sequences, optionally using memory-augmented inference.

        Args:
            input_ids: Input token IDs to compute NLL for.
            memory: Optional memory tensor for memory-augmented inference.
            memory_efft_layers: Layers where memory should be applied.

        Returns:
            Tensor of shape (batch_size, sequence_length) containing per-token NLL values.
        """
        if memory is not None:
            memory = memory.to(self.dtype)
        input_ids = torch.cat(
            [torch.ones_like(input_ids[..., 0:1]) * 151643, input_ids], dim=-1
        )
        if len(input_ids.shape) == 1:
            input_ids = input_ids.reshape(1, -1)
        output = self.forward(input_ids=input_ids, memory=memory,
                              memory_efft_layers=memory_efft_layers, use_cache=False)

        labels = input_ids[:, 1:]
        nll = -output.logits[:, :-1].to(torch.float32).log_softmax(dim=-1).gather(dim=-1, index=labels.unsqueeze(
            -1)).squeeze(-1)
        return nll

    @can_return_tuple
    @auto_docstring
    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = True,
        cache_position: Optional[torch.LongTensor] = None,
        memory: Optional[torch.FloatTensor] = None,
        memory_efft_layers: Optional[list[int]] = None,
        memorizing: Optional[bool] = False,
        logits_to_keep: Union[int, torch.Tensor] = 0,
        output_hidden_states: Optional[bool] = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> CausalLMOutputWithMemoryKey:
        """
        Args:
            memory (`torch.FloatTensor`, *optional*):
                Memory tensor for Locas Memory mechanism. Shape: (num_layers, batch_size, memory_size, hidden_size, 3) or
                (num_layers, memory_size, hidden_size).
            memory_efft_layers (`list[int]`, *optional*):
                List of layer indices where memory should be applied. If None, memory is applied to all layers.
        """

        if labels is not None and input_ids is None:
            input_ids = torch.cat(
                [torch.ones_like(labels[..., 0:1]) * 151643, labels], dim=-1
            )[..., :-1]  # 151643 is the default <|endoftext|> token in Qwen3 tokenizer

        outputs: BaseModelWithMemoryKey = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            memory=memory,
            memory_efft_layers=memory_efft_layers,
            memorizing=memorizing,
            use_cache=use_cache,
            cache_position=cache_position,
            **kwargs,
        )

        hidden_states = outputs.last_hidden_state
        # Only compute necessary logits, and do not upcast them to float if we are not computing the loss
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        loss = None

        if output_hidden_states:
            logits = None
        else:
            logits = self.lm_head(hidden_states[:, slice_indices, :])
            if labels is not None:
                loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.config.vocab_size, **kwargs)

        return CausalLMOutputWithMemoryKey(
            last_hidden_state=outputs.last_hidden_state,
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            memory_key=outputs.memory_key,
            memory_gate=outputs.memory_gate,
            hidden_states=outputs.hidden_states
        )


if __name__ == "__main__":
    import torch
    model = Qwen3ForCausalLMWithMemory.from_pretrained("Qwen/Qwen3-0.6B")
    pseudo_tokens = torch.ones((1, 128), dtype=torch.long)
    memory = model.memorize(pseudo_tokens, keep_top=32)
    new_model = model.to_dense(memory)
    from IPython import embed
    embed()
    exit()
