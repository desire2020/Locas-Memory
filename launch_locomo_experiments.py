# Copyright 2026 Tencent

import argparse
import re
import regex
import string
import torch
import numpy as np

from typing import Dict, List, Optional, Tuple, Any
from collections import Counter
from nltk.stem import PorterStemmer
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

from models.modeling_qwen3_locas import Qwen3ForCausalLMWithMemory
from transformers import AutoTokenizer
from torch.optim import AdamW

from collections import defaultdict
from huggingface_hub import login
from datasets import load_dataset

your_token = open("./hf_token", "r").readline().strip()
login(token=your_token)

# Global variable to cache the loaded dataset
_locomo_dataset = None


# ============================================================
# Evaluation utility functions
# ============================================================

def normalize_answer(s):
    """Text normalization function"""
    s = s.replace(',', "")
    def remove_articles(text):
        return regex.sub(r'\b(a|an|the|and)\b', ' ', text)
    def white_space_fix(text):
        return ' '.join(text.split())
    def remove_punc(text):
        exclude = set(string.punctuation)
        return ''.join(ch for ch in text if ch not in exclude)
    def lower(text):
        return text.lower()
    return white_space_fix(remove_articles(remove_punc(lower(s))))


def f1_score_single(prediction, ground_truth):
    """Single-answer F1 score computation"""
    ps = PorterStemmer()
    prediction_tokens = [ps.stem(w) for w in normalize_answer(prediction).split()]
    ground_truth_tokens = [ps.stem(w) for w in normalize_answer(ground_truth).split()]

    if len(prediction_tokens) == 0 or len(ground_truth_tokens) == 0:
        return 0.0

    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = 1.0 * num_same / len(prediction_tokens)
    recall = 1.0 * num_same / len(ground_truth_tokens)
    f1 = (2 * precision * recall) / (precision + recall)
    return f1


def f1_multi(prediction, ground_truth):
    """Multi-answer F1 score computation"""
    predictions = [p.strip() for p in prediction.split(',')]
    ground_truths = [g.strip() for g in ground_truth.split(',')]
    return np.mean([max([f1_score_single(pred, gt) for pred in predictions]) for gt in ground_truths])


def F1_response(generated, reference):
    """
    Compute F1 score between generated text and reference text.

    Args:
        generated (str): Model-generated text
        reference (str): Reference text (single answer or multiple comma-separated answers)

    Returns:
        float: F1 score in range [0, 1]
    """
    if ',' in reference:
        return f1_multi(generated, reference)
    else:
        return f1_score_single(generated, reference)


def compute_exact_match(prediction: str, ground_truth: str) -> float:
    """Compute Exact Match score"""
    return float(normalize_answer(prediction) == normalize_answer(ground_truth))


def compute_bleu1(generated, reference):
    """
    Compute BLEU-1 score.

    Args:
        generated (str): Model-generated text
        reference (str): Reference text

    Returns:
        float: BLEU-1 score in range [0, 1]
    """
    # Normalize and tokenize
    gen_tokens = normalize_answer(generated).split()
    ref_tokens = normalize_answer(reference).split()

    if len(gen_tokens) == 0 or len(ref_tokens) == 0:
        return 0.0

    # Use smoothing function to avoid zero scores
    smoothie = SmoothingFunction().method1
    # BLEU-1 only uses 1-gram
    bleu1 = sentence_bleu([ref_tokens], gen_tokens, weights=(1.0, 0, 0, 0), smoothing_function=smoothie)
    return bleu1


def str2bool(v: str) -> bool:
    """Convert string to boolean for argparse."""
    if isinstance(v, bool):
        return v
    if v.lower() in ("yes", "true", "t", "y", "1"):
        return True
    elif v.lower() in ("no", "false", "f", "n", "0"):
        return False
    else:
        raise argparse.ArgumentTypeError(f"Boolean value expected, got {v}")


def load_locomo_dataset(
    dataset_name: str = "desire2020/locomo-serialized",
    cache_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Load the LoCoMo serialized dataset from Hugging Face.
    
    Args:
        dataset_name: The Hugging Face dataset identifier
        cache_dir: Optional cache directory for the dataset
        
    Returns:
        The loaded dataset dictionary with all splits
    """
    global _locomo_dataset
    
    if _locomo_dataset is not None:
        return _locomo_dataset
    
    print(f"Loading dataset: {dataset_name}")
    _locomo_dataset = load_dataset(dataset_name, cache_dir=cache_dir)
    print(f"Dataset loaded. Available splits: {list(_locomo_dataset.keys())}")
    
    return _locomo_dataset


def split_conversations_by_date(context: str) -> Tuple[str, List[str]]:
    """
    Split the context by "DATE:" delimiter to extract separate conversations.
    
    The context typically has the following structure:
    "Below is a conversation between two people: Caroline and Melanie. 
    The conversation takes place over multiple days...
    
    DATE: 1:56 pm on 8 May, 2023
    [conversation content]
    DATE: 1:14 pm on 25 May, 2023
    [conversation content]
    ..."
    
    Args:
        context: The full context string containing preamble and conversations
        
    Returns:
        preamble: The text before the first "DATE:" occurrence
        conversations: List of conversation strings, each starting with "DATE: ..."
    """
    # Find the first occurrence of "DATE:"
    first_date_match = re.search(r'\bDATE:', context)
    
    if not first_date_match:
        # No DATE: found, return the entire context as preamble
        return context.strip(), []
    
    first_date_pos = first_date_match.start()
    preamble = context[:first_date_pos].strip()
    
    # Split the remaining text by "DATE:" while keeping the delimiter
    remaining_text = context[first_date_pos:]
    
    # Use regex to split but keep the delimiter
    # Pattern matches "DATE:" followed by content until the next "DATE:" or end
    conversations = []
    pattern = r'(DATE:.*?)(?=DATE:|$)'
    matches = re.findall(pattern, remaining_text, re.DOTALL)
    
    for match in matches:
        conv = match.strip()
        if conv:
            conversations.append(conv)
    
    return preamble, conversations


def build_preamble_prefixed_conversations(preamble: str, conversations: List[str]) -> List[str]:
    """
    Build a list of complete conversations by prepending the preamble to each conversation.
    
    This creates independent, self-contained conversation contexts where each one
    includes the original preamble (instruction/prompt) followed by a single
    dated conversation segment.
    
    Args:
        preamble: The shared preamble text (instructions, character descriptions, etc.)
        conversations: List of conversation strings (each starting with "DATE: ...")
        
    Returns:
        prefixed_conversations: List of complete conversation strings with preamble prepended
    """
    prefixed_conversations = []
    
    for conv in conversations:
        # Combine preamble with conversation, adding double newline for separation
        prefixed_conv = f"{preamble}\n\n{conv}"
        prefixed_conversations.append(prefixed_conv)
    
    return prefixed_conversations


def get_context_preprocessed(sample: Dict[str, Any]) -> str:
    """
    Get the preprocessed context directly from the dataset sample.
    
    Args:
        sample: A single sample from the LoCoMo dataset
        
    Returns:
        The preprocessed context string
    """
    # The dataset may store context in different field names
    # Try common field names
    for field in ["context", "text", "input", "passage"]:
        if field in sample and isinstance(sample[field], str):
            return sample[field]
    
    raise ValueError(f"Cannot find context field in sample. Available keys: {list(sample.keys())}")


def load_locomo_question_groups(
    dataset=None,
    split: str = "test",
    context_mode: str = "preprocessed",
) -> List[Dict[str, Any]]:
    """
    Load question groups from the LoCoMo dataset with two context management modes.
    
    Args:
        dataset: Pre-loaded dataset object. If None, loads the dataset automatically.
        split: Dataset split name (e.g., "train", "test", "validation")
        context_mode: Context management mode:
            - "preprocessed": Use the original preprocessed context directly
            - "date_split": Split by "DATE:" and prepend preamble to each conversation
        
    Returns:
        question_groups: List of dictionaries containing:
            - For "preprocessed" mode: {"context": str, "questions": ..., "answers": ...}
            - For "date_split" mode: {
                "context": str,  # Full original context
                "preamble": str,  # Extracted preamble
                "conversations": List[str],  # Split conversations without preamble
                "prefixed_conversations": List[str],  # Each conversation with preamble
                "questions": ...,
                "answers": ...
              }
    """
    if dataset is None:
        dataset = load_locomo_dataset()
    
    # Check if the requested split exists
    if split in dataset:
        data_split = dataset[split]
    else:
        available_splits = list(dataset.keys())
        print(f"Warning: split '{split}' not found. Available splits: {available_splits}")
        data_split = dataset[available_splits[0]]
    
    question_groups = []
    
    for sample in data_split:
        group = {
            "raw_sample": sample,
        }
        
        if context_mode == "preprocessed":
            # Mode 1: Use preprocessed context directly
            group["context"] = get_context_preprocessed(sample)
            group["context_type"] = "preprocessed"
            
        elif context_mode == "date_split":
            # Mode 2: Split by DATE: and prepend preamble to each conversation
            full_context = get_context_preprocessed(sample)
            preamble, conversations = split_conversations_by_date(full_context)
            prefixed_conversations = build_preamble_prefixed_conversations(preamble, conversations)
            
            group["context"] = full_context  # Keep full context as backup
            group["preamble"] = preamble
            group["conversations"] = conversations  # Split results without preamble
            group["prefixed_conversations"] = prefixed_conversations  # With preamble prepended
            group["context_type"] = "date_split"
            
        else:
            raise ValueError(f"Unknown context_mode: {context_mode}. Options: 'preprocessed', 'date_split'")
        
        # Preserve question and answer fields
        for field in ["questions", "answers", "question", "answer", "qa"]:
            if field in sample:
                group[field] = sample[field]
        
        question_groups.append(group)
    
    return question_groups


def _build_whole_layer_device_map(
    model_name: str,
    torch_dtype: torch.dtype,
    cache_dir: str,
) -> Dict[str, int]:
    """Build a custom device_map ensuring all parameters of each layer reside on the same GPU.

    Allocation strategy (balanced distribution):
      1. Use config to compute per-layer parameter count (Attention + MLP + LayerNorm x 2).
      2. embed_tokens and rotary_emb are pinned to GPU-0; norm and lm_head are pinned to the last GPU.
      3. After deducting VRAM usage of fixed components, distribute decoder layers
         across all GPUs proportionally to their remaining available VRAM.
         All sub-modules of each layer share the same device and are never split.

    Returns:
        device_map: A dict like {"model.embed_tokens": 0, "model.layers.0": 0, ...}
    """
    from transformers import AutoConfig

    num_gpus = torch.cuda.device_count()
    assert num_gpus > 0, "No CUDA GPU available, cannot build device_map."

    config = AutoConfig.from_pretrained(model_name, cache_dir=cache_dir, trust_remote_code=True)
    num_layers = config.num_hidden_layers
    hidden_size = config.hidden_size
    intermediate_size = config.intermediate_size
    num_heads = config.num_attention_heads
    num_kv_heads = getattr(config, "num_key_value_heads", num_heads)
    head_dim = hidden_size // num_heads
    vocab_size = config.vocab_size

    # ---- Estimate parameter count per component (in number of elements) ----
    # Attention: q_proj + k_proj + v_proj + o_proj
    attn_params = (
        hidden_size * (num_heads * head_dim)       # q_proj
        + hidden_size * (num_kv_heads * head_dim)  # k_proj
        + hidden_size * (num_kv_heads * head_dim)  # v_proj
        + (num_heads * head_dim) * hidden_size      # o_proj
    )
    # MLP: gate_proj + up_proj + down_proj
    mlp_params = (
        hidden_size * intermediate_size  # gate_proj
        + hidden_size * intermediate_size  # up_proj
        + intermediate_size * hidden_size  # down_proj
    )
    # LayerNorm x 2
    ln_params = hidden_size * 2
    layer_params = attn_params + mlp_params + ln_params

    # embed_tokens
    embed_params = vocab_size * hidden_size
    # lm_head (may share weights with embed, but VRAM usage is still accounted separately)
    lm_head_params = vocab_size * hidden_size
    # final norm
    norm_params = hidden_size

    # ---- Get available VRAM for each GPU ----
    gpu_free = []
    for i in range(num_gpus):
        free, total = torch.cuda.mem_get_info(i)
        gpu_free.append(free)

    # ---- Balanced allocation: distribute layers proportionally to GPU available VRAM ----
    # Bytes per element
    bytes_per_elem = {torch.float32: 4, torch.float16: 2, torch.bfloat16: 2}.get(torch_dtype, 2)

    device_map: Dict[str, int] = {}

    # Safety factor to reserve headroom for optimizer states, activations, etc.
    safety_factor = 0.80

    # GPU-0 hosts embed_tokens and rotary_emb; last GPU hosts norm and lm_head
    # Compute VRAM usage of these fixed components as the "used" baseline for corresponding GPUs
    gpu_used = [0] * num_gpus
    device_map["model.embed_tokens"] = 0
    device_map["lm_head"] = 0
    device_map["model.rotary_emb"] = 0
    gpu_used[0] += embed_params * bytes_per_elem

    device_map["model.norm"] = num_gpus - 1
    gpu_used[num_gpus - 1] += (norm_params + lm_head_params) * bytes_per_elem

    # Compute effective available VRAM per GPU after deducting fixed components
    effective_free = [
        gpu_free[i] * safety_factor - gpu_used[i] for i in range(num_gpus)
    ]
    # Ensure non-negative
    effective_free = [max(f, 0) for f in effective_free]

    # Allocate layers proportionally to effective VRAM (floor, remainder assigned to GPUs with largest fractional part)
    total_effective = sum(effective_free)
    layer_bytes = layer_params * bytes_per_elem

    if total_effective > 0:
        # Compute the number of layers each GPU should receive proportionally
        raw_allocation = [effective_free[i] / total_effective * num_layers for i in range(num_gpus)]
    else:
        # If VRAM info is unavailable, fall back to uniform distribution
        raw_allocation = [num_layers / num_gpus] * num_gpus

    # Floor
    gpu_layer_counts = [int(a) for a in raw_allocation]
    # Distribute remaining layers by descending fractional part to ensure total == num_layers
    remainder = num_layers - sum(gpu_layer_counts)
    fractional_parts = [(raw_allocation[i] - gpu_layer_counts[i], i) for i in range(num_gpus)]
    fractional_parts.sort(key=lambda x: -x[0])
    for k in range(remainder):
        gpu_layer_counts[fractional_parts[k][1]] += 1

    # Map decoder layers to GPUs according to allocation results
    layer_idx = 0
    for gpu_id in range(num_gpus):
        for _ in range(gpu_layer_counts[gpu_id]):
            device_map[f"model.layers.{layer_idx}"] = gpu_id
            gpu_used[gpu_id] += layer_bytes
            layer_idx += 1

    # ---- Print allocation summary ----
    layers_per_gpu: Dict[int, int] = defaultdict(int)
    for key, gpu_id in device_map.items():
        if key.startswith("model.layers."):
            layers_per_gpu[gpu_id] += 1

    print(f"[device_map] {num_layers} layers, {num_gpus} GPUs")
    for gpu_id in range(num_gpus):
        used_gb = gpu_used[gpu_id] / 1024**3
        free_gb = gpu_free[gpu_id] / 1024**3
        n_layers = layers_per_gpu.get(gpu_id, 0)
        print(f"  GPU-{gpu_id}: {n_layers} layers, estimated usage {used_gb:.2f} GB / available {free_gb:.2f} GB")

    return device_map


def load_model_and_tokenizer(
    model_name: str,
    device_map: str = "auto",
    torch_dtype: torch.dtype = torch.bfloat16,
    cache_dir: str = "./checkpoints/hf_cache",
) -> Tuple[Qwen3ForCausalLMWithMemory, Any]:
    """
    Load the Qwen3ForCausalLMWithMemory model and tokenizer.
    
    Args:
        model_name: The model name or path to load
        device_map: Device mapping strategy for multi-GPU setups
        torch_dtype: Data type for model weights
        
    Returns:
        model: The loaded Qwen3ForCausalLMWithMemory model
        tokenizer: The loaded tokenizer
    """
    print(f"Loading model: {model_name}")
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    
    # When device_map is "auto", use custom scheme to ensure all layer parameters reside on the same device
    if device_map == "auto" and torch.cuda.device_count() > 0:
        device_map = _build_whole_layer_device_map(
            model_name=model_name,
            torch_dtype=torch_dtype,
            cache_dir=cache_dir,
        )
    
    # Load model with memory capability
    model = Qwen3ForCausalLMWithMemory.from_pretrained(
        model_name,
        cache_dir=cache_dir,
        device_map=device_map,
        torch_dtype=torch_dtype,
        trust_remote_code=True,
    )
    
    model.eval()
    print(f"Model loaded successfully. Device map: {model.hf_device_map if hasattr(model, 'hf_device_map') else 'N/A'}")
    
    return model, tokenizer


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Load and process LoCoMo dataset")
    parser.add_argument("--dataset_name", type=str, default="desire2020/locomo-serialized",
                        help="Hugging Face dataset name")
    parser.add_argument("--split", type=str, default="test",
                        help="Dataset split to use")
    parser.add_argument("--context_mode", type=str, default="date_split",
                        choices=["preprocessed", "date_split"],
                        help="Context management mode")
    parser.add_argument("--cache_dir", type=str, default="./checkpoints/hf_cache",
                        help="Cache directory for dataset")
    parser.add_argument("--demo", type=str2bool, default=False,
                        help="Run demo to show both context modes")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-1.7B-Base",
                        help="Model name or path for Qwen3ForCausalLMWithMemory")
    parser.add_argument("--memory_type", type=str, default="locas",
                        choices=["locas", "lora"],
                        help="Memory implementation type: 'locas' for Locas Memory, 'lora' for LoRA adapter")
    parser.add_argument("--lora_r", type=int, default=256,
                        help="LoRA rank (and alpha). Only used when --memory_type=lora")
    parser.add_argument("--ttt_loss", type=str, default="SD",
                        help="TTT loss type (e.g., 'NTP'/'next-token-prediction', 'SD'/'self-distill')")
    parser.add_argument("--device_map", type=str, default="auto",
                        help="Device mapping strategy (e.g., 'auto', 'cuda:0')")
    parser.add_argument("--torch_dtype", type=str, default="bfloat16",
                        choices=["float32", "float16", "bfloat16"],
                        help="Data type for model weights")
    
    args = parser.parse_args()
    
    # Parse torch dtype
    dtype_map = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    torch_dtype = dtype_map[args.torch_dtype]

    dataset = load_locomo_dataset(args.dataset_name, args.cache_dir)
    question_groups = load_locomo_question_groups(dataset, args.split, args.context_mode)
    print(f"Loaded {len(question_groups)} question groups with mode '{args.context_mode}'")

    # ============================================================
    # Global summary data structures: accumulated across all conversation groups
    # ============================================================
    global_category_scores = defaultdict(lambda: {"f1": [], "em": [], "bleu": []})
    global_adversarial_neg_scores = defaultdict(lambda: {"neg_f1": []})
    global_all_f1_scores = []

    global_category_scores_no_mem = defaultdict(lambda: {"f1": [], "em": [], "bleu": []})
    global_adversarial_neg_scores_no_mem = defaultdict(lambda: {"neg_f1": []})
    global_all_f1_scores_no_mem = []

    global_category_scores_no_mem_no_ctx = defaultdict(lambda: {"f1": [], "em": [], "bleu": []})
    global_adversarial_neg_scores_no_mem_no_ctx = defaultdict(lambda: {"neg_f1": []})
    global_all_f1_scores_no_mem_no_ctx = []

    global_category_scores_mem_ctx = defaultdict(lambda: {"f1": [], "em": [], "bleu": []})
    global_adversarial_neg_scores_mem_ctx = defaultdict(lambda: {"neg_f1": []})
    global_all_f1_scores_mem_ctx = []

    for idx, question_group in enumerate(question_groups):
        print(f"\n{'='*60}")
        print(f"Processing question group {idx + 1}/{len(question_groups)}")
        print(f"{'='*60}")
        
        # Reload model for each question group
        model, tokenizer = load_model_and_tokenizer(
            model_name=args.model,
            device_map=args.device_map,
            cache_dir=args.cache_dir,
            torch_dtype=torch_dtype,
        )
        
        # Initialize memory using the preamble (prompt without conversation content)
        preamble = question_group.get("preamble", "")
        if preamble:
            print(f"\nInitializing memory with preamble (length: {len(preamble)} chars)")
            
            if args.memory_type == "locas":
                # Locas Memory: use the memorize method to extract memory tensor from the preamble
                # Tokenize the preamble
                preamble_inputs = tokenizer(
                    preamble,
                    return_tensors="pt",
                    truncation=True,
                    max_length=2048,  # Prevent excessive length
                )
                preamble_input_ids = preamble_inputs["input_ids"].to(model.device)
                preamble_attention_mask = preamble_inputs.get("attention_mask")
                if preamble_attention_mask is not None:
                    preamble_attention_mask = preamble_attention_mask.to(model.device)
                
                # Initialize memory with width 256 using memorize
                with torch.no_grad():
                    memory = model.memorize(
                        input_ids=preamble_input_ids,
                        attention_mask=preamble_attention_mask,
                        memory_init="highest",
                        keep_top=256,  # Memory width of 256
                    )

                memory.requires_grad_(True)
                opt = AdamW([memory], lr=1e-3)
                print(f"Memory initialized (locas). Shape: {memory.shape}")

            elif args.memory_type == "lora":
                # LoRA Memory: use peft library's LoRA adapter as the memory implementation
                memory = None  # LoRA mode does not use locas memory tensor
                from peft import LoraConfig, get_peft_model
                lora_config = LoraConfig(
                    r=args.lora_r,
                    lora_alpha=args.lora_r,
                    target_modules=["gate_proj", "up_proj", "down_proj"],
                    lora_dropout=0.0,
                    bias="none",
                    task_type="CAUSAL_LM",
                )
                model = get_peft_model(model, lora_config)
                model.print_trainable_parameters()
                opt = AdamW(model.parameters(), lr=1e-3)
                print(f"Memory initialized (lora). r=alpha={args.lora_r}")
        else:
            print("\nWarning: No preamble found, skipping memory initialization")
            memory = None
        
        for conv_idx, prefixed_conversation in enumerate(question_group["prefixed_conversations"]):
            print(f"\nConversation {conv_idx + 1}/{len(question_group['prefixed_conversations'])}")
            print(f"Context length: {len(prefixed_conversation)} chars")

            # In LoRA mode, set model.train() before training
            if args.memory_type == "lora":
                model.train()

            # Compute NLL
            
            if args.ttt_loss in ["NTP", "next-token-prediction"]:
                # Tokenize the full prefixed conversation and preamble separately
                full_inputs = tokenizer(prefixed_conversation, return_tensors="pt")
                input_ids = full_inputs["input_ids"].to(model.device)

                # Compute preamble token length to create mask
                # The mask should be 1 for tokens AFTER the preamble (i.e., the conversation part)
                preamble_inputs = tokenizer(preamble, return_tensors="pt")
                preamble_token_len = preamble_inputs["input_ids"].shape[1]

                # compute_nll prepends a padding token (151643), so the returned nll has length = input_ids.shape[1]
                # The first preamble_token_len positions correspond to preamble tokens
                # We want to mask out these positions
                seq_len = input_ids.shape[1]
                mask = torch.zeros(seq_len, dtype=torch.float32, device=model.device)
                mask[preamble_token_len:] = 1.0  # Only compute loss for tokens after preamble

                print(f"Total tokens: {seq_len}, Preamble tokens: {preamble_token_len}, Masked tokens: {seq_len - preamble_token_len}")
                for iter_idx in range(1):
                    if args.memory_type == "locas":
                        nll = model.compute_nll(input_ids, memory=memory)  # Shape: (batch_size, seq_len)
                    elif args.memory_type == "lora":
                        # LoRA mode: directly use the LoRA-augmented model for NTP, do not pass memory
                        nll = model.compute_nll(input_ids, memory=None)  # Shape: (batch_size, seq_len)
    
                    # Apply mask and compute mean loss only on unmasked positions
                    mask = mask.unsqueeze(0)  # Shape: (1, seq_len) to match nll shape
                    masked_nll = nll * mask
                    num_valid_tokens = mask.sum()
                    mean_loss = masked_nll.sum() / num_valid_tokens
    
                    opt.zero_grad()
    
                    (masked_nll.sum() / 512.).backward()
    
                    opt.step()
            elif args.ttt_loss in ["SD", "self-distill"]:
                # ============================================================
                # Self-Distillation (SD) mode
                # Teacher: no memory, full prefixed_conversation as context, generates Q-A pairs
                # Student: has memory, uses only the QA prompt suffix (without prefixed_conversation),
                #          aligns with the teacher distribution on teacher-sampled Q-A pairs
                # ============================================================

                qa_prompt_suffix = "Given the above conversation, answer the following short-answer question in the next line after \"Answer:\". Answer with specific date, time and names, not relative ones like \"last Friday\".\n\nQuestion:"

                # --- Step 1: Prepare teacher prompt ---
                teacher_prompt = prefixed_conversation + qa_prompt_suffix
                teacher_inputs = tokenizer("<|endoftext|>" + teacher_prompt, return_tensors="pt")
                teacher_input_ids = teacher_inputs["input_ids"].to(model.device)

                # Pre-compute student prompt (reused across iterations)
                student_prompt_inputs = tokenizer("<|endoftext|>" + qa_prompt_suffix, return_tensors="pt")
                student_prompt_ids = student_prompt_inputs["input_ids"].to(model.device)
                student_prompt_len = student_prompt_ids.shape[1]

                sd_batch_size = 4  # Number of Q-A pairs generated in parallel per iteration

                # --- Step 2: Batched KL divergence optimization loop ---
                for iter_idx in range(4):
                    with torch.no_grad():
                        # Replicate teacher_input_ids sd_batch_size times to form a batch
                        batched_teacher_input_ids = teacher_input_ids.expand(sd_batch_size, -1)
                        batched_teacher_attention_mask = torch.ones_like(batched_teacher_input_ids)

                        # In LoRA mode, teacher generate also needs to disable the adapter
                        if args.memory_type == "lora":
                            model.disable_adapter_layers()

                        # Batched generate: generate sd_batch_size Q-A pairs at once
                        generated_output = model.generate(
                            input_ids=batched_teacher_input_ids,
                            attention_mask=batched_teacher_attention_mask,
                            max_new_tokens=512,
                            do_sample=True,
                            temperature=1.0,
                            top_p=1.0,
                            pad_token_id=tokenizer.pad_token_id,
                        )
                        # generated_output: (sd_batch_size, prompt_len + gen_len)
                        # Note: generate may produce different lengths per sample, but HF pads to the same length by default
                        generated_tokens = generated_output[:, teacher_input_ids.shape[1]:]  # (sd_batch_size, gen_len)

                        # Batched teacher forward: get teacher logits
                        # Note: in SD mode, the teacher never uses memory/LoRA
                        # (In LoRA mode, the adapter was disabled before generate)
                        teacher_output = model.forward(
                            input_ids=generated_output, memory=None, use_cache=False
                        )

                        # In LoRA mode, re-enable the adapter after teacher generate + forward
                        if args.memory_type == "lora":
                            model.enable_adapter_layers()
                        # teacher_input_ids already starts with <|endoftext|> (token 151643),
                        # so no extra prepend is needed.
                        # logits[:, i, :] predicts input_ids[:, i+1].
                        # Generated tokens start at index teacher_input_ids.shape[1] in generated_output,
                        # so the corresponding teacher logits start at index teacher_input_ids.shape[1]-1.
                        gen_len = generated_tokens.shape[1]
                        teacher_logits = teacher_output.logits[
                            :, teacher_input_ids.shape[1] - 1: teacher_input_ids.shape[1] - 1 + gen_len, :]
                        teacher_log_probs = teacher_logits.to(torch.float32).log_softmax(dim=-1)

                    # --- Step 3: Batched student forward (with memory, truncated context) ---
                    # Student input: <|endoftext|> + qa_prompt_suffix + generated_tokens
                    # Replicate student_prompt_ids sd_batch_size times and concatenate with respective generated_tokens
                    batched_student_prompt_ids = student_prompt_ids.expand(sd_batch_size, -1)
                    student_input_ids = torch.cat([batched_student_prompt_ids, generated_tokens], dim=-1)

                    if args.memory_type == "locas":
                        student_output = model.forward(
                            input_ids=student_input_ids, memory=memory, use_cache=False
                        )
                    elif args.memory_type == "lora":
                        # In LoRA mode, student uses the LoRA-augmented model, do not pass memory
                        student_output = model.forward(
                            input_ids=student_input_ids, memory=None, use_cache=False
                        )
                    # logits[:, i, :] predicts input_ids[:, i+1].
                    # Generated tokens start at index student_prompt_len in student_input_ids,
                    # so the corresponding student logits start at index student_prompt_len-1.
                    student_logits = student_output.logits[:, student_prompt_len - 1: student_prompt_len - 1 + gen_len, :]
                    student_log_probs = student_logits.to(torch.float32).log_softmax(dim=-1)

                    # Batched KL(teacher || student) = sum(teacher_prob * (teacher_log_prob - student_log_prob))
                    teacher_probs = teacher_log_probs.detach().exp()
                    kl_div = (teacher_probs * (teacher_log_probs.detach() - student_log_probs)).sum(dim=-1)  # (sd_batch_size, gen_len)

                    # Mask out pad token positions (pad tokens in generated_tokens are excluded from loss)
                    pad_mask = (generated_tokens != tokenizer.pad_token_id).float()  # (sd_batch_size, gen_len)
                    masked_kl_div = kl_div * pad_mask
                    num_valid_tokens = pad_mask.sum().clamp_min(1.0)
                    mean_loss = masked_kl_div.sum() / num_valid_tokens

                    opt.zero_grad()
                    mean_loss.backward()
                    opt.step()

                    print(f"Step {idx}-{conv_idx}-{iter_idx}, Mean KL divergence: {mean_loss.item():.4f}")
                    print(f"Total KL divergence: {masked_kl_div.sum().item():.4f}")
                    print(f"Generated tokens per sample: {gen_len}, Batch size: {sd_batch_size}")

        # ============================================================
        # Evaluation phase: after training, use memory to answer dataset questions
        # ============================================================
        print(f"\n{'='*60}")
        print(f"Evaluation Phase for question group {idx + 1}")
        print(f"{'='*60}")

        # Concatenate all conversations (with preamble) as full context
        full_context = preamble
        for conv in question_group.get("conversations", []):
            full_context += "\n\n" + conv

        print(f"Full context length: {len(full_context)} chars")
        print(f"Number of conversations: {len(question_group.get('conversations', []))}")

        # Extract question-answer pairs from the qa field
        # qa field format: [{"question": "...", "answer": "...", "category": int, "is_adversarial": bool, "evidence": [...]}, ...]
        import json
        qa_raw = question_group.get("qa", [])
        if isinstance(qa_raw, str):
            qa_pairs = json.loads(qa_raw)
        else:
            qa_pairs = qa_raw

        print(f"Number of QA pairs: {len(qa_pairs)}")

        qa_prompt_template = (
            "Given the above conversation, answer the following short-answer question "
            "in the next line after \"Answer:\". Answer with specific date, time and names, not relative ones like \"last Friday\".\n\n"
            "Question: {question}\nAnswer:"
        )

        # Per-category metrics (with memory)
        # category_scores[cat] = {"f1": [...], "em": [...], "bleu": [...]}
        category_scores = defaultdict(lambda: {"f1": [], "em": [], "bleu": []})
        # For adversarial questions, additionally track negative F1 (model output vs adversarial_answer)
        # adversarial_neg_scores[cat] = {"neg_f1": [...]}
        adversarial_neg_scores = defaultdict(lambda: {"neg_f1": []})
        all_f1_scores = []

        # Per-category metrics (Without Memory But Context)
        category_scores_no_mem = defaultdict(lambda: {"f1": [], "em": [], "bleu": []})
        adversarial_neg_scores_no_mem = defaultdict(lambda: {"neg_f1": []})
        all_f1_scores_no_mem = []

        # Per-category metrics (Without Memory nor Context)
        category_scores_no_mem_no_ctx = defaultdict(lambda: {"f1": [], "em": [], "bleu": []})
        adversarial_neg_scores_no_mem_no_ctx = defaultdict(lambda: {"neg_f1": []})
        all_f1_scores_no_mem_no_ctx = []

        # Per-category metrics (With Memory and Context)
        category_scores_mem_ctx = defaultdict(lambda: {"f1": [], "em": [], "bleu": []})
        adversarial_neg_scores_mem_ctx = defaultdict(lambda: {"neg_f1": []})
        all_f1_scores_mem_ctx = []

        model.eval()
        for q_idx, qa_item in enumerate(qa_pairs):
            question = qa_item["question"]
            gold_answer = qa_item["answer"]
            category = qa_item.get("category", "N/A")
            is_adversarial = qa_item.get("is_adversarial", False)
            adversarial_answer = qa_item.get("adversarial_answer", None)

            print(f"\n{'─'*50}")
            print(f"Q{q_idx + 1} [cat={category}, adv={is_adversarial}]: {question}")
            print(f"{'─'*50}")

            # ---- With Memory: Student (uses memory/LoRA, no full context needed) ----
            student_qa_prompt = qa_prompt_template.format(question=question)
            student_inputs = tokenizer(
                "<|endoftext|>" + student_qa_prompt,
                return_tensors="pt",
            )
            student_input_ids = student_inputs["input_ids"].to(model.device)
            student_attention_mask = torch.ones_like(student_input_ids)

            with torch.no_grad():
                student_generated = model.generate(
                    input_ids=student_input_ids,
                    attention_mask=student_attention_mask,
                    memory=memory,  # locas mode passes memory, lora mode this is None
                    max_new_tokens=256,
                    do_sample=True,
                    top_p=0.33,
                    temperature=1.0,
                    pad_token_id=tokenizer.pad_token_id,
                )
            student_answer_tokens = student_generated[:, student_input_ids.shape[1]:]
            student_answer = tokenizer.decode(student_answer_tokens[0], skip_special_tokens=True).strip()

            # Compute with-memory metrics
            f1 = F1_response(student_answer, gold_answer)
            em = compute_exact_match(student_answer, gold_answer)
            bleu = compute_bleu1(student_answer, gold_answer)

            category_scores[category]["f1"].append(f1)
            category_scores[category]["em"].append(em)
            category_scores[category]["bleu"].append(bleu)
            all_f1_scores.append(f1)

            print(f"[W/ Memory] Answer: {student_answer}")
            print(f"Gold Answer: {gold_answer}")
            print(f"[W/ Memory] F1: {f1:.4f} | EM: {em:.4f} | BLEU: {bleu:.4f}")

            # For adversarial questions, additionally compute negative F1 (model output vs adversarial_answer)
            if is_adversarial and adversarial_answer is not None:
                neg_f1 = F1_response(student_answer, adversarial_answer)
                adversarial_neg_scores[category]["neg_f1"].append(neg_f1)
                print(f"Adversarial Answer: {adversarial_answer}")
                print(f"[W/ Memory] Negative F1 (vs adversarial answer): {neg_f1:.4f}")

            # ---- Without Memory But Context: uses full context, no memory/LoRA ----
            no_mem_qa_prompt = full_context + "\n\n" + qa_prompt_template.format(question=question)
            no_mem_inputs = tokenizer(
                "<|endoftext|>" + no_mem_qa_prompt,
                return_tensors="pt",
                truncation=True,
                max_length=32768,  # Prevent excessive length
            )
            no_mem_input_ids = no_mem_inputs["input_ids"].to(model.device)
            no_mem_attention_mask = no_mem_inputs.get("attention_mask")
            if no_mem_attention_mask is not None:
                no_mem_attention_mask = no_mem_attention_mask.to(model.device)

            with torch.no_grad():
                # In LoRA mode, disable adapter to ensure pure context baseline
                if args.memory_type == "lora":
                    model.disable_adapter_layers()
                no_mem_generated = model.generate(
                    input_ids=no_mem_input_ids,
                    attention_mask=no_mem_attention_mask,
                    memory=None,
                    max_new_tokens=256,
                    do_sample=True,
                    top_p=0.33,
                    temperature=1.0,
                    pad_token_id=tokenizer.pad_token_id,
                )
                if args.memory_type == "lora":
                    model.enable_adapter_layers()
            no_mem_answer_tokens = no_mem_generated[:, no_mem_input_ids.shape[1]:]
            no_mem_answer = tokenizer.decode(no_mem_answer_tokens[0], skip_special_tokens=True).strip()

            # Compute Without Memory But Context metrics
            f1_no_mem = F1_response(no_mem_answer, gold_answer)
            em_no_mem = compute_exact_match(no_mem_answer, gold_answer)
            bleu_no_mem = compute_bleu1(no_mem_answer, gold_answer)

            category_scores_no_mem[category]["f1"].append(f1_no_mem)
            category_scores_no_mem[category]["em"].append(em_no_mem)
            category_scores_no_mem[category]["bleu"].append(bleu_no_mem)
            all_f1_scores_no_mem.append(f1_no_mem)

            print(f"[W/O Memory But Context] Answer: {no_mem_answer}")
            print(f"[W/O Memory But Context] F1: {f1_no_mem:.4f} | EM: {em_no_mem:.4f} | BLEU: {bleu_no_mem:.4f}")

            # For adversarial questions, additionally compute Without Memory But Context negative F1
            if is_adversarial and adversarial_answer is not None:
                neg_f1_no_mem = F1_response(no_mem_answer, adversarial_answer)
                adversarial_neg_scores_no_mem[category]["neg_f1"].append(neg_f1_no_mem)
                print(f"[W/O Memory But Context] Negative F1 (vs adversarial answer): {neg_f1_no_mem:.4f}")

            # ---- Without Memory nor Context: no memory/LoRA, QA prompt only ----
            no_mem_no_ctx_inputs = tokenizer(
                "<|endoftext|>" + student_qa_prompt,
                return_tensors="pt",
            )
            no_mem_no_ctx_input_ids = no_mem_no_ctx_inputs["input_ids"].to(model.device)
            no_mem_no_ctx_attention_mask = torch.ones_like(no_mem_no_ctx_input_ids)

            with torch.no_grad():
                # In LoRA mode, disable adapter to ensure pure baseline
                if args.memory_type == "lora":
                    model.disable_adapter_layers()
                no_mem_no_ctx_generated = model.generate(
                    input_ids=no_mem_no_ctx_input_ids,
                    attention_mask=no_mem_no_ctx_attention_mask,
                    memory=None,
                    max_new_tokens=256,
                    do_sample=True,
                    top_p=0.33,
                    temperature=1.0,
                    pad_token_id=tokenizer.pad_token_id,
                )
                if args.memory_type == "lora":
                    model.enable_adapter_layers()
            no_mem_no_ctx_answer_tokens = no_mem_no_ctx_generated[:, no_mem_no_ctx_input_ids.shape[1]:]
            no_mem_no_ctx_answer = tokenizer.decode(no_mem_no_ctx_answer_tokens[0], skip_special_tokens=True).strip()

            # Compute Without Memory nor Context metrics
            f1_no_mem_no_ctx = F1_response(no_mem_no_ctx_answer, gold_answer)
            em_no_mem_no_ctx = compute_exact_match(no_mem_no_ctx_answer, gold_answer)
            bleu_no_mem_no_ctx = compute_bleu1(no_mem_no_ctx_answer, gold_answer)

            category_scores_no_mem_no_ctx[category]["f1"].append(f1_no_mem_no_ctx)
            category_scores_no_mem_no_ctx[category]["em"].append(em_no_mem_no_ctx)
            category_scores_no_mem_no_ctx[category]["bleu"].append(bleu_no_mem_no_ctx)
            all_f1_scores_no_mem_no_ctx.append(f1_no_mem_no_ctx)

            print(f"[W/O Memory nor Context] Answer: {no_mem_no_ctx_answer}")
            print(f"[W/O Memory nor Context] F1: {f1_no_mem_no_ctx:.4f} | EM: {em_no_mem_no_ctx:.4f} | BLEU: {bleu_no_mem_no_ctx:.4f}")

            if is_adversarial and adversarial_answer is not None:
                neg_f1_no_mem_no_ctx = F1_response(no_mem_no_ctx_answer, adversarial_answer)
                adversarial_neg_scores_no_mem_no_ctx[category]["neg_f1"].append(neg_f1_no_mem_no_ctx)
                print(f"[W/O Memory nor Context] Negative F1 (vs adversarial answer): {neg_f1_no_mem_no_ctx:.4f}")

            # ---- With Memory and Context: uses memory/LoRA + full context ----
            mem_ctx_qa_prompt = full_context + "\n\n" + qa_prompt_template.format(question=question)
            mem_ctx_inputs = tokenizer(
                "<|endoftext|>" + mem_ctx_qa_prompt,
                return_tensors="pt",
                truncation=True,
                max_length=32768,
            )
            mem_ctx_input_ids = mem_ctx_inputs["input_ids"].to(model.device)
            mem_ctx_attention_mask = mem_ctx_inputs.get("attention_mask")
            if mem_ctx_attention_mask is not None:
                mem_ctx_attention_mask = mem_ctx_attention_mask.to(model.device)

            with torch.no_grad():
                mem_ctx_generated = model.generate(
                    input_ids=mem_ctx_input_ids,
                    attention_mask=mem_ctx_attention_mask,
                    memory=memory,  # locas mode passes memory, lora mode this is None (LoRA adapter is enabled)
                    max_new_tokens=256,
                    do_sample=True,
                    top_p=0.33,
                    temperature=1.0,
                    pad_token_id=tokenizer.pad_token_id,
                )
            mem_ctx_answer_tokens = mem_ctx_generated[:, mem_ctx_input_ids.shape[1]:]
            mem_ctx_answer = tokenizer.decode(mem_ctx_answer_tokens[0], skip_special_tokens=True).strip()

            # Compute With Memory and Context metrics
            f1_mem_ctx = F1_response(mem_ctx_answer, gold_answer)
            em_mem_ctx = compute_exact_match(mem_ctx_answer, gold_answer)
            bleu_mem_ctx = compute_bleu1(mem_ctx_answer, gold_answer)

            category_scores_mem_ctx[category]["f1"].append(f1_mem_ctx)
            category_scores_mem_ctx[category]["em"].append(em_mem_ctx)
            category_scores_mem_ctx[category]["bleu"].append(bleu_mem_ctx)
            all_f1_scores_mem_ctx.append(f1_mem_ctx)

            print(f"[W/ Memory and Context] Answer: {mem_ctx_answer}")
            print(f"[W/ Memory and Context] F1: {f1_mem_ctx:.4f} | EM: {em_mem_ctx:.4f} | BLEU: {bleu_mem_ctx:.4f}")

            if is_adversarial and adversarial_answer is not None:
                neg_f1_mem_ctx = F1_response(mem_ctx_answer, adversarial_answer)
                adversarial_neg_scores_mem_ctx[category]["neg_f1"].append(neg_f1_mem_ctx)
                print(f"[W/ Memory and Context] Negative F1 (vs adversarial answer): {neg_f1_mem_ctx:.4f}")

        # ============================================================
        # Print per-category evaluation results
        # ============================================================
        CATEGORY_NAMES = {
            1: "Multi-Hop",
            2: "Temporal",
            3: "Open-Domain",
            4: "Single-Hop",
            5: "Adversarial",
        }

        print(f"\n{'='*60}")
        print(f"Evaluation Results for question group {idx + 1}")
        print(f"{'='*60}")

        # Merge all categories from the four modes
        all_cats = set(
            list(category_scores.keys()) + list(category_scores_no_mem.keys())
            + list(category_scores_no_mem_no_ctx.keys()) + list(category_scores_mem_ctx.keys())
        )
        sorted_cats = sorted(all_cats, key=lambda x: (isinstance(x, str), x))

        # Define labels and corresponding data structures for the four modes
        modes = [
            ("W/O Memory nor Context", category_scores_no_mem_no_ctx, adversarial_neg_scores_no_mem_no_ctx),
            ("W/O Memory But Context", category_scores_no_mem, adversarial_neg_scores_no_mem),
            ("W/ Memory",              category_scores, adversarial_neg_scores),
            ("W/ Memory and Context",  category_scores_mem_ctx, adversarial_neg_scores_mem_ctx),
        ]

        for cat in sorted_cats:
            n = len(category_scores[cat]["f1"])
            cat_alias = CATEGORY_NAMES.get(cat, f"Unknown-{cat}")
            print(f"\n  Category {cat} - {cat_alias} ({n} questions):")

            for label, cat_scores, adv_scores in modes:
                s = cat_scores[cat]
                avg_f1 = np.mean(s["f1"]) if s["f1"] else 0.0
                avg_em = np.mean(s["em"]) if s["em"] else 0.0
                avg_bleu = np.mean(s["bleu"]) if s["bleu"] else 0.0
                print(f"    [{label}] Avg F1: {avg_f1:.4f} | Avg EM: {avg_em:.4f} | Avg BLEU: {avg_bleu:.4f}")
                if cat in adv_scores and adv_scores[cat]["neg_f1"]:
                    neg = adv_scores[cat]["neg_f1"]
                    print(f"    [{label}] Adversarial Neg F1: {np.mean(neg):.4f} ({len(neg)} adversarial questions)")

        # Overall statistics
        def _overall_stats(all_f1_list, cat_scores_dict, adv_scores_dict):
            f1 = np.mean(all_f1_list) if all_f1_list else 0.0
            em_list = [s for cat in cat_scores_dict.values() for s in cat["em"]]
            bleu_list = [s for cat in cat_scores_dict.values() for s in cat["bleu"]]
            em = np.mean(em_list) if em_list else 0.0
            bleu = np.mean(bleu_list) if bleu_list else 0.0
            neg_list = [s for cat in adv_scores_dict.values() for s in cat["neg_f1"]]
            neg = np.mean(neg_list) if neg_list else 0.0
            return f1, em, bleu, neg_list, neg

        overall_modes = [
            ("W/O Memory nor Context", all_f1_scores_no_mem_no_ctx, category_scores_no_mem_no_ctx, adversarial_neg_scores_no_mem_no_ctx),
            ("W/O Memory But Context", all_f1_scores_no_mem, category_scores_no_mem, adversarial_neg_scores_no_mem),
            ("W/ Memory",              all_f1_scores, category_scores, adversarial_neg_scores),
            ("W/ Memory and Context",  all_f1_scores_mem_ctx, category_scores_mem_ctx, adversarial_neg_scores_mem_ctx),
        ]

        print(f"\n  Overall ({len(all_f1_scores)} questions):")
        for label, f1_list, cat_s, adv_s in overall_modes:
            o_f1, o_em, o_bleu, o_neg_list, o_neg = _overall_stats(f1_list, cat_s, adv_s)
            print(f"    [{label}] Avg F1: {o_f1:.4f} | Avg EM: {o_em:.4f} | Avg BLEU: {o_bleu:.4f}")
            if o_neg_list:
                print(f"    [{label}] Adversarial Neg F1 (overall): {o_neg:.4f} ({len(o_neg_list)} adversarial questions)")

        # ============================================================
        # Accumulate current question_group metrics into global summary
        # ============================================================
        for cat in set(
            list(category_scores.keys()) + list(category_scores_no_mem.keys())
            + list(category_scores_no_mem_no_ctx.keys()) + list(category_scores_mem_ctx.keys())
        ):
            for metric in ["f1", "em", "bleu"]:
                global_category_scores[cat][metric].extend(category_scores[cat][metric])
                global_category_scores_no_mem[cat][metric].extend(category_scores_no_mem[cat][metric])
                global_category_scores_no_mem_no_ctx[cat][metric].extend(category_scores_no_mem_no_ctx[cat][metric])
                global_category_scores_mem_ctx[cat][metric].extend(category_scores_mem_ctx[cat][metric])
            if cat in adversarial_neg_scores and adversarial_neg_scores[cat]["neg_f1"]:
                global_adversarial_neg_scores[cat]["neg_f1"].extend(adversarial_neg_scores[cat]["neg_f1"])
            if cat in adversarial_neg_scores_no_mem and adversarial_neg_scores_no_mem[cat]["neg_f1"]:
                global_adversarial_neg_scores_no_mem[cat]["neg_f1"].extend(adversarial_neg_scores_no_mem[cat]["neg_f1"])
            if cat in adversarial_neg_scores_no_mem_no_ctx and adversarial_neg_scores_no_mem_no_ctx[cat]["neg_f1"]:
                global_adversarial_neg_scores_no_mem_no_ctx[cat]["neg_f1"].extend(adversarial_neg_scores_no_mem_no_ctx[cat]["neg_f1"])
            if cat in adversarial_neg_scores_mem_ctx and adversarial_neg_scores_mem_ctx[cat]["neg_f1"]:
                global_adversarial_neg_scores_mem_ctx[cat]["neg_f1"].extend(adversarial_neg_scores_mem_ctx[cat]["neg_f1"])

        global_all_f1_scores.extend(all_f1_scores)
        global_all_f1_scores_no_mem.extend(all_f1_scores_no_mem)
        global_all_f1_scores_no_mem_no_ctx.extend(all_f1_scores_no_mem_no_ctx)
        global_all_f1_scores_mem_ctx.extend(all_f1_scores_mem_ctx)

    # ============================================================
    # All conversations processed, print global summary table across all groups
    # ============================================================
    CATEGORY_NAMES = {
        1: "Multi-Hop",
        2: "Temporal",
        3: "Open-Domain",
        4: "Single-Hop",
        5: "Adversarial",
    }

    print(f"\n{'#'*70}")
    print(f"  GLOBAL SUMMARY ACROSS ALL {len(question_groups)} CONVERSATION GROUPS")
    print(f"{'#'*70}")

    global_all_cats = set(
        list(global_category_scores.keys()) + list(global_category_scores_no_mem.keys())
        + list(global_category_scores_no_mem_no_ctx.keys()) + list(global_category_scores_mem_ctx.keys())
    )
    global_sorted_cats = sorted(global_all_cats, key=lambda x: (isinstance(x, str), x))

    global_modes = [
        ("W/O Memory nor Context", global_category_scores_no_mem_no_ctx, global_adversarial_neg_scores_no_mem_no_ctx),
        ("W/O Memory But Context", global_category_scores_no_mem, global_adversarial_neg_scores_no_mem),
        ("W/ Memory",              global_category_scores, global_adversarial_neg_scores),
        ("W/ Memory and Context",  global_category_scores_mem_ctx, global_adversarial_neg_scores_mem_ctx),
    ]

    for cat in global_sorted_cats:
        n = len(global_category_scores[cat]["f1"])
        cat_alias = CATEGORY_NAMES.get(cat, f"Unknown-{cat}")
        print(f"\n  Category {cat} - {cat_alias} ({n} questions across all groups):")

        for label, cat_scores, adv_scores in global_modes:
            s = cat_scores[cat]
            avg_f1 = np.mean(s["f1"]) if s["f1"] else 0.0
            avg_em = np.mean(s["em"]) if s["em"] else 0.0
            avg_bleu = np.mean(s["bleu"]) if s["bleu"] else 0.0
            print(f"    [{label}] Avg F1: {avg_f1:.4f} | Avg EM: {avg_em:.4f} | Avg BLEU: {avg_bleu:.4f}")
            if cat in adv_scores and adv_scores[cat]["neg_f1"]:
                neg = adv_scores[cat]["neg_f1"]
                print(f"    [{label}] Adversarial Neg F1: {np.mean(neg):.4f} ({len(neg)} adversarial questions)")

    # Global overall statistics
    def _global_overall_stats(all_f1_list, cat_scores_dict, adv_scores_dict):
        f1 = np.mean(all_f1_list) if all_f1_list else 0.0
        em_list = [s for cat in cat_scores_dict.values() for s in cat["em"]]
        bleu_list = [s for cat in cat_scores_dict.values() for s in cat["bleu"]]
        em = np.mean(em_list) if em_list else 0.0
        bleu = np.mean(bleu_list) if bleu_list else 0.0
        neg_list = [s for cat in adv_scores_dict.values() for s in cat["neg_f1"]]
        neg = np.mean(neg_list) if neg_list else 0.0
        return f1, em, bleu, neg_list, neg

    global_overall_modes = [
        ("W/O Memory nor Context", global_all_f1_scores_no_mem_no_ctx, global_category_scores_no_mem_no_ctx, global_adversarial_neg_scores_no_mem_no_ctx),
        ("W/O Memory But Context", global_all_f1_scores_no_mem, global_category_scores_no_mem, global_adversarial_neg_scores_no_mem),
        ("W/ Memory",              global_all_f1_scores, global_category_scores, global_adversarial_neg_scores),
        ("W/ Memory and Context",  global_all_f1_scores_mem_ctx, global_category_scores_mem_ctx, global_adversarial_neg_scores_mem_ctx),
    ]

    print(f"\n  Overall ({len(global_all_f1_scores)} questions across all groups):")
    for label, f1_list, cat_s, adv_s in global_overall_modes:
        o_f1, o_em, o_bleu, o_neg_list, o_neg = _global_overall_stats(f1_list, cat_s, adv_s)
        print(f"    [{label}] Avg F1: {o_f1:.4f} | Avg EM: {o_em:.4f} | Avg BLEU: {o_bleu:.4f}")
        if o_neg_list:
            print(f"    [{label}] Adversarial Neg F1 (overall): {o_neg:.4f} ({len(o_neg_list)} adversarial questions)")
