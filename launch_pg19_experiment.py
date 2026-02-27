# Copyright 2026 Tencent

#!/usr/bin/env python3

import argparse
import os
import gc
import torch
import numpy as np
import tqdm
from pathlib import Path
from typing import Dict, List
from multiprocessing import get_context
from concurrent.futures import ProcessPoolExecutor, as_completed

from models.modeling_qwen3_locas import Qwen3ForCausalLMWithMemory
from transformers import AutoTokenizer, AutoModelForCausalLM
from torch.optim import AdamW
from peft import LoraConfig, get_peft_model

from utils.evaluate_mmlu import evaluate_mmlu

from huggingface_hub import login

your_token = open("./hf_token", "r").readline().strip()
login(token=your_token)


def str2bool(v: str) -> bool:
    """Convert string to boolean, used for argparse type parameter"""
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1', 'on'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0', 'off'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')


class AvgNumber:
    """Class for computing incremental averages"""

    def __init__(self):
        self.avg = 0.0
        self.count = 0

    def add(self, value: float):
        """Add a value to the average calculation"""
        if self.count == 0:
            self.avg = float(value)
        else:
            self.avg = self.avg * (self.count / (self.count + 1)) + float(value) / (self.count + 1)
        self.count += 1

    def __repr__(self):
        return f"Average: {self.avg:.6f}, Count: {self.count}"

    def __str__(self):
        return self.__repr__()


def merge_counters(counters: List[Dict]) -> Dict:
    """Merge multiple counter dictionaries"""
    merged = {}
    for counter in counters:
        for key, value in counter.items():
            if key not in merged:
                merged[key] = {"improved": AvgNumber(), "raw": AvgNumber()}
            # Use weighted average merge directly
            existing = merged[key]
            new_imp = value["improved_avg"]
            new_imp_count = value["improved_count"]
            new_raw = value["raw_avg"]
            new_raw_count = value["raw_count"]

            if existing["improved"].count == 0:
                existing["improved"].avg = new_imp
                existing["improved"].count = new_imp_count
            else:
                total_count = existing["improved"].count + new_imp_count
                existing["improved"].avg = (existing["improved"].avg * existing["improved"].count +
                                            new_imp * new_imp_count) / total_count
                existing["improved"].count = total_count

            if existing["raw"].count == 0:
                existing["raw"].avg = new_raw
                existing["raw"].count = new_raw_count
            else:
                total_count = existing["raw"].count + new_raw_count
                existing["raw"].avg = (existing["raw"].avg * existing["raw"].count +
                                       new_raw * new_raw_count) / total_count
                existing["raw"].count = total_count

    return merged


def sinkhorn(x: torch.Tensor, niter: int = 10, tol: float = 1e-5) -> torch.Tensor:
    with torch.no_grad():
        for _ in range(niter):
            x = x / (torch.norm(x, dim=-2, keepdim=True) + tol) * (x.shape[-2] / x.shape[-1])
            x = x / (torch.norm(x, dim=-1, keepdim=True) + tol)
    return x


def find_all_linear_names(model: torch.nn.Module) -> List[str]:
    """Find all linear layer names in the model"""
    linear_class = torch.nn.Linear
    lora_module_names = set([])

    for name, module in model.named_modules():
        if isinstance(module, linear_class):
            names = name.split(".")
            lora_module_names.add(names[0] if len(names) == 1 else names[-1])

    if "lm_head" in lora_module_names:
        lora_module_names.remove("lm_head")
    return list(lora_module_names)


def update_memory(memory: torch.Tensor, memory_grad: torch.Tensor, lr: float = 1e-4) -> torch.Tensor:
    """Update memory tensor"""
    with torch.no_grad():
        memory += memory_grad * lr
    return memory


def list_files_by_ext(dir_path: str, ext: str) -> List[str]:
    """List all files with specified extension in the directory"""
    p = Path(dir_path)
    ext = ext.lower().lstrip(".")  # Support passing "jpg" or ".jpg"
    return [str(x) for x in p.iterdir()
            if x.is_file() and x.suffix.lower() == f".{ext}"]


def process_single_file(args_tuple) -> Dict:
    """
    Worker function for processing a single file

    Arguments are passed via tuple for Pool.map compatibility
    Returns counter results for this file (serializable dict format)
    """
    file_path, gpu_id, args = args_tuple

    base_model = None
    model_updated = None

    try:
        # Set current process GPU
        torch.cuda.set_device(gpu_id)
        device = torch.device(f"cuda:{gpu_id}")

        # print(f"[GPU{gpu_id}] Processing file: {Path(file_path).name}")

        # Set torch float precision
        torch.set_float32_matmul_precision("medium")

        # Load base model (for computing raw NLL)

        model_arch = Qwen3ForCausalLMWithMemory if "qwen3" in args.model.lower() else AutoModelForCausalLM

        base_model = model_arch.from_pretrained(
            f"{args.model}",
            cache_dir=f"./checkpoints/hf_cache/{args.model}" if "qwen3" in args.model.lower() else None,
            local_files_only=True,
            # attn_implementation="sdpa"
        )
        base_model = base_model.to(torch.bfloat16).to(device)

        # Load tokenizer
        tokenizer = AutoTokenizer.from_pretrained(
            f"{args.model}",
            cache_dir=f"./checkpoints/hf_cache/tokenizers/{args.model}" if "qwen3" in args.model.lower() else None,
            local_files_only=True,
        )

        # Read file content
        with open(file_path, "r", encoding="utf-8") as f:
            text = "".join(f.readlines()).strip()

        # Encode tokens
        tokens = tokenizer.encode(text, return_tensors="pt").reshape(-1)
        tokens = tokens.to(torch.int64).to(device)

        # Compute new_word_flag
        raw_tokens = np.array(tokenizer.convert_ids_to_tokens(tokens.cpu().numpy().tolist()))
        new_word_flag = np.array([1 if tok[0] == "Ġ" else 0 for tok in raw_tokens])

        # Initialize variables
        token_nlls_list = []
        token_nlls_raw_list = []
        memory = None
        optimizer = None

        # Local counter for this file
        local_counter = {}

        def freeze_mask(memories, p=0.1):
            memories_masked = [(memory[i] * (p ** (len(memories) - 1 - i)) + memory[i].detach() * (
                        1. - (p ** (len(memories) - 1 - i)))) for i in range(len(memories))]
            return memories_masked

        if args.full_param or args.reuse_basis:
            target_modules = ["down_proj", ] if args.reuse_basis else ["down_proj", "up_proj", "gate_proj", "o_proj",
                                                                       "q_proj", "k_proj", "v_proj", ]
            if not "qwen3" in args.model.lower():
                target_modules = ["key", "query", "value", "dense", "pre_dense_gate", "dense_h_to_4h",
                                  "dense_4h_to_h", ]
            # Use LoRA fine-tuning, create independent model_updated
            lora_cfg = LoraConfig(
                r=args.lora_r,
                lora_alpha=args.lora_alpha,
                lora_dropout=args.lora_dropout,
                bias="none",
                task_type="CAUSAL_LM" if "qwen3" in args.model.lower() else None,
                # target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", ],
                target_modules=target_modules
            )

            model_updated = model_arch.from_pretrained(
                f"{args.model}",
                cache_dir=f"./checkpoints/hf_cache/{args.model}" if "qwen3" in args.model.lower() else None,
                local_files_only=True,
                # attn_implementation="sdpa"
            )
            model_updated = model_updated.to(device)
            model_updated = model_updated.to(torch.bfloat16)
            model_updated = get_peft_model(model_updated, lora_cfg)
            model_updated.enable_input_require_grads()

            # Only train LoRA parameters
            trainable_params = []
            for name, p in model_updated.named_parameters():
                if "lora_" in name:
                    p.requires_grad = True
                    trainable_params.append(p)
                    p.data = p.data.float()  # fp32
                else:
                    p.requires_grad = False

            optimizer = AdamW(trainable_params, lr=args.lr, betas=(0.5, 0.9), weight_decay=0.)
        else:
            model_updated = base_model

        # Main processing loop
        for start_idx in tqdm.tqdm(
                range(0, tokens.shape[0] - args.window_size, args.window_size),
                desc=f"GPU{gpu_id}",
                dynamic_ncols=True
        ):
            end_idx = start_idx + args.batch_size * 2
            eval_start_idx = max(start_idx, 0)
            if end_idx > tokens.shape[0]:
                end_idx = tokens.shape[0]

            eval_start_idx_unlimited = max(start_idx - 16384, 0)
            # Compute raw NLL (using base_model)
            with torch.no_grad():
                nll_raw = base_model.compute_nll(tokens[eval_start_idx:end_idx]).cpu()[0]

            if not (args.full_param or args.reuse_basis):
                # memory-based method
                with torch.no_grad():
                    nll = base_model.compute_nll(
                        tokens[eval_start_idx:end_idx],
                        memory=torch.cat(memory, dim=-3) if memory is not None else None,
                        memory_efft_layers=args.memory_layers
                    )[0]
                # from IPython import embed
                # embed()
                # exit()

                if len(token_nlls_list) == 0:
                    token_nlls_list.append(nll.cpu())
                    token_nlls_raw_list.append(nll_raw)
                    target_mask = torch.zeros_like(tokens[start_idx:end_idx]).reshape(1, -1).to(device)
                    target_mask[..., -args.window_size:] = 1
                else:
                    token_nlls_list.append(nll[-args.window_size:].cpu())
                    token_nlls_raw_list.append(nll_raw[-args.window_size:])
                    target_mask = torch.zeros_like(tokens[start_idx:end_idx]).reshape(1, -1).to(device)
                    target_mask[..., -args.window_size:] = 1

                if memory is None:
                    memory = base_model.memorize(
                        tokens[start_idx:end_idx].reshape((1, -1)),
                        memory_efft_layers=args.memory_layers,
                        memory_init=args.memory_init
                    ).to(torch.float32)
                    memory = memory[..., 0:args.memory_width, :, :]
                    memory.requires_grad_(True)
                    optimizer = AdamW([memory], lr=args.lr, betas=(0.5, 0.9), weight_decay=0.1)
                    memory = [memory]
                elif args.keep_expanding != -1 and (start_idx // args.window_size) % args.keep_expanding == 0:
                    new_memory = base_model.memorize(
                        tokens[start_idx:end_idx].reshape((1, -1)),
                        memory=torch.cat(freeze_mask(memory), dim=-3),
                        memory_efft_layers=args.memory_layers,
                        memory_init=args.memory_init
                    ).to(torch.float32)
                    new_memory = new_memory[..., 0:args.memory_width, :, :].contiguous()
                    new_memory.requires_grad_(True)
                    memory.append(new_memory)

                    # memory = torch.cat([memory.detach() * 0.5 + memory * 0.5, new_memory], dim=-3)
                    optimizer.param_groups[0]['params'].append(new_memory)
                    # for _ in range(args.memory_update_steps):
                    #     # memory.requires_grad_(True)
                    #     nll = base_model.compute_nll(
                    #         tokens[start_idx:end_idx].to(device),
                    #         memory=torch.cat(freeze_mask(memory), dim=-3),
                    #         memory_efft_layers=args.memory_layers
                    #     )[0]
                    #     optimizer.zero_grad()
                    #     ((nll * target_mask).sum() / target_mask.sum()).backward()
                    #     optimizer.step()

                # Update memory
                for _ in range(args.update_step):
                    for memory_ in memory:
                        memory_.requires_grad_(True)

                    if args.loss_function == "NTP" or start_idx == 0:
                        # Next-token prediction: Use standard NLL loss
                        nll = base_model.compute_nll(
                            tokens[start_idx:end_idx].to(device),
                            memory=torch.cat(freeze_mask(memory), dim=-3),
                            memory_efft_layers=args.memory_layers
                        )[0]
                        optimizer.zero_grad()
                        ((nll * target_mask).sum() / target_mask.sum()).backward()
                    elif args.loss_function == "ST":
                        # Self-distillation: Use model output with longer context to supervise output with limited context
                        # Get teacher output with longer context (detached version)
                        with torch.no_grad():
                            teacher_logits = base_model(
                                labels=tokens[eval_start_idx_unlimited:end_idx].reshape(1, -1).to(device),
                                memory=torch.cat(freeze_mask(memory), dim=-3) if memory is not None else None,
                                memory_efft_layers=args.memory_layers
                            ).logits
                            # Crop to the current window portion
                            offset = (start_idx - eval_start_idx_unlimited)
                            teacher_logits = teacher_logits[:, -args.window_size:, :].detach()

                        # Get student output with limited context
                        student_logits = base_model(
                            labels=tokens[start_idx:end_idx].reshape(1, -1).to(device),
                            memory=torch.cat(freeze_mask(memory), dim=-3),
                            memory_efft_layers=args.memory_layers
                        ).logits

                        # Compute KL divergence loss (self-distillation)
                        teacher_probs = torch.nn.functional.softmax(teacher_logits, dim=-1)
                        teacher_log_probs = torch.nn.functional.log_softmax(teacher_logits, dim=-1)
                        student_log_probs = torch.nn.functional.log_softmax(student_logits[:, -args.window_size:, :],
                                                                            dim=-1)
                        student_probs = torch.nn.functional.softmax(student_logits[:, -args.window_size:, :], dim=-1)

                        student_labels = tokens[start_idx:end_idx].reshape(1, -1).to(device)[:, -args.window_size:]
                        kl_loss = (teacher_probs * (teacher_log_probs - student_log_probs)).sum(
                            dim=-1)  # [1, seq_len]
                        rev_kl_loss = (student_probs * (student_log_probs - teacher_log_probs)).sum(dim=-1)
                        ntp_loss = (-student_log_probs.gather(dim=-1, index=student_labels.unsqueeze(
                            -1)) * target_mask).sum() / target_mask.sum()

                        optimizer.zero_grad()

                        ((rev_kl_loss.sum())).backward()
                    else:  # MIX
                        # Self-distillation: Use model output with longer context to supervise output with limited context
                        # Get teacher output with longer context (detached version)
                        with torch.no_grad():
                            teacher_logits = base_model(
                                labels=tokens[eval_start_idx_unlimited:end_idx].reshape(1, -1).to(device),
                                memory=torch.cat(freeze_mask(memory), dim=-3) if memory is not None else None,
                                memory_efft_layers=args.memory_layers
                            ).logits
                            # Crop to the current window portion
                            offset = (start_idx - eval_start_idx_unlimited)
                            teacher_logits = teacher_logits[:, -args.window_size:, :].detach()

                        # Get student output with limited context
                        student_logits = base_model(
                            labels=tokens[start_idx:end_idx].reshape(1, -1).to(device),
                            memory=torch.cat(freeze_mask(memory), dim=-3),
                            memory_efft_layers=args.memory_layers
                        ).logits

                        # Compute KL divergence loss (self-distillation)
                        teacher_probs = torch.nn.functional.softmax(teacher_logits, dim=-1)
                        teacher_log_probs = torch.nn.functional.log_softmax(teacher_logits, dim=-1)
                        student_log_probs = torch.nn.functional.log_softmax(student_logits[:, -args.window_size:, :],
                                                                            dim=-1)
                        student_probs = torch.nn.functional.softmax(student_logits[:, -args.window_size:, :], dim=-1)

                        student_labels = tokens[start_idx:end_idx].reshape(1, -1).to(device)[:, -args.window_size:]
                        kl_loss = (teacher_probs * (teacher_log_probs - student_log_probs)).sum(
                            dim=-1)  # [1, seq_len]
                        rev_kl_loss = (student_probs * (student_log_probs - teacher_log_probs)).sum(dim=-1)

                        decomposed_kl_loss = -(
                                    (student_log_probs - teacher_log_probs).detach() * student_log_probs).sum(dim=-1)
                        ntp_loss = (
                            -student_log_probs.gather(dim=-1, index=student_labels.unsqueeze(-1)).sum(dim=-1).sum(
                                dim=-1))  # / target_mask.sum()

                        optimizer.zero_grad()

                        ((kl_loss.sum() + ntp_loss) / target_mask.sum()).backward()

                    optimizer.step()
                    # for memory_ in memory:
                    #     memory_.requires_grad_(False)
                    #     memory_[...,0:-1] /= memory_[...,0:-1].norm(dim=-1, keepdim=True).clamp_min(1.0)
                    # memory[...,0:-1]
                    # memory[0:-10] = 0
            else:
                # full_param LoRA method
                model_updated.eval()
                with torch.no_grad():
                    nll = model_updated.compute_nll(tokens[eval_start_idx:end_idx].to(device))[0]

                if len(token_nlls_list) == 0:
                    token_nlls_list.append(nll.detach().cpu())
                    token_nlls_raw_list.append(nll_raw)
                    target_mask = torch.ones_like(tokens[start_idx:end_idx]).reshape(1, -1).to(device)
                else:
                    token_nlls_list.append(nll[-args.window_size:].detach().cpu())
                    token_nlls_raw_list.append(nll_raw[-args.window_size:])
                    target_mask = torch.zeros_like(tokens[start_idx:end_idx]).reshape(1, -1).to(device)
                    target_mask[..., -args.window_size:] = 1

                model_updated.train()
                for name, p in model_updated.named_parameters():
                    if "lora_" in name:
                        p.requires_grad = True
                        trainable_params.append(p)
                        p.data = p.data.float()  # fp32
                    else:
                        p.requires_grad = False

                if (start_idx // args.window_size) <= 2:
                    optimizer.param_groups[0]['lr'] = args.lr * (start_idx // args.window_size + 1) / 3.
                    print("LR Warmup to:", optimizer.param_groups[0]['lr'])
                for _ in range(args.update_step):
                    optimizer.zero_grad()

                    if args.loss_function == "NTP":
                        # Next-token prediction: Use standard NLL loss
                        nll = model_updated.compute_nll(tokens[start_idx:end_idx].to(device))[0]
                        loss = (nll * target_mask).sum() / target_mask.sum()
                    elif args.loss_function == "ST":
                        # Self-distillation: Use model output with longer context to supervise output with limited context
                        # Get teacher output with longer context (using base_model, detached version)
                        with torch.no_grad():
                            teacher_logits = base_model(
                                tokens[eval_start_idx_unlimited:end_idx].reshape(1, -1).to(device)
                            ).logits
                            # Crop to the current window portion
                            offset = (start_idx - eval_start_idx_unlimited)
                            teacher_logits = teacher_logits[:, offset:, :].detach()

                        # Get student output with limited context (using model_updated)
                        student_logits = model_updated(
                            tokens[start_idx:end_idx].reshape(1, -1).to(device)
                        ).logits

                        # Compute KL divergence loss (self-distillation)
                        teacher_probs = torch.nn.functional.softmax(teacher_logits, dim=-1)
                        student_log_probs = torch.nn.functional.log_softmax(student_logits, dim=-1)
                        kl_loss = torch.nn.functional.kl_div(
                            student_log_probs, teacher_probs, reduction='none'
                        ).sum(dim=-1)  # [1, seq_len]
                        loss = (kl_loss * target_mask).sum() / target_mask.sum()
                    else:  # MIX
                        # Cosine Similarity Self-distillation: Use cosine similarity of last layer hidden state
                        # Get teacher hidden states with longer context (using base_model, detached version)
                        with torch.no_grad():
                            teacher_outputs = base_model(
                                tokens[eval_start_idx_unlimited:end_idx].reshape(1, -1).to(device),
                                output_hidden_states=True
                            )
                            # Get last layer hidden state, crop to the current window portion
                            offset = (start_idx - eval_start_idx_unlimited)
                            teacher_hidden = teacher_outputs.hidden_states[-1][:, offset:, :].detach()

                        # Get student hidden states with limited context (using model_updated)
                        student_outputs = model_updated(
                            tokens[start_idx:end_idx].reshape(1, -1).to(device),
                            output_hidden_states=True
                        )
                        student_hidden = student_outputs.hidden_states[-1]

                        # Compute cosine similarity loss (1 - cosine_similarity)
                        cosine_sim = torch.nn.functional.cosine_similarity(
                            student_hidden, teacher_hidden, dim=-1
                        )  # [1, seq_len]
                        cosine_loss = 1.0 - cosine_sim  # [1, seq_len]
                        loss = (cosine_loss * target_mask).sum() / target_mask.sum()

                    loss.backward()
                    optimizer.step()

        # Aggregate this file's results to local_counter
        if token_nlls_list:
            token_nlls = torch.cat(token_nlls_list, dim=0)
            token_nlls_raw = torch.cat(token_nlls_raw_list, dim=0)

            all_counted = 1

            # Statistics result
            for curr_idx, is_new_word in enumerate(new_word_flag):
                if is_new_word:
                    all_counted += 1
                denom = curr_idx if not args.word_level else all_counted

                if denom % args.stat_interval == 0 and curr_idx > 0:
                    improved_word_ppl = (token_nlls[:curr_idx].to(torch.float64) / denom).sum().exp().item()
                    raw_word_ppl = (token_nlls_raw[:curr_idx].to(torch.float64) / denom).sum().exp().item()

                    if denom not in local_counter:
                        local_counter[denom] = {
                            "improved_avg": improved_word_ppl,
                            "improved_count": 1,
                            "raw_avg": raw_word_ppl,
                            "raw_count": 1,
                            "improving_ratio_percentage": (-improved_word_ppl + raw_word_ppl) / raw_word_ppl * 100
                        }
                    else:
                        # Incremental average update
                        old = local_counter[denom]
                        old["improved_avg"] = (old["improved_avg"] * old["improved_count"] + improved_word_ppl) / (
                                    old["improved_count"] + 1)
                        old["improved_count"] += 1
                        old["raw_avg"] = (old["raw_avg"] * old["raw_count"] + raw_word_ppl) / (old["raw_count"] + 1)
                        old["raw_count"] += 1
                        old["improving_ratio_percentage"] = -(old["improved_avg"] - old["raw_avg"]) / old[
                            "raw_avg"] * 100

            # Process remaining data
            denom = len(new_word_flag) if not args.word_level else all_counted
            if denom % args.stat_interval != 0:
                improved_word_ppl = (token_nlls[:len(new_word_flag)].to(torch.float64) / denom).sum().exp().item()
                raw_word_ppl = (token_nlls_raw[:len(new_word_flag)].to(torch.float64) / denom).sum().exp().item()
                denom = (denom // args.stat_interval + 1) * args.stat_interval

                if denom not in local_counter:
                    local_counter[denom] = {
                        "improved_avg": improved_word_ppl,
                        "improved_count": 1,
                        "raw_avg": raw_word_ppl,
                        "raw_count": 1,
                        "improving_ratio_percentage": (-improved_word_ppl + raw_word_ppl) / raw_word_ppl * 100
                    }
                else:
                    old = local_counter[denom]
                    old["improved_avg"] = (old["improved_avg"] * old["improved_count"] + improved_word_ppl) / (
                                old["improved_count"] + 1)
                    old["improved_count"] += 1
                    old["raw_avg"] = (old["raw_avg"] * old["raw_count"] + raw_word_ppl) / (old["raw_count"] + 1)
                    old["raw_count"] += 1
                    old["improving_ratio_percentage"] = (-old["improved_avg"] + old["raw_avg"]) / old["raw_avg"] * 100

        # print(f"[GPU{gpu_id}] {Path(file_path).name} processing completed")
        # print(local_counter)

        # ============================================================
        # MMLU evaluation: After document processing, measure the model's general capability degradation with loaded memory
        # ============================================================
        mmlu_result = None
        if args.report_mmlu:
            print(f"\n[GPU{gpu_id}] Document {Path(file_path).name} processing completed, starting MMLU evaluation (measuring general capability degradation)...")
            try:
                if not (args.full_param or args.reuse_basis) and memory is not None:
                    # For memory-based method, evaluate model with memory
                    # Since evaluate_mmlu expects standard model interface, create a wrapper here
                    class MemoryModelWrapper(torch.nn.Module):
                        def __init__(self, base_model, memory, memory_layers):
                            super().__init__()
                            self.base_model = base_model
                            self.memory = memory
                            self.memory_layers = memory_layers

                        def forward(self, input_ids, attention_mask=None, **kwargs):
                            return self.base_model(
                                input_ids,
                                attention_mask=attention_mask,
                                memory=torch.cat(self.memory, dim=-3) if self.memory is not None else None,
                                memory_efft_layers=self.memory_layers,
                                **kwargs
                            )

                        def to(self, device):
                            return self

                        def eval(self):
                            self.base_model.eval()
                            return self

                    wrapped_model = MemoryModelWrapper(base_model, memory, args.memory_layers)
                    mmlu_results, mmlu_micro, _ = evaluate_mmlu(
                        model=wrapped_model,
                        tokenizer=tokenizer,
                        dataset_name="cais/mmlu",
                        max_len=1024,
                        few_shot_k=args.mmlu_few_shot,
                        eval_batch_groups=1,
                        completion_target="choice_text",
                        device=str(device),
                    )
                elif args.full_param or args.reuse_basis:
                    # For LoRA method, directly evaluate model_updated
                    model_updated.eval()
                    mmlu_results, mmlu_micro, _ = evaluate_mmlu(
                        model=model_updated,
                        tokenizer=tokenizer,
                        dataset_name="cais/mmlu",
                        max_len=1024,
                        few_shot_k=args.mmlu_few_shot,
                        eval_batch_groups=1,
                        completion_target="choice_text",
                        device=str(device),
                    )
                else:
                    # No memory (document might be too short), skip evaluation
                    print(f"[GPU{gpu_id}] Skipping MMLU evaluation: No memory (document might be too short)")
                    mmlu_results, mmlu_micro = None, None

                if mmlu_results is not None:
                    mmlu_result = {
                        "average": mmlu_results.get('Average', None),
                        "micro": mmlu_micro,
                        "details": mmlu_results
                    }
                    print(f"[GPU{gpu_id}] {Path(file_path).name} MMLU evaluation result: "
                          f"Average={mmlu_results.get('Average', 'N/A')}, "
                          f"Micro={mmlu_micro:.4f}")
            except Exception as e:
                print(f"[GPU{gpu_id}] {Path(file_path).name} MMLU evaluation failed: {e}")
                import traceback
                traceback.print_exc()

        return {"file": file_path, "gpu_id": gpu_id, "counter": local_counter, "success": True, "mmlu": mmlu_result}

    except Exception as e:
        print(f"[GPU{gpu_id}] Error processing file {file_path}: {e}")
        import traceback
        traceback.print_exc()
        return {"file": file_path, "gpu_id": gpu_id, "counter": {}, "success": False, "error": str(e)}

    finally:
        # Clean up GPU resources regardless of success or failure
        # print(f"[GPU{gpu_id}] Cleaning up resources...")

        # Delete model objects
        if model_updated is not None and model_updated is not base_model:
            del model_updated
        if base_model is not None:
            del base_model

        # Clean up local variables
        if 'tokens' in dir():
            del tokens
        if 'optimizer' in dir() and optimizer is not None:
            del optimizer
        if 'memory' in dir() and memory is not None:
            del memory
        if 'token_nlls_list' in dir():
            del token_nlls_list
        if 'token_nlls_raw_list' in dir():
            del token_nlls_raw_list

        # Force garbage collection and empty GPU cache
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

        # print(f"[GPU{gpu_id}] Resource cleanup completed")


def main():
    """Main function, set parameters and launch worker processes"""
    parser = argparse.ArgumentParser(
        description="Locas Evaluation - PG-19 Whole Book Language Modeling",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    # =============== Data related parameters ===============
    parser.add_argument("--data_dir", type=str, default="./data/pg-19-docs",
                        help="Data directory path")
    parser.add_argument("--file_ext", type=str, default="txt",
                        help="File extension")
    parser.add_argument("--num_gpus", type=int, default=8,
                        help="Number of GPUs to use")
    parser.add_argument("--max_files", type=int, default=-1,
                        help="Maximum number of files to process, -1 means all files")

    # =============== Model related parameters ===============
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-1.7B-Base",
                        help="Model size (e.g., 1.7, 7, etc.)")
    parser.add_argument("--full_param", type=str2bool, default=False,
                        help="Whether to use full parameter fine-tuning (LoRA)")

    parser.add_argument("--reuse_basis", type=str2bool, default=False,
                        help="Whether to reuse backbone model's basis")
    parser.add_argument("--keep_expanding", type=int, default=-1,
                        help="Whether to keep expanding")
    parser.add_argument("--lora_r", type=int, default=2,
                        help="LoRA rank")
    parser.add_argument("--lora_alpha", type=int, default=None,
                        help="LoRA alpha parameter")
    parser.add_argument("--lora_dropout", type=float, default=0.00,
                        help="LoRA dropout rate")

    # =============== Training related parameters ===============
    parser.add_argument("--window_size", type=int, default=1024,
                        help="Sliding window size")
    parser.add_argument("--batch_size", type=int, default=1024,
                        help="Batch size (actual context is batch_size*2)")
    parser.add_argument("--memory_width", type=int, default=64,
                        help="Memory width")
    parser.add_argument("--memory_init", type=str, default="highest",
                        help="Memory initialization")
    parser.add_argument("--memory_layers", type=str, default=None,
                        help="Memory effective layers, comma-separated (e.g., '0,1,2'), None means all layers")
    parser.add_argument("--lr", type=float, default=1e-3,
                        help="Learning rate (for LoRA or memory)")
    parser.add_argument("--update_step", type=int, default=1,
                        help="Update steps per window")
    parser.add_argument("--loss_function", type=str, default="NTP", choices=["NTP", "ST", "MIX"],
                        help="Loss function type: NTP=next-token prediction, ST=self-distillation, MIX=mix-NTP distillation")

    # =============== Statistics related parameters ===============
    parser.add_argument("--stat_interval", type=int, default=5000,
                        help="Statistics interval (token count or word count)")
    parser.add_argument("--word_level", type=str2bool, default=False,
                        help="Whether to count by word level (True) or token level (False)")

    # =============== MMLU evaluation related parameters ===============
    parser.add_argument("--report_mmlu", type=str2bool, default=False,
                        help="Whether to evaluate MMLU after document processing to measure general capability degradation")
    parser.add_argument("--mmlu_few_shot", type=int, default=5,
                        help="Number of few-shot examples for MMLU evaluation (0 means zero-shot)")

    args = parser.parse_args()

    # For performance concerns
    if args.max_files == 1 and args.report_mmlu:
        args.report_mmlu = True
    else:
        args.report_mmlu = False
    if args.lora_alpha is None:
        args.lora_alpha = args.lora_r
    # Try to download the model

    args.num_gpus = min(args.num_gpus, torch.cuda.device_count())

    model_arch = Qwen3ForCausalLMWithMemory if "qwen3" in args.model.lower() else UALModelWithTemporalFFN

    if not os.path.exists(f"./checkpoints/hf_cache/{args.model}"):
        model_arch.from_pretrained(
            f"{args.model}",
            cache_dir=f"./checkpoints/hf_cache/{args.model}",
            local_files_only=False,
            # attn_implementation="sdpa"
        )

    if not os.path.exists(f"./checkpoints/hf_cache/tokenizers/{args.model}"):
        AutoTokenizer.from_pretrained(
            f"{args.model}",
            cache_dir=f"./checkpoints/hf_cache/tokenizers/{args.model}" if "qwen3" in args.model.lower() else None,
            local_files_only=False,
            force_download=True,
        )
    print(model_arch.from_pretrained(
        f"{args.model}",
        cache_dir=f"./checkpoints/hf_cache/{args.model}",
        local_files_only=True,
        # attn_implementation="sdpa"
    ))

    print("Download success!")
    # Process memory_layers parameter
    if args.memory_layers is not None and args.memory_layers.strip():
        try:
            args.memory_layers = [int(x.strip()) for x in args.memory_layers.split(",") if x.strip()]
        except ValueError:
            print(f"Warning: Unable to parse memory_layers parameter '{args.memory_layers}', using default value None")
            args.memory_layers = None
    else:
        args.memory_layers = None

    # Print configuration info
    print("=" * 60)
    print("Locas PG-19 Experiment Script")
    print("=" * 60)
    print(f"Data directory: {args.data_dir}")
    print(f"Model: {args.model}")
    print(f"Number of GPUs: {args.num_gpus}")
    print(f"Full parameter LoRA: {args.full_param}")
    if not args.full_param:
        print(f"Memory width: {args.memory_width}")
        print(f"Memory initialization: {args.memory_init}")
    else:
        print(f"LoRA width: {args.lora_r}")
        print(f"LoRA strength: {args.lora_alpha / args.lora_r}")
    print(f"Window size: {args.window_size}")
    loss_func_names = {"NTP": "Next-Token Prediction", "ST": "Self-Distillation (KL)",
                       "MIX": "Cosine Similarity Distillation"}
    print(f"Loss function: {args.loss_function} ({loss_func_names.get(args.loss_function, args.loss_function)})")
    print(f"Statistics interval: {args.stat_interval}")
    print("=" * 60)

    # Get file list
    files = list_files_by_ext(args.data_dir, args.file_ext)
    if args.max_files > 0:
        files = files[:args.max_files]

    print(f"Found {len(files)} files to process")

    if len(files) == 0:
        print("Error: No files found!")
        return

    # Actual number of workers (not exceeding GPU count and file count)
    num_workers = min(args.num_gpus, len(files))

    print(f"\nStarting parallel processing with {num_workers} GPUs...")
    print("Scheduling strategy: Each GPU processes one file at a time, next file assigned after completion\n")

    # ============================================================
    # Single-worker mode: Run directly in main process, supports interactive debugging (e.g., IPython.embed())
    # ============================================================
    if num_workers == 1:
        print("[Single-Worker Mode] Running directly in main process, supports interactive debugging (e.g., IPython.embed())\n")
        results = []
        for file_idx, file_path in enumerate(files):
            print(f"[Processing] File {file_idx + 1}/{len(files)}: {Path(file_path).name}")
            result = process_single_file((file_path, 0, args))
            results.append(result)
            status = "Success" if result["success"] else "Failed"
            print(f"[Completed] File {file_idx + 1}/{len(files)}: {Path(file_path).name} - {status}")
    else:
        # ============================================================
        # Multi-worker mode: Use ProcessPoolExecutor for parallel processing
        # ============================================================
        # Core scheduling logic: Ensure each GPU has only one task at a time
        # Use ProcessPoolExecutor + as_completed to implement completion-order scheduling
        # ============================================================

        results = []
        file_queue = list(enumerate(files))  # [(idx, file_path), ...]

        # GPU availability tracking
        gpu_available = {i: True for i in range(args.num_gpus)}

        # Mapping from future to (file_idx, gpu_id)
        future_to_info = {}

        # Use spawn method to create process pool
        ctx = get_context('spawn')

        with ProcessPoolExecutor(max_workers=num_workers, mp_context=ctx) as executor:
            # Initial submission: Assign one task to each GPU
            for gpu_id in range(num_workers):
                if file_queue:
                    file_idx, file_path = file_queue.pop(0)
                    gpu_available[gpu_id] = False
                    future = executor.submit(process_single_file, (file_path, gpu_id, args))
                    future_to_info[future] = (file_idx, gpu_id, file_path)
                    print(f"[Scheduled] File {file_idx + 1}/{len(files)} -> GPU{gpu_id}: {Path(file_path).name}")

            # Loop to wait for task completion and assign new tasks
            while future_to_info:
                # Wait for any task to complete
                for future in as_completed(future_to_info):
                    file_idx, gpu_id, file_path = future_to_info.pop(future)

                    try:
                        result = future.result()
                        results.append(result)
                        status = "Success" if result["success"] else "Failed"
                        print(
                            f"[Completed] File {file_idx + 1}/{len(files)} (GPU{gpu_id}): {Path(file_path).name} - {status}")
                    except Exception as e:
                        print(f"[Error] File {file_idx + 1}/{len(files)} (GPU{gpu_id}): {e}")
                        results.append({
                            "file": file_path,
                            "gpu_id": gpu_id,
                            "counter": {},
                            "success": False,
                            "error": str(e)
                        })

                    # Mark GPU as available
                    gpu_available[gpu_id] = True

                    # If there are files waiting, assign to this newly available GPU
                    if file_queue:
                        next_file_idx, next_file_path = file_queue.pop(0)
                        gpu_available[gpu_id] = False
                        new_future = executor.submit(process_single_file, (next_file_path, gpu_id, args))
                        future_to_info[new_future] = (next_file_idx, gpu_id, next_file_path)
                        print(
                            f"[Scheduled] File {next_file_idx + 1}/{len(files)} -> GPU{gpu_id}: {Path(next_file_path).name}")

                    # Break out of as_completed loop, re-enter to handle next completed task
                    break

    # ============================================================
    # Collect and merge all counters
    # ============================================================
    print("\n" + "=" * 60)
    print("All tasks completed, merging results...")
    print("=" * 60)

    success_count = sum(1 for r in results if r["success"])
    print(f"Successfully processed files: {success_count}/{len(files)}")

    # Collect all counters
    all_counters = [r["counter"] for r in results if r["success"] and r["counter"]]

    if all_counters:
        # Merge all counters
        merged_counter = merge_counters(all_counters)

        print("\n=== Final Statistics ===")
        for key in sorted(merged_counter.keys()):
            raw_avg = merged_counter[key]['raw'].avg
            imp_avg = merged_counter[key]['improved'].avg
            count = merged_counter[key]['raw'].count

            if raw_avg > 0:
                improvement = ((raw_avg - imp_avg) / raw_avg * 100)
            else:
                improvement = 0.0

            print(f"Position {key}: Raw PPL={raw_avg:.4f}, Improved PPL={imp_avg:.4f}, "
                  f"Improvement={improvement:.4f}%, Samples={count}")
    else:
        print("⚠ No statistics collected")

    # Print failed files
    failed = [r for r in results if not r["success"]]
    if failed:
        print(f"\nFailed files ({len(failed)}):")
        for r in failed:
            print(f"  - {r['file']}: {r.get('error', 'Unknown error')}")


if __name__ == "__main__":
    main()