# -*- coding: utf-8 -*-
"""
Evaluate MMLU with (standard) option selection by NLL over the completion tokens,
and report grouped accuracies in ['Humanities', 'Social Science', 'STEM', 'Other'] plus overall macro/micro.

Key protocol fixes vs your original:
- Uses the OG MMLU prompt template with subject intro line:
  "The following are multiple choice questions (with answers) about {subject}."
- Defaults to scoring answer LETTER completions (" A"/" B"/" C"/" D"), which matches the most common reported setup.
- Uses sum-NLL (equivalently, max log-likelihood) over completion tokens; log_softmax is computed in fp32.
- Avoids overriding BOS/EOS tokens; only sets pad_token if missing, using eos_token when possible.
- Supports max_len auto-resolve to the model context window if --max_len <= 0.
- Prints overall Macro (over subjects) and Micro (over questions), and per-group Macro/Micro.

Usage examples:
  Zero-shot + letter completion (recommended):
    python eval_mmlu_avg_nll_grouped.py --model_name your/model --few_shot_k 0 --completion_target letter

  5-shot + letter completion:
    python eval_mmlu_avg_nll_grouped.py --model_name your/model --few_shot_k 5 --completion_target letter
"""

import os
import argparse
from typing import List, Dict, Any, Optional
from collections import defaultdict, OrderedDict

import torch
import tqdm
import numpy as np
from datasets import load_dataset, load_from_disk, get_dataset_config_names
from transformers import AutoTokenizer, AutoModelForCausalLM

HAS_UAL = False

LETTERS = ["A", "B", "C", "D"]

# ==== MMLU Subject-to-Category Mapping (57 subjects fully covered; unknown subjects fall back to Other) ====
MMLU_CATEGORY_MAP: Dict[str, str] = {
    # Humanities
    "high_school_us_history": "Humanities",
    "high_school_world_history": "Humanities",
    "high_school_european_history": "Humanities",
    "moral_disputes": "Humanities",
    "moral_scenarios": "Humanities",
    "philosophy": "Humanities",
    "prehistory": "Humanities",
    "world_religions": "Humanities",
    "formal_logic": "Humanities",
    "jurisprudence": "Humanities",
    "professional_law": "Humanities",
    "international_law": "Humanities",
    "logical_fallacies": "Humanities",

    # Social Science
    "econometrics": "Social Science",
    "high_school_geography": "Social Science",
    "high_school_government_and_politics": "Social Science",
    "high_school_macroeconomics": "Social Science",
    "high_school_microeconomics": "Social Science",
    "high_school_psychology": "Social Science",
    "professional_psychology": "Social Science",
    "public_relations": "Social Science",
    "security_studies": "Social Science",
    "sociology": "Social Science",
    "us_foreign_policy": "Social Science",
    "human_sexuality": "Social Science",

    # STEM
    "abstract_algebra": "STEM",
    "astronomy": "STEM",
    "college_biology": "STEM",
    "college_chemistry": "STEM",
    "college_computer_science": "STEM",
    "college_mathematics": "STEM",
    "college_physics": "STEM",
    "computer_security": "STEM",
    "conceptual_physics": "STEM",
    "electrical_engineering": "STEM",
    "elementary_mathematics": "STEM",
    "high_school_biology": "STEM",
    "high_school_chemistry": "STEM",
    "high_school_computer_science": "STEM",
    "high_school_mathematics": "STEM",
    "high_school_physics": "STEM",
    "high_school_statistics": "STEM",
    "machine_learning": "STEM",

    # Other
    "anatomy": "Other",
    "business_ethics": "Other",
    "clinical_knowledge": "Other",
    "college_medicine": "Other",
    "global_facts": "Other",
    "human_aging": "Other",
    "management": "Other",
    "marketing": "Other",
    "medical_genetics": "Other",
    "miscellaneous": "Other",
    "nutrition": "Other",
    "professional_accounting": "Other",
    "professional_medicine": "Other",
    "virology": "Other",
}
CATEGORY_ORDER = ["Humanities", "Social Science", "STEM", "Other"]

# OG prompt quirk: historical scripts often ended up with double-space after "about"
# (template has a space and format_subject prepends a space). Keeping True improves reproducibility.
EMULATE_DOUBLE_SPACE_BUG = True


# ===== Utility Functions =====
def extract_choices_and_answer(row: Dict[str, Any]):
    """
    Adapts to common fields in 'hendrycks_test' and 'cais/mmlu':
    - row["question"]: question stem
    - row["choices"]: List[str], 4 options
    - row["answer"]: character 'A'~'D' or 0..3 / option text, unified to index
    """
    choices = row["choices"]
    ans = row["answer"]
    if isinstance(ans, str):
        s = ans.strip()
        if s.upper() in "ABCD":
            ans_idx = "ABCD".index(s.upper())
        else:
            # Some versions store the answer as the full option text; fall back to text matching
            ans_idx = choices.index(s)
    else:
        ans_idx = int(ans)
    return choices, ans_idx


def format_subject(subject: str, emulate_double_space_bug: bool = True) -> str:
    s = " ".join(subject.split("_"))
    return (" " + s) if emulate_double_space_bug else s


def format_example(question: str, choices: List[str], answer_letter: Optional[str]) -> str:
    out = question.strip()
    for i, c in enumerate(choices):
        out += f"\n{LETTERS[i]}. {c}"
    out += "\nAnswer:"
    if answer_letter is not None:
        out += f" {answer_letter}\n\n"
    return out


def build_fewshot_blocks(dev_split, k: int) -> List[str]:
    blocks = []
    for i in range(min(k, len(dev_split))):
        r = dev_split[i]
        ch, ans_idx = extract_choices_and_answer(r)
        blocks.append(format_example(r["question"], ch, LETTERS[ans_idx]))
    return blocks


def make_prompt(subject: str, question: str, choices: List[str], fewshot_blocks: List[str]) -> str:
    intro = (
        "The following are multiple choice questions (with answers) about {}.\n\n"
        .format(format_subject(subject, emulate_double_space_bug=EMULATE_DOUBLE_SPACE_BUG))
    )
    head = intro + "".join(fewshot_blocks)
    # test example has no answer filled in; ends with "Answer:"
    return head + format_example(question, choices, answer_letter=None)


def resolve_max_len(user_max_len: int, model, tokenizer) -> int:
    if user_max_len is not None and user_max_len > 0:
        return int(user_max_len)

    # auto-resolve
    model_max = getattr(model.config, "max_position_embeddings", None)
    tok_max = getattr(tokenizer, "model_max_length", None)
    candidates = []
    if isinstance(model_max, int) and 0 < model_max < 100000:
        candidates.append(model_max)
    if isinstance(tok_max, int) and 0 < tok_max < 100000:
        candidates.append(tok_max)
    return int(min(candidates)) if candidates else 2048


def build_inp_and_mask(tokenizer, prompt: str, completion: str, max_len: int):
    """
    Returns:
      input_ids: [max_len] padded on the right
      tgt_mask : [max_len] set to 1 for the completion span
    Truncation strategy: try to preserve the entire completion; truncate from the left of the prompt if necessary.
    """
    tok_q = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    tok_a = tokenizer(completion, return_tensors="pt", add_special_tokens=False)
    q_ids = tok_q["input_ids"][0]
    a_ids = tok_a["input_ids"][0]

    Lq, La = q_ids.shape[0], a_ids.shape[0]
    if Lq + La > max_len:
        keep_q = max_len - La
        if keep_q <= 0:
            # completion itself doesn't fit: keep tail of completion
            a_ids = a_ids[-max_len:]
            q_ids = q_ids[:0]
            Lq, La = 0, a_ids.shape[0]
        else:
            q_ids = q_ids[-keep_q:]
            Lq = q_ids.shape[0]

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    input_ids = torch.full((max_len,), pad_id, dtype=torch.long)
    tgt_mask = torch.zeros((max_len,), dtype=torch.long)

    input_ids[:Lq] = q_ids
    input_ids[Lq:Lq + La] = a_ids
    tgt_mask[Lq:Lq + La] = 1
    return input_ids, tgt_mask


@torch.no_grad()
def batch_sum_nll(
    model,
    input_ids: torch.Tensor,   # [B, L]
    tgt_mask: torch.Tensor,    # [B, L], completion span = 1
    pad_token_id: int,
    device: torch.device,
) -> torch.Tensor:
    """
    Compute the sum NLL for each sample (prompt+completion), aggregated only over the completion span.
    (Equivalent to selecting the option with the maximum log-likelihood)
    """
    input_ids = input_ids.to(device)
    tgt_mask = tgt_mask.to(device)
    attention_mask = (input_ids != pad_token_id).long()

    # Truncate sequence length based on attention_mask to avoid wasting computation on excessive pad tokens
    max_valid_len = attention_mask.sum(dim=1).max().item()
    input_ids = input_ids[:, :max_valid_len]
    tgt_mask = tgt_mask[:, :max_valid_len]
    attention_mask = attention_mask[:, :max_valid_len]

    outputs = model(input_ids=input_ids, attention_mask=attention_mask)

    # fp32 log_softmax improves numerical stability under fp16/bf16 inference
    logits = outputs.logits[:, :-1, :].float()              # [B, L-1, V]
    log_probs = torch.log_softmax(logits, dim=-1)           # [B, L-1, V]
    labels = input_ids[:, 1:]                               # [B, L-1]
    mask = tgt_mask[:, 1:]                                  # [B, L-1]

    nll = -log_probs.gather(dim=-1, index=labels.unsqueeze(-1)).squeeze(-1)  # [B, L-1]
    nll = nll * mask
    return nll.sum(dim=-1)                                  # [B]


def summarize_by_categories(subject2counts: Dict[str, List[int]]):
    """
    Output:
      - Per category: macro (uniform over subjects) and micro (uniform over questions)
      - Overall: macro-over-subjects and micro-over-questions
    """
    subj_acc = {s: (c / n) for s, (c, n) in subject2counts.items() if n > 0}

    # Overall
    overall_macro = float(np.mean(list(subj_acc.values()))) if subj_acc else float("nan")
    total_c = sum(v[0] for v in subject2counts.values())
    total_n = sum(v[1] for v in subject2counts.values())
    overall_micro = total_c / max(1, total_n)

    # Categories
    buckets = defaultdict(list)                  # macro: list of subject acc
    buckets_micro = defaultdict(lambda: [0, 0])  # micro: [correct, total]
    unknown_subjects = []

    for s, acc in subj_acc.items():
        cat = MMLU_CATEGORY_MAP.get(s, None)
        if cat is None:
            cat = "Other"
            unknown_subjects.append(s)
        buckets[cat].append(acc)
        c, n = subject2counts[s]
        buckets_micro[cat][0] += c
        buckets_micro[cat][1] += n

    def pct(x: float) -> float:
        return round(100.0 * x, 1)

    results = OrderedDict()
    print("\n===== Grouped Results (macro/micro) =====")
    for cat in CATEGORY_ORDER:
        if len(buckets[cat]) == 0:
            results[f"{cat} (macro)"] = float("nan")
            results[f"{cat} (micro)"] = float("nan")
            continue
        macro = float(np.mean(buckets[cat]))
        micro = buckets_micro[cat][0] / max(1, buckets_micro[cat][1])
        results[f"{cat} (macro)"] = pct(macro)
        results[f"{cat} (micro)"] = pct(micro)
        print(f"[Group] {cat:15s}  subjects={len(buckets[cat]):2d}  "
              f"macro={pct(macro):5.1f}  micro={pct(micro):5.1f}  "
              f"(correct={buckets_micro[cat][0]}/total={buckets_micro[cat][1]})")

    results["Overall (macro over subjects)"] = pct(overall_macro)
    results["Overall (micro over questions)"] = pct(overall_micro)

    if unknown_subjects:
        unknown_subjects = sorted(set(unknown_subjects))
        print(f"\n[Warn] {len(unknown_subjects)} subjects not in MMLU_CATEGORY_MAP; assigned to 'Other':")
        print("       " + ", ".join(unknown_subjects))

    print("\n===== Overall =====")
    print(f"Overall (macro over subjects): {pct(overall_macro):5.1f}")
    print(f"Overall (micro over questions): {pct(overall_micro):5.1f}  (correct={total_c}/total={total_n})")

    return results, overall_micro


# ===== Main Evaluation Pipeline =====
def evaluate_mmlu(
    model,
    tokenizer,
    *,
    dataset_name: str = "hendrycks_test",  # or "cais/mmlu"
    max_len: int = 0,                      # <=0 -> auto resolve
    few_shot_k: int = 0,
    eval_batch_groups: int = 16,           # Number of questions per batch (each question has 4 completions)
    completion_target: str = "letter",     # "letter" or "choice_text"
    device: str = "cuda",
):
    model.eval()
    device = torch.device(device if torch.cuda.is_available() else "cpu")
    model.to(device)

    max_len = resolve_max_len(max_len, model, tokenizer)
    print(f"[Info] Using max_len={max_len}")

    # subjects: prefer dataset configs (ensures coverage), fallback to map keys
    try:
        available_subjects = list(get_dataset_config_names(dataset_name))
    except Exception:
        available_subjects = list(MMLU_CATEGORY_MAP.keys())

    # Keep deterministic order similar to many scripts
    subjects = [s for s in available_subjects if s in set(available_subjects) and s not in ["all", "auxiliary_train"]]
    subjects = sorted(subjects)

    # Few-shot support: prefer 'dev', then 'validation'; degrade to zero-shot if missing

    def load_fewshot_blocks(subj: str, k: int) -> List[str]:
        if k <= 0:
            return []
        for split_name in ["dev", "validation"]:
            cache_dir = f"./checkpoints/hf_cache/{dataset_name}/{subj}/{split_name}"
            try:
                if os.path.exists(cache_dir):
                    dev_split = load_from_disk(cache_dir)
                else:
                    dev_split = load_dataset(dataset_name, subj, split=split_name)
                    os.makedirs(cache_dir, exist_ok=True)
                    dev_split.save_to_disk(cache_dir)
                return build_fewshot_blocks(dev_split, k)
            except Exception:
                continue
        return []

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    subject2counts: Dict[str, List[int]] = {}

    overall_correct, overall_total = 0, 0
    missing_subjects = []

    for subj in subjects:
        # Try test first, fall back to validation
        test_split = None
        used_split_name = None
        for split_name in ["test", "validation"]:
            cache_dir = f"./checkpoints/hf_cache/{dataset_name}/{subj}/{split_name}"
            try:
                if os.path.exists(cache_dir):
                    test_split = load_from_disk(cache_dir)
                    used_split_name = split_name
                    break
                else:
                    test_split = load_dataset(dataset_name, subj, split=split_name)
                    os.makedirs(cache_dir, exist_ok=True)
                    test_split.save_to_disk(cache_dir)
                    used_split_name = split_name
                    break
            except Exception:
                test_split = None

        if test_split is None or len(test_split) == 0:
            missing_subjects.append(subj)
            continue

        dev_blocks = load_fewshot_blocks(subj, few_shot_k)

        num_correct, num_total = 0, 0
        group_inputs, group_masks, group_keys = [], [], []

        for j in tqdm.tqdm(range(len(test_split)), dynamic_ncols=True):
            row = test_split[j]
            choices, ans_idx = extract_choices_and_answer(row)
            prompt = make_prompt(subj, row["question"], choices, dev_blocks)

            if completion_target == "letter":
                completions = [f" {L}" for L in LETTERS[:len(choices)]]
            elif completion_target == "choice_text":
                # Not recommended for comparing to standard reports, but kept for compatibility.
                completions = [f" {LETTERS[i]}. {choices[i]}" for i in range(len(choices))]
            else:
                raise ValueError("completion_target must be 'letter' or 'choice_text'")

            for comp in completions:
                ids, msk = build_inp_and_mask(tokenizer, prompt, comp, max_len)
                group_inputs.append(ids)
                group_masks.append(msk)
                group_keys.append(j)

            # Flush a batch (counted by questions)
            if len(group_keys) // 4 >= eval_batch_groups or j == len(test_split) - 1:
                input_ids = torch.stack(group_inputs, dim=0)  # [B*4, L]
                tgt_mask = torch.stack(group_masks, dim=0)    # [B*4, L]
                with torch.no_grad():
                    sum_nll = batch_sum_nll(model, input_ids, tgt_mask, pad_id, device)  # [B*4]
                sum_nll = sum_nll.to(torch.float32).cpu().numpy()

                # Select the option with the lowest NLL for each question
                for g_start in range(0, len(group_keys), 4):
                    if g_start + 3 >= len(group_keys):
                        break
                    qid = group_keys[g_start]
                    scores = sum_nll[g_start:g_start + 4]
                    pred_idx = int(np.argmin(scores))
                    gold_idx = extract_choices_and_answer(test_split[qid])[1]

                    num_total += 1
                    num_correct += int(pred_idx == gold_idx)

                group_inputs.clear()
                group_masks.clear()
                group_keys.clear()

        acc = num_correct / max(1, num_total)
        subject2counts[subj] = [num_correct, num_total]
        overall_correct += num_correct
        overall_total += num_total
        print(f"[{subj:35s}] acc={acc:.4f}  (n={num_total}, split={used_split_name})")

    if missing_subjects:
        missing_subjects = sorted(set(missing_subjects))
        print(f"\n[Warn] Skipped {len(missing_subjects)} subjects (no usable split found):")
        print("       " + ", ".join(missing_subjects))

    # Grouped statistics + overall
    grouped, micro_overall = summarize_by_categories(subject2counts)

    return grouped, micro_overall, subject2counts


# ===== CLI & Model Loading =====
def build_parser():
    p = argparse.ArgumentParser(description="Evaluate on MMLU with NLL option selection + grouped macro/micro metrics")
    p.add_argument("--model_name", type=str, default="./checkpoints/hunyuanNT-0.5b/checkpoint-35000")
    p.add_argument("--peft_dim", type=int, default=-1)
    p.add_argument("--max_len", type=int, default=0, help="<=0 uses model/tokenizer context window")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tf32", action="store_true")
    p.add_argument("--few_shot_k", type=int, default=5, help="0 for zero-shot; e.g., 5 for 5-shot")
    p.add_argument("--eval_batch_groups", type=int, default=16, help="batch size in questions (each has 4 completions)")
    p.add_argument("--completion_target", type=str, default="letter", choices=["letter", "choice_text"])
    p.add_argument("--dataset_name", type=str, default="cais/mmlu", choices=["hendrycks_test", "cais/mmlu"])
    p.add_argument("--device", type=str, default="cuda")
    return p


def _safe_load_hf_causallm(model_name: str):
    try:
        return AutoModelForCausalLM.from_pretrained(model_name, attn_implementation="sdpa")
    except TypeError:
        # older transformers may not accept attn_implementation
        return AutoModelForCausalLM.from_pretrained(model_name)


if __name__ == "__main__":
    args = build_parser().parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if args.tf32 and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    model = _safe_load_hf_causallm(args.model_name)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    # Avoid overriding BOS/EOS; only ensure pad token exists.
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is not None:
            tokenizer.pad_token = tokenizer.eos_token
        else:
            tokenizer.add_special_tokens({"pad_token": "[PAD]"})
            model.resize_token_embeddings(len(tokenizer))

    # Keep config ids consistent
    if getattr(model.config, "pad_token_id", None) is None:
        model.config.pad_token_id = tokenizer.pad_token_id
    if getattr(model.config, "eos_token_id", None) is None and tokenizer.eos_token_id is not None:
        model.config.eos_token_id = tokenizer.eos_token_id
    if getattr(model.config, "bos_token_id", None) is None and tokenizer.bos_token_id is not None:
        model.config.bos_token_id = tokenizer.bos_token_id

    torch.set_float32_matmul_precision("medium")

    # Evaluation
    evaluate_mmlu(
        model=model,
        tokenizer=tokenizer,
        dataset_name=args.dataset_name,
        max_len=args.max_len,
        few_shot_k=args.few_shot_k,
        eval_batch_groups=args.eval_batch_groups,
        completion_target=args.completion_target,
        device=args.device,
    )