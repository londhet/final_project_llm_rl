from __future__ import annotations

import argparse
import gc
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

from llm_rl_final_proj.data.ultrafeedback import GenerationExample
from llm_rl_final_proj.models.load import (
    load_inference_model_and_tokenizer,
    load_reward_model_and_tokenizer,
    resolve_adapter_path,
)
from llm_rl_final_proj.offline.evaluation import generate_samples
from llm_rl_final_proj.reward_model.evaluation import score_prompt_response_pairs


@dataclass
class CandidateSpec:
    name: str
    adapter_path: Optional[str]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Generate a policy submission by reward-model reranking over a fixed policy family."
    )
    ap.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument(
        "--candidate_adapter_path",
        action="append",
        default=[],
        help="Path to a LoRA adapter directory. Repeat this flag to provide multiple candidates.",
    )
    ap.add_argument(
        "--candidate_name",
        action="append",
        default=[],
        help="Optional display name for each candidate adapter; defaults to adapter basename.",
    )
    ap.add_argument(
        "--include_base_model",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Whether to include the base model (no adapter) as one candidate.",
    )
    ap.add_argument("--reward_model_name", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--reward_adapter_path", type=str, required=True)
    ap.add_argument("--prompts_jsonl", type=str, required=True)
    ap.add_argument("--output_jsonl", type=str, required=True)
    ap.add_argument("--summary_json", type=str, default="")
    ap.add_argument("--per_device_eval_batch_size", type=int, default=8)
    ap.add_argument("--reward_batch_size", type=int, default=16)
    ap.add_argument("--max_prompt_tokens", type=int, default=700)
    ap.add_argument("--max_new_tokens", type=int, default=256)
    ap.add_argument("--max_response_tokens", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top_p", type=float, default=1.0)
    return ap.parse_args()


def _load_generation_examples(path: Path) -> List[GenerationExample]:
    examples: List[GenerationExample] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row: Dict[str, Any] = json.loads(line)
            examples.append(
                GenerationExample(
                    row_id=str(row["row_id"]),
                    prompt_messages=list(row.get("prompt_messages", [])),
                    prompt_text=str(row.get("prompt_text", "")),
                    reference_response_text=row.get("reference_response_text"),
                )
            )
    return examples


def _build_candidate_specs(args: argparse.Namespace) -> List[CandidateSpec]:
    adapter_paths: List[str] = [str(x) for x in args.candidate_adapter_path if str(x).strip()]
    candidate_names: List[str] = [str(x).strip() for x in args.candidate_name if str(x).strip()]
    specs: List[CandidateSpec] = []

    if args.include_base_model:
        specs.append(CandidateSpec(name="base_model", adapter_path=None))

    for idx, adapter_path_raw in enumerate(adapter_paths):
        adapter_path = resolve_adapter_path(adapter_path_raw)
        if idx < len(candidate_names):
            name = candidate_names[idx]
        else:
            name = Path(adapter_path).parent.name + "_" + Path(adapter_path).name
        specs.append(CandidateSpec(name=name, adapter_path=adapter_path))

    if not specs:
        raise ValueError(
            "No candidates provided. Pass at least one --candidate_adapter_path or --include_base_model."
        )
    return specs


def _release_torch_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    examples = _load_generation_examples(Path(args.prompts_jsonl))
    if not examples:
        raise RuntimeError("No prompt rows found in prompts_jsonl.")
    candidate_specs = _build_candidate_specs(args)

    candidate_generations: List[List[Dict[str, Any]]] = []
    for spec in candidate_specs:
        loaded_policy = load_inference_model_and_tokenizer(
            args.model_name,
            device=device,
            dtype=dtype,
            adapter_path=spec.adapter_path,
        )
        rows = generate_samples(
            loaded_policy.model,
            loaded_policy.tokenizer,
            examples,
            device=device,
            max_prompt_tokens=args.max_prompt_tokens,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            batch_size=args.per_device_eval_batch_size,
        )
        if len(rows) != len(examples):
            raise RuntimeError(
                f"Candidate {spec.name} produced {len(rows)} rows for {len(examples)} prompts."
            )
        for i, (generated, ex) in enumerate(zip(rows, examples)):
            if str(generated.get("row_id")) != ex.row_id:
                raise RuntimeError(
                    f"Row-id mismatch for candidate {spec.name} at index {i}: "
                    f"{generated.get('row_id')} != {ex.row_id}"
                )
        candidate_generations.append(rows)
        del loaded_policy
        _release_torch_memory()

    reward_adapter_path = resolve_adapter_path(args.reward_adapter_path)
    loaded_reward = load_reward_model_and_tokenizer(
        args.reward_model_name,
        device=device,
        dtype=dtype,
        adapter_path=reward_adapter_path,
    )

    per_candidate_scores: List[List[float]] = []
    for spec, rows in zip(candidate_specs, candidate_generations):
        scoring_rows = []
        for ex, row in zip(examples, rows):
            scoring_rows.append(
                {
                    "row_id": f"{ex.row_id}::{spec.name}",
                    "prompt_messages": ex.prompt_messages,
                    "prompt_text": ex.prompt_text,
                    "response_text": str(row["model_response"]),
                }
            )
        scores = score_prompt_response_pairs(
            loaded_reward.model,
            loaded_reward.tokenizer,
            scoring_rows,
            max_prompt_tokens=args.max_prompt_tokens,
            max_response_tokens=args.max_response_tokens,
            per_device_batch_size=args.reward_batch_size,
            device=device,
        )
        per_candidate_scores.append(scores)

    out_rows: List[Dict[str, Any]] = []
    wins_per_candidate = [0 for _ in candidate_specs]
    avg_rm_per_candidate = [
        float(sum(scores) / max(1, len(scores))) for scores in per_candidate_scores
    ]

    for row_idx, ex in enumerate(examples):
        best_idx = max(
            range(len(candidate_specs)),
            key=lambda c_idx: float(per_candidate_scores[c_idx][row_idx]),
        )
        wins_per_candidate[best_idx] += 1
        chosen_row = candidate_generations[best_idx][row_idx]
        out_rows.append(
            {
                "row_id": ex.row_id,
                "prompt_text": ex.prompt_text,
                "response_text": str(chosen_row["model_response"]),
                "generated_num_tokens": chosen_row.get("generated_num_tokens"),
                "selected_candidate_name": candidate_specs[best_idx].name,
                "selected_reward_score": float(per_candidate_scores[best_idx][row_idx]),
            }
        )

    out_path = Path(args.output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for row in out_rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")

    summary = {
        "model_name": args.model_name,
        "reward_model_name": args.reward_model_name,
        "reward_adapter_path": reward_adapter_path,
        "prompt_count": len(examples),
        "output_jsonl": str(out_path),
        "candidate_family": [
            {
                "name": spec.name,
                "adapter_path": spec.adapter_path,
                "average_reward_score": avg_rm_per_candidate[idx],
                "times_selected": int(wins_per_candidate[idx]),
            }
            for idx, spec in enumerate(candidate_specs)
        ],
        "generation_params": {
            "max_prompt_tokens": args.max_prompt_tokens,
            "max_new_tokens": args.max_new_tokens,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "per_device_eval_batch_size": args.per_device_eval_batch_size,
        },
        "reward_scoring_params": {
            "max_response_tokens": args.max_response_tokens,
            "reward_batch_size": args.reward_batch_size,
        },
    }
    text = json.dumps(summary, indent=2, sort_keys=True)
    print(text)

    if args.summary_json:
        summary_path = Path(args.summary_json)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
