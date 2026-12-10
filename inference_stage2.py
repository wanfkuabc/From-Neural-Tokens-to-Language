"""Standalone inference script for Dual-View EEG-to-Text (Stage 2 checkpoint)."""

import argparse
import json
import os

import torch
from transformers import AutoTokenizer, BitsAndBytesConfig

from constants import id2label as default_id2label
from model_txt_source import EEGModelForCausalLM
from train_stage2 import (
    load_stage_b_parameters,
    move_non_llm_modules_to_device,
    run_post_training_inference,
    set_seed,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run EEG-to-text inference with a trained Stage-2 checkpoint."
    )
    parser.add_argument("--model_path", type=str, required=True, help="Trained Stage-2 output directory.")
    parser.add_argument(
        "--llm_backbone_name_or_path",
        type=str,
        default=None,
        help="Optional base LLM path (if omitted, loads from <model_path>/llm).",
    )
    parser.add_argument("--eeg_dataset", type=str, required=True, help="Path to EEG .pth dataset.")
    parser.add_argument("--splits_path", type=str, required=True, help="Path to split .pth file.")
    parser.add_argument("--image_dir", type=str, required=True, help="Path to image/caption directory.")
    parser.add_argument("--dest", type=str, required=True, help="Output CSV path for generated captions.")
    parser.add_argument("--split_name", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument("-sn", "--split_num", type=int, default=0)
    parser.add_argument("-sub", "--subject", type=int, default=0)
    parser.add_argument("-tl", "--time_low", type=int, default=20)
    parser.add_argument("-th", "--time_high", type=int, default=460)
    parser.add_argument("--max_new_tokens", type=int, default=24)
    parser.add_argument("--load_in_8bit", action="store_true")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def load_id2label(model_path: str):
    id2label_path = os.path.join(model_path, "id2label.json")
    if os.path.isfile(id2label_path):
        with open(id2label_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        return {int(k): v for k, v in raw.items()}
    return {int(k): v for k, v in default_id2label.items()}


def main():
    args = parse_args()
    set_seed(args.seed)

    eeg_encoder_path = os.path.join(args.model_path, "eeg_encoder")
    llm_path = args.llm_backbone_name_or_path or os.path.join(args.model_path, "llm")
    args.llm_backbone_name_or_path = llm_path

    load_kwargs = {"llm_low_cpu_mem_usage": True}
    if args.load_in_8bit:
        load_kwargs["llm_quantization_config"] = BitsAndBytesConfig(
            load_in_8bit=True,
            load_in_4bit=False,
        )

    model = EEGModelForCausalLM.from_separate_pretrained(
        eeg_encoder_path=eeg_encoder_path,
        llm_path=llm_path,
        use_lora=False,
        **load_kwargs,
    )
    load_stage_b_parameters(model=model, stage_b_ckpt=args.model_path)
    move_non_llm_modules_to_device(model=model, device=args.device)

    tokenizer_src = args.model_path if os.path.isfile(os.path.join(args.model_path, "tokenizer_config.json")) else llm_path
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_src)
    tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "left"

    id2label = load_id2label(args.model_path)

    os.makedirs(os.path.dirname(os.path.abspath(args.dest)), exist_ok=True)
    run_post_training_inference(
        model=model,
        tokenizer=tokenizer,
        args=args,
        id2label=id2label,
        save_path=args.dest,
        split_name=args.split_name,
        max_new_tokens=args.max_new_tokens,
    )


if __name__ == "__main__":
    main()
