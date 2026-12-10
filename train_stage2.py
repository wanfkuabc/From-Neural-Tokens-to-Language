# Three-stage EEG-to-text fine-tuning:
# Stage A: image-based dual-view warm-up
# Stage B: image-EEG cross-modal adaptation
# Stage C: image-free text-token-aligned EEG-to-LLM bridge

import gc
import json
import logging
import os
import random
import re

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import (
    BitsAndBytesConfig,
    CLIPVisionModelWithProjection,
    Trainer,
    TrainingArguments,
)

from args import get_args_for_llm_finetuning
from datautils_txt import (
    EEGFineTuningDataset,
    EEGInferenceDataset,
    SplitterFineTuning,
    SplitterInference,
)
from model_txt_source import EEGModelForCausalLM


logging.basicConfig()
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

def build_label_ids_from_strings(
    tokenizer,
    label_strings,
    device,
    max_len: int = 8,
):
    ids_list = []

    for label in label_strings:
        ids = tokenizer(
            str(label),
            add_special_tokens=False,
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        ).input_ids.squeeze(0)

        ids_list.append(ids)

    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id

    return pad_sequence(
        ids_list,
        batch_first=True,
        padding_value=pad_id,
    ).to(device=device, dtype=torch.long)


@torch.no_grad()
def mean_text_embedding_from_ids(
    model,
    token_ids: torch.Tensor,
):
    """
    对全部有效文本 token 做 masked mean pooling。

    token_ids:
        [B, L]

    return:
        [B, H_llm]
    """
    output_device = token_ids.device

    embed_layer = model.get_llm_embed_tokens()
    embed_device = embed_layer.weight.device

    pad_id = model.padding_token_id
    if pad_id is None:
        pad_id = model.llm.config.eos_token_id

    ids = token_ids.to(
        device=embed_device,
        dtype=torch.long,
    )

    # 防止 caption_ids 中出现 IGNORE_INDEX=-100
    valid_mask = (ids >= 0) & (ids != pad_id)
    safe_ids = ids.masked_fill(~valid_mask, pad_id)

    text_embeds = embed_layer(safe_ids).float()

    float_mask = valid_mask.unsqueeze(-1).to(
        dtype=text_embeds.dtype
    )

    pooled = (
        text_embeds * float_mask
    ).sum(dim=1)

    denominator = float_mask.sum(
        dim=1
    ).clamp_min(1.0)

    pooled = pooled / denominator

    return pooled.to(output_device).detach()


def build_dual_text_targets(
    model,
    tokenizer,
    label_strings,
    caption_ids,
    device,
):
    """
    sketch target:
        类别文本的整体语义表示。

    raw target:
        caption 文本的整体语义表示。
    """
    label_ids = build_label_ids_from_strings(
        tokenizer=tokenizer,
        label_strings=label_strings,
        device=device,
        max_len=8,
    )

    caption_ids = caption_ids.to(
        device=device,
        dtype=torch.long,
    )

    target_sketch = mean_text_embedding_from_ids(
        model=model,
        token_ids=label_ids,
    )

    target_raw = mean_text_embedding_from_ids(
        model=model,
        token_ids=caption_ids,
    )

    return target_sketch, target_raw


def multi_positive_contrastive_loss(
    logits: torch.Tensor,
    positive_mask: torch.Tensor,
):
    """
    对每一行允许存在多个正样本。

    logits:
        [B, B]

    positive_mask:
        [B, B]，正样本位置为 True。
    """
    positive_mask = positive_mask.to(
        device=logits.device,
        dtype=logits.dtype,
    )

    log_prob = F.log_softmax(
        logits,
        dim=1,
    )

    positive_count = positive_mask.sum(
        dim=1
    ).clamp_min(1.0)

    loss_per_sample = -(
        positive_mask * log_prob
    ).sum(dim=1) / positive_count

    return loss_per_sample.mean()


def branch_text_alignment_loss(
    eeg_text_tokens: torch.Tensor,
    target_text_repr: torch.Tensor,
    temperature: float = 0.07,
    positive_ids: torch.Tensor = None,
    contrast_weight: float = 0.5,
):
    """
    Branch-level EEG-text semantic alignment。

    eeg_text_tokens:
        [B, K, H] 或 [B, H]

    target_text_repr:
        [B, H] 或 [B, K_text, H]

    positive_ids:
        sketch 分支传入 label_id，使相同类别成为多正样本；
        raw 分支传入 None，采用实例级对角正样本。
    """
    if eeg_text_tokens.dim() == 3:
        eeg_pool = eeg_text_tokens.float().mean(dim=1)
    elif eeg_text_tokens.dim() == 2:
        eeg_pool = eeg_text_tokens.float()
    else:
        raise ValueError(
            f"Unexpected EEG text-token shape: "
            f"{eeg_text_tokens.shape}"
        )

    if target_text_repr.dim() == 3:
        target_pool = target_text_repr.float().mean(dim=1)
    elif target_text_repr.dim() == 2:
        target_pool = target_text_repr.float()
    else:
        raise ValueError(
            f"Unexpected target text shape: "
            f"{target_text_repr.shape}"
        )

    eeg_pool = F.normalize(
        eeg_pool,
        dim=-1,
    )

    target_pool = F.normalize(
        target_pool,
        dim=-1,
    )

    # 一一对应的语义余弦约束
    loss_cos = (
        1.0
        - F.cosine_similarity(
            eeg_pool,
            target_pool,
            dim=-1,
        ).mean()
    )

    batch_size = eeg_pool.size(0)

    # batch=1 时没有有效的跨样本负样本
    if batch_size <= 1:
        loss_contrast = loss_cos.new_zeros(())
    else:
        logits = (
            eeg_pool @ target_pool.t()
        ) / temperature

        if positive_ids is None:
            positive_mask = torch.eye(
                batch_size,
                device=logits.device,
                dtype=torch.bool,
            )
        else:
            positive_ids = positive_ids.to(
                device=logits.device
            ).view(-1)

            if positive_ids.numel() != batch_size:
                raise ValueError(
                    "positive_ids length does not match batch size: "
                    f"{positive_ids.numel()} vs {batch_size}"
                )

            positive_mask = (
                positive_ids[:, None]
                == positive_ids[None, :]
            )

        loss_i2t = multi_positive_contrastive_loss(
            logits=logits,
            positive_mask=positive_mask,
        )

        loss_t2i = multi_positive_contrastive_loss(
            logits=logits.t(),
            positive_mask=positive_mask.t(),
        )

        loss_contrast = 0.5 * (
            loss_i2t + loss_t2i
        )

    loss = (
        loss_cos
        + contrast_weight * loss_contrast
    )

    logs = {
        "loss_text_cos": loss_cos.detach(),
        "loss_text_contrast": loss_contrast.detach(),
    }

    return loss, logs


def token_diversity_loss(tokens: torch.Tensor):
    """
    防止同一分支内的多个 EEG text slots 完全坍缩。
    """
    if tokens is None:
        raise ValueError(
            "token_diversity_loss received None"
        )

    if tokens.dim() != 3:
        raise ValueError(
            f"Expected [B,K,H], got {tokens.shape}"
        )

    num_tokens = tokens.size(1)

    if num_tokens <= 1:
        return tokens.float().sum() * 0.0

    x = F.normalize(
        tokens.float(),
        dim=-1,
    )

    similarity = torch.matmul(
        x,
        x.transpose(1, 2),
    )

    identity = torch.eye(
        num_tokens,
        device=similarity.device,
        dtype=similarity.dtype,
    ).unsqueeze(0)

    off_diagonal = similarity * (
        1.0 - identity
    )

    return (
        off_diagonal.square().sum(dim=(1, 2))
        / (num_tokens * (num_tokens - 1))
    ).mean()

def set_seed(seed):
    """Set seed for reproducibility"""
    # Set seed for Python's built-in random module
    random.seed(seed)

    # Set seed for numpy
    np.random.seed(seed)

    # Set seed for PyTorch
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # if you are using multi-GPU
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False  # disable to ensure reproducibility

def print_trainable_parameters(model, title="Trainable Parameters"):
    print(f"\n===== {title} =====")
    total = 0
    trainable = 0
    for name, p in model.named_parameters():
        n = p.numel()
        total += n
        if p.requires_grad:
            trainable += n
            print(name, tuple(p.shape))
    print(f"Trainable params: {trainable}")
    print(f"Total params: {total}")
    print(f"Trainable ratio: {100.0 * trainable / total:.6f}%")

def set_gradients(module, requires_grad: bool) -> None:
    for parameter in module.parameters():
        parameter.requires_grad = requires_grad


def set_model_frozen(model) -> None:
    """Freeze every parameter before enabling stage-specific modules."""
    for parameter in model.parameters():
        parameter.requires_grad = False


def set_text_bridge_trainable(model, trainable: bool = True) -> None:
    module_names = [
        "eeg_to_text_proj_sketch",
        "eeg_to_text_proj_raw",
        "text_to_llm_bridge_sketch",
        "text_to_llm_bridge_raw",
    ]
    for name in module_names:
        if hasattr(model, name):
            set_gradients(getattr(model, name), trainable)

    for name in ["text_query_sketch", "text_query_raw"]:
        if hasattr(model, name):
            getattr(model, name).requires_grad = trainable


def set_parameter_trainable(model, name: str, trainable: bool) -> None:
    if hasattr(model, name):
        getattr(model, name).requires_grad = trainable


def _load_torch_checkpoint(path: str):
    """Load a trusted tensor checkpoint with compatibility across PyTorch versions."""
    try:
        return torch.load(
            path,
            map_location="cpu",
            weights_only=True,
        )
    except TypeError:
        return torch.load(path, map_location="cpu")


def _copy_parameter_from_checkpoint(
    model,
    parameter_name: str,
    checkpoint,
) -> None:
    """Copy one standalone nn.Parameter from the adapter checkpoint."""
    if parameter_name not in checkpoint:
        raise KeyError(
            f"Missing parameter '{parameter_name}' in Stage-B adapter checkpoint."
        )
    if not hasattr(model, parameter_name):
        raise AttributeError(
            f"Model has no parameter named '{parameter_name}'."
        )

    parameter = getattr(model, parameter_name)
    source = checkpoint[parameter_name]

    if tuple(parameter.shape) != tuple(source.shape):
        raise ValueError(
            f"Shape mismatch for {parameter_name}: "
            f"model={tuple(parameter.shape)}, checkpoint={tuple(source.shape)}"
        )

    parameter.data.copy_(
        source.to(
            device=parameter.device,
            dtype=parameter.dtype,
        )
    )


def load_stage_b_parameters(
    model,
    stage_b_ckpt: str,
) -> None:
    """
    Load Stage-B EEG/multimodal parameters while keeping the Mistral LLM
    loaded from args.llm_backbone_name_or_path.

    Expected checkpoint:
        stage_b_ckpt/
        ├── eeg_encoder/
        └── multimodal_adapter.pth
    """
    adapter_path = os.path.join(
        stage_b_ckpt,
        "multimodal_adapter.pth",
    )

    if not os.path.isfile(adapter_path):
        raise FileNotFoundError(
            f"Stage-B adapter checkpoint not found: {adapter_path}"
        )

    checkpoint = _load_torch_checkpoint(adapter_path)

    module_names = [
        "mm_proj_sketch",
        "mm_proj_raw",
        "eeg_to_text_proj_sketch",
        "eeg_to_text_proj_raw",
        "text_to_llm_bridge_sketch",
        "text_to_llm_bridge_raw",
    ]

    for module_name in module_names:
        if module_name not in checkpoint:
            raise KeyError(
                f"Missing module '{module_name}' in {adapter_path}"
            )
        if not hasattr(model, module_name):
            raise AttributeError(
                f"Model has no module named '{module_name}'."
            )

        getattr(model, module_name).load_state_dict(
            checkpoint[module_name],
            strict=True,
        )

    parameter_names = [
        "eeg_s_token",
        "eeg_r_token",
        "img_s_token",
        "img_r_token",
        "text_query_sketch",
        "text_query_raw",
    ]

    for parameter_name in parameter_names:
        _copy_parameter_from_checkpoint(
            model=model,
            parameter_name=parameter_name,
            checkpoint=checkpoint,
        )

    logger.info(
        "Loaded Stage-B multimodal parameters from: %s",
        adapter_path,
    )


def move_non_llm_modules_to_device(
    model,
    device,
) -> None:
    """
    Move custom EEG/multimodal modules to the training device without
    calling model.to(...), which is unsafe for an 8-bit LLM.
    """
    device = torch.device(device)

    module_names = [
        "eeg_encoder",
        "mm_proj_sketch",
        "mm_proj_raw",
        "eeg_to_text_proj_sketch",
        "eeg_to_text_proj_raw",
        "text_to_llm_bridge_sketch",
        "text_to_llm_bridge_raw",
    ]

    for module_name in module_names:
        if hasattr(model, module_name):
            getattr(model, module_name).to(device)

    parameter_names = [
        "eeg_s_token",
        "eeg_r_token",
        "img_s_token",
        "img_r_token",
        "text_query_sketch",
        "text_query_raw",
    ]

    for parameter_name in parameter_names:
        if not hasattr(model, parameter_name):
            continue

        parameter = getattr(model, parameter_name)
        parameter.data = parameter.data.to(device)

        if parameter.grad is not None:
            parameter.grad.data = parameter.grad.data.to(device)


def freeze_for_stage_a(model) -> None:
    """
    Stage A trains only the image-to-LLM interface:
    multimodal projectors and image modality-view type tokens.
    """
    set_model_frozen(model)
    set_gradients(model.mm_proj_sketch, True)
    set_gradients(model.mm_proj_raw, True)
    set_parameter_trainable(model, "img_s_token", True)
    set_parameter_trainable(model, "img_r_token", True)


def freeze_for_stage_b(model) -> None:
    """
    Stage B trains the shared multimodal projectors and all
    modality-view type tokens. The EEG encoder and LLM stay frozen.
    """
    set_model_frozen(model)
    set_gradients(model.mm_proj_sketch, True)
    set_gradients(model.mm_proj_raw, True)

    for token_name in [
        "eeg_s_token",
        "eeg_r_token",
        "img_s_token",
        "img_r_token",
    ]:
        set_parameter_trainable(model, token_name, True)


def freeze_for_stage_c(model) -> None:
    """
    Stage C trains only branch queries, EEG-to-text projectors,
    residual bridges, and EEG modality-view type tokens.
    """
    set_model_frozen(model)
    set_text_bridge_trainable(model, True)
    set_parameter_trainable(model, "eeg_s_token", True)
    set_parameter_trainable(model, "eeg_r_token", True)

def extract_dual_tokens(eeg_out):
    if isinstance(eeg_out, dict):
        token_sketch = eeg_out["token_sketch"]
        token_raw = eeg_out["token_raw"]
        return token_sketch, token_raw

    elif isinstance(eeg_out, (tuple, list)):
        if len(eeg_out) == 5:
            _, _, _, token_sketch, token_raw = eeg_out
            return token_sketch, token_raw
        else:
            raise ValueError(f"Expected 5 outputs from eeg_encoder, got {len(eeg_out)}")

    else:
        raise ValueError("Unexpected eeg_encoder output format")
def unpack_finetune_inputs(inputs):
    """
    兼容旧版 5 个返回值和新版 7 个返回值。
    """
    if len(inputs) == 7:
        img_data, eeg_data, input_ids1, input_ids2, label_string, caption_ids, label_id = inputs
    elif len(inputs) == 5:
        img_data, eeg_data, input_ids1, input_ids2, label_string = inputs
        caption_ids = input_ids2
        label_id = None
    else:
        raise ValueError(f"Unexpected input length: {len(inputs)}")

    return img_data, eeg_data, input_ids1, input_ids2, label_string, caption_ids, label_id
def build_inference_prompt(tokenizer, model_name_or_path: str, label_string: str):
    """
    与当前旧版 inference 保持一致：
    使用 <image> <label_string> Describe this image in one sentence:
    """
    if "gemma" in model_name_or_path.lower():
        messages = [
            {"role": "user", "content": "<image> <label_string> Describe this image in one sentence:"},
        ]
    else:
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "<image> <label_string> Describe this image in one sentence:"},
        ]

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    text = text.replace("<label_string>", label_string)

    if "<image>" not in text:
        raise ValueError("Prompt template must contain <image> placeholder.")

    prefix, suffix = text.split("<image>", 1)

    input_ids1 = tokenizer(
        prefix,
        add_special_tokens=False,
        truncation=True,
        max_length=128,
        return_tensors="pt",
    ).input_ids.squeeze(0)

    input_ids2 = tokenizer(
        suffix.strip(),
        add_special_tokens=False,
        truncation=True,
        max_length=128,
        return_tensors="pt",
    ).input_ids.squeeze(0)

    return input_ids1, input_ids2

def clean_generated_caption(text: str) -> str:
    text = text.strip()

    stop_markers = [
        "\n",
        "--------------------------------------------------------------------------------",
        "~~~~",
        "Pros:",
        "Cons:",
        "That's correct!",
        "Here is a more detailed description:",
        "In more detail:",
        "http://",
        "https://",
        "www.",
    ]
    for marker in stop_markers:
        idx = text.find(marker)
        if idx != -1:
            text = text[:idx].strip()

    text = re.sub(r"\s+", " ", text).strip()

    # 只保留第一句
    parts = re.split(r'(?<=[.!?])\s+', text)
    if len(parts) > 0 and parts[0].strip():
        text = parts[0].strip()

    return text

class StageImageWarmupTrainer(Trainer):
    """
    Stage A:
    只用图像双视图预热 raw/sketch projector
    主分支: IMG_sketch + IMG_raw
    可选辅助: 单视图 caption
    """
    def __init__(
        self,
        clip_model=None,
        data_loaders=None,
        tokenizer=None,
        lambda_single=0.25,
        **kwargs
    ):
        super().__init__(**kwargs)
        self.clip_model = clip_model
        self.data_loaders = data_loaders
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = tokenizer
        self.lambda_single = lambda_single

    def _run_branch(self, model, input_ids1, input_ids2, blocks):
        mm_seq = model.build_mm_sequence(blocks)
        out, labels = model(
            input_ids1=input_ids1,
            input_ids2=input_ids2,
            mm_embeds=mm_seq,
        )
        return out, labels

    def compute_loss(self, model, inputs, return_outputs=False):
        # img_data, eeg_data, input_ids1, input_ids2, label_string = inputs
        img_data, eeg_data, input_ids1, input_ids2, label_string, caption_ids, label_id = unpack_finetune_inputs(inputs)
        device = self.device

        input_ids1 = input_ids1.to(device)
        input_ids2 = input_ids2.to(device)

        sketch_pixels = img_data["sketch_pixel_values"].to(device)
        raw_pixels = img_data["raw_pixel_values"].to(device)

        self.clip_model.eval()
        with torch.no_grad():
            h_s = self.clip_model(sketch_pixels).image_embeds
            h_r = self.clip_model(raw_pixels).image_embeds

        # 主损失：img_s + img_r
        out_joint, _ = self._run_branch(
            model, input_ids1, input_ids2,
            [("img_s", h_s), ("img_r", h_r)]
        )

        # 弱辅助：单视图
        out_s, _ = self._run_branch(
            model, input_ids1, input_ids2,
            [("img_s", h_s)]
        )
        out_r, _ = self._run_branch(
            model, input_ids1, input_ids2,
            [("img_r", h_r)]
        )

        loss = out_joint.loss + self.lambda_single * 0.5 * (out_s.loss + out_r.loss)

        if return_outputs:
            return loss, {
                "loss_joint": out_joint.loss.detach(),
                "loss_s": out_s.loss.detach(),
                "loss_r": out_r.loss.detach(),
            }
        return loss

    def get_train_dataloader(self):
        return self.data_loaders["train"]

    def get_eval_dataloader(self, eval_dataset=None):
        return self.data_loaders["val"]

    def get_test_dataloader(self, test_dataset: Dataset) -> DataLoader:
        return self.data_loaders["test"]

class StageCrossModalTrainer(Trainer):
    """
    Stage B:
    用 cross-modal 组合适配 projector
    A: EEG_raw + IMG_sketch
    B: EEG_sketch + IMG_raw
    可选保留一点 image-only anchor 防止 projector 漂移
    """
    def __init__(
        self,
        clip_model=None,
        data_loaders=None,
        tokenizer=None,
        lambda_anchor=0.1,
        **kwargs
    ):
        super().__init__(**kwargs)
        self.clip_model = clip_model
        self.data_loaders = data_loaders
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = tokenizer
        self.lambda_anchor = lambda_anchor

    def _run_branch(self, model, input_ids1, input_ids2, blocks):
        mm_seq = model.build_mm_sequence(blocks)
        out, labels = model(
            input_ids1=input_ids1,
            input_ids2=input_ids2,
            mm_embeds=mm_seq,
        )
        return out, labels

    def compute_loss(self, model, inputs, return_outputs=False):
        # img_data, eeg_data, input_ids1, input_ids2, label_string = inputs
        img_data, eeg_data, input_ids1, input_ids2, label_string, caption_ids, label_id = unpack_finetune_inputs(inputs)
        device = self.device

        eeg_data = eeg_data.to(device)
        input_ids1 = input_ids1.to(device)
        input_ids2 = input_ids2.to(device)

        sketch_pixels = img_data["sketch_pixel_values"].to(device)
        raw_pixels = img_data["raw_pixel_values"].to(device)

        self.clip_model.eval()
        model.eeg_encoder.eval()
        with torch.no_grad():
            h_s = self.clip_model(sketch_pixels).image_embeds
            h_r = self.clip_model(raw_pixels).image_embeds
            eeg_out = model.eeg_encoder(eeg_data)
            token_sketch, token_raw = extract_dual_tokens(eeg_out)

        out_a, _ = self._run_branch(
            model, input_ids1, input_ids2,
            [("eeg_r", token_raw), ("img_s", h_s)]
        )
        out_b, _ = self._run_branch(
            model, input_ids1, input_ids2,
            [("eeg_s", token_sketch), ("img_r", h_r)]
        )

        loss_cross = 0.5 * (out_a.loss + out_b.loss)

        # 小锚点，防止 projector 完全偏离 image-only 对齐
        out_anchor, _ = self._run_branch(
            model, input_ids1, input_ids2,
            [("img_s", h_s), ("img_r", h_r)]
        )

        loss = loss_cross + self.lambda_anchor * out_anchor.loss

        if return_outputs:
            return loss, {
                "loss_cross_a": out_a.loss.detach(),
                "loss_cross_b": out_b.loss.detach(),
                "loss_anchor": out_anchor.loss.detach(),
            }
        return loss

    def get_train_dataloader(self):
        return self.data_loaders["train"]

    def get_eval_dataloader(self, eval_dataset=None):
        return self.data_loaders["val"]

    def get_test_dataloader(self, test_dataset: Dataset) -> DataLoader:
        return self.data_loaders["test"]

class StageCTrainer(Trainer):
    """Stage C: image-free EEG-conditioned text-token bridge training."""

    def __init__(
        self,
        data_loaders=None,
        tokenizer=None,
        bridge_mode="full",
        lambda_text_align=0.5,
        lambda_div=0.05,
        **kwargs,
    ):
        super().__init__(**kwargs)

        if bridge_mode != "full":
            raise ValueError(
                "The current model_txt_source.py supports only "
                "bridge_mode='full'."
            )

        self.data_loaders = data_loaders
        self.tokenizer = tokenizer
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.bridge_mode = bridge_mode
        self.lambda_div = lambda_div
        self.lambda_text_align = (
            lambda_text_align if bridge_mode == "full" else 0.0
        )

    def compute_loss(self, model, inputs, return_outputs=False):
        (
            _img_data,
            eeg_data,
            input_ids1,
            input_ids2,
            label_string,
            caption_ids,
            label_id,
        ) = unpack_finetune_inputs(inputs)

        device = self.device
        eeg_data = eeg_data.to(device)
        input_ids1 = input_ids1.to(device)
        input_ids2 = input_ids2.to(device)
        caption_ids = caption_ids.to(device)

        if label_id is not None:
            label_id = label_id.to(device=device, dtype=torch.long)

        if isinstance(label_string, (list, tuple)):
            label_strings = [str(item) for item in label_string]
        else:
            label_strings = [str(label_string)]

        # Stage-1 EEG encoder is frozen during Stage C.
        # Trainer calls model.train(), so explicitly disable dropout/BN updates.
        model.eeg_encoder.eval()
        with torch.no_grad():
            eeg_out = model.eeg_encoder(eeg_data)
            token_sketch, token_raw = extract_dual_tokens(eeg_out)


        mm_seq_c, eeg_text_s, eeg_text_r = (
            model.build_text_aligned_eeg_mm_sequence(
                token_sketch=token_sketch,
                token_raw=token_raw,
                return_text_tokens=True,
            )
        )

        out_c, _ = model(
            input_ids1=input_ids1,
            input_ids2=input_ids2,
            mm_embeds=mm_seq_c,
        )
        ce_loss = out_c.loss
        zero_loss = ce_loss.new_zeros(())

        loss_text_s = zero_loss
        loss_text_r = zero_loss
        text_align_loss = zero_loss
        div_loss = zero_loss

        logs_s = {
            "loss_text_cos": zero_loss.detach(),
            "loss_text_contrast": zero_loss.detach(),
        }
        logs_r = {
            "loss_text_cos": zero_loss.detach(),
            "loss_text_contrast": zero_loss.detach(),
        }

        # Query, bridge_no_align, and full use the same diversity term.
        if eeg_text_s is not None and eeg_text_r is not None:
            div_loss = 0.5 * (
                token_diversity_loss(eeg_text_s)
                + token_diversity_loss(eeg_text_r)
            )

            if self.bridge_mode == "full":
                if label_id is None:
                    raise ValueError(
                        "label_id is required for sketch-branch "
                        "multi-positive alignment."
                    )

                target_sketch, target_raw = build_dual_text_targets(
                    model=model,
                    tokenizer=self.tokenizer,
                    label_strings=label_strings,
                    caption_ids=caption_ids,
                    device=device,
                )

                loss_text_s, logs_s = branch_text_alignment_loss(
                    eeg_text_tokens=eeg_text_s,
                    target_text_repr=target_sketch,
                    temperature=0.07,
                    positive_ids=label_id,
                    contrast_weight=0.5,
                )
                loss_text_r, logs_r = branch_text_alignment_loss(
                    eeg_text_tokens=eeg_text_r,
                    target_text_repr=target_raw,
                    temperature=0.07,
                    positive_ids=None,
                    contrast_weight=0.5,
                )
                text_align_loss = 0.5 * (
                    loss_text_s + loss_text_r
                )

        loss = (
            ce_loss
            + self.lambda_text_align * text_align_loss
            + self.lambda_div * div_loss
        )

        if return_outputs:
            return loss, {
                "loss_ce": ce_loss.detach(),
                "loss_text_align": text_align_loss.detach(),
                "loss_text_s": loss_text_s.detach(),
                "loss_text_r": loss_text_r.detach(),
                "loss_div": div_loss.detach(),
                "loss_text_s_cos": logs_s["loss_text_cos"],
                "loss_text_r_cos": logs_r["loss_text_cos"],
                "loss_text_s_contrast": logs_s["loss_text_contrast"],
                "loss_text_r_contrast": logs_r["loss_text_contrast"],
            }

        return loss

    def get_train_dataloader(self):
        return self.data_loaders["train"]

    def get_eval_dataloader(self, eval_dataset=None):
        return self.data_loaders["val"]

    def get_test_dataloader(self, test_dataset: Dataset) -> DataLoader:
        return self.data_loaders["test"]

def run_post_training_inference(
    model,
    tokenizer,
    args,
    id2label,
    save_path,
    split_name="test",
    max_new_tokens=24,
):
    logger.info(f"===== POST-TRAIN INFERENCE ON {split_name.upper()} SPLIT =====")

    model.eval()
    for p in model.parameters():
        p.requires_grad = False

    dataset = EEGInferenceDataset(args=args)

    dataloader = DataLoader(
        SplitterInference(
            dataset,
            split_path=args.splits_path,
            split_num=args.split_num,
            split_name=split_name,
        ),
        batch_size=1,
        drop_last=False,
        shuffle=False,
    )

    all_rows = []
    softmax = torch.nn.Softmax(dim=1)

    if os.path.exists(save_path):
        os.remove(save_path)

    for step, batch in enumerate(tqdm(dataloader), start=1):
        eeg, label_string, caption_raw, image_path = batch
        eeg = eeg.to(args.device)

        with torch.inference_mode():
            eeg_out = model.eeg_encoder(eeg)

            cls_out = eeg_out["cls_logits"] if isinstance(eeg_out, dict) else eeg_out[1]
            preds = softmax(cls_out).argmax(dim=1)

            token_sketch, token_raw = extract_dual_tokens(eeg_out)

            # 新版：EEG -> text token space -> LLM bridge
            mm_seq_c = model.build_text_aligned_eeg_mm_sequence(
                token_sketch=token_sketch,
                token_raw=token_raw,
                return_text_tokens=False,
            )

        pred_label_strings = [id2label[p.item()] for p in preds]

        batch_rows = []
        batched_input_ids1 = []
        batched_input_ids2 = []

        for i, exp_label in enumerate(label_string):
            pred_label = pred_label_strings[i]

            input_ids1, input_ids2 = build_inference_prompt(
                tokenizer=tokenizer,
                model_name_or_path=args.llm_backbone_name_or_path,
                label_string=pred_label,
            )

            batched_input_ids1.append(input_ids1)
            batched_input_ids2.append(input_ids2)

            row = {
                "Ground Truth Image": image_path[i],
                "Expected object": exp_label,
                "Predicted object": pred_label,
            }
            batch_rows.append(row)

        batched_input_ids1 = pad_sequence(
            batched_input_ids1,
            batch_first=True,
            padding_value=tokenizer.pad_token_id,
        ).to(device=args.device, dtype=torch.long)

        batched_input_ids2 = pad_sequence(
            batched_input_ids2,
            batch_first=True,
            padding_value=tokenizer.pad_token_id,
        ).to(device=args.device, dtype=torch.long)

        with torch.inference_mode():
            output_ids, _ = model.generate(
                input_ids1=batched_input_ids1,
                input_ids2=batched_input_ids2,
                mm_embeds=mm_seq_c,
                do_sample=False,
                max_new_tokens=max_new_tokens,
                repetition_penalty=1.15,
                no_repeat_ngram_size=3,
            )

        output_text = tokenizer.batch_decode(output_ids, skip_special_tokens=True)

        for j, out_text in enumerate(output_text):
            cleaned = clean_generated_caption(out_text)
            expected_caption = (
                caption_raw[j].replace("<s>", "").replace("</s>", "").strip()
            )

            batch_rows[j]["Expected Caption"] = expected_caption
            batch_rows[j]["Generated Caption"] = cleaned
            batch_rows[j]["Raw Generated Caption"] = out_text.strip()

            print("=" * 80)
            print(f"[{step}/{len(dataloader)}] Image: {image_path[j]}")
            print(f"Expected object: {label_string[j]}")
            print(f"Predicted object: {batch_rows[j]['Predicted object']}")
            print(f"Expected caption: {expected_caption}")
            print(f"Generated caption: {cleaned}")

        batch_df = pd.DataFrame(batch_rows)
        batch_df.to_csv(
            save_path,
            mode="a",
            header=not os.path.exists(save_path),
            index=False,
            encoding="utf-8-sig",
        )

        all_rows.extend(batch_rows)

    logger.info(f"Post-train inference saved to: {save_path}")
    return all_rows

def main():
    set_seed(42)
    args = get_args_for_llm_finetuning()
    # By default run full Stage A -> Stage B -> Stage C.
    # Pass --only_stage_c or --resume_stage_b_ckpt to skip Stage A/B.
    resume_stage_c = bool(
        args.only_stage_c or args.resume_stage_b_ckpt is not None
    )

    # The Stage-B checkpoint provides EEG/multimodal parameters only.
    # The LLM backbone is always loaded from --llm_backbone_name_or_path.
    stage_b_ckpt = (
        args.resume_stage_b_ckpt
        or os.environ.get("STAGE_B_CKPT")
        or os.path.join(args.output, "stage_b_ckpt")
    )
    
    num_epochs_stage_a = max(
        1,
        int(args.num_epochs_image * 0.4),
    )
    num_epochs_stage_b = max(
        1,
        args.num_epochs_image - num_epochs_stage_a,
    )

    if resume_stage_c:
        stage_b_eeg_encoder = os.path.join(
            stage_b_ckpt,
            "eeg_encoder",
        )
        stage_b_adapter = os.path.join(
            stage_b_ckpt,
            "multimodal_adapter.pth",
        )

        if not os.path.isdir(stage_b_eeg_encoder):
            raise FileNotFoundError(
                "Stage-B EEG encoder directory not found: "
                f"{stage_b_eeg_encoder}"
            )
        if not os.path.isfile(stage_b_adapter):
            raise FileNotFoundError(
                "Stage-B adapter checkpoint not found: "
                f"{stage_b_adapter}"
            )

        logger.info(
            "Loading EEG encoder and multimodal parameters from Stage-B: %s",
            stage_b_ckpt,
        )
        logger.info(
            "Loading Mistral from original model path: %s",
            args.llm_backbone_name_or_path,
        )

        if args.load_in_8bit:
            quantization_config = BitsAndBytesConfig(
                load_in_8bit=True,
                load_in_4bit=False,
            )

            model = EEGModelForCausalLM.from_separate_pretrained(
                eeg_encoder_path=stage_b_eeg_encoder,
                llm_path=args.llm_backbone_name_or_path,
                use_lora=False,
                llm_quantization_config=quantization_config,
                llm_low_cpu_mem_usage=True,
            )

            args.optim = "paged_adamw_8bit"
        else:
            model = EEGModelForCausalLM.from_separate_pretrained(
                eeg_encoder_path=stage_b_eeg_encoder,
                llm_path=args.llm_backbone_name_or_path,
                use_lora=False,
                llm_low_cpu_mem_usage=True,
            )

        # from_separate_pretrained creates new bridge/projector modules.
        # Restore their Stage-B values explicitly from multimodal_adapter.pth.
        load_stage_b_parameters(
            model=model,
            stage_b_ckpt=stage_b_ckpt,
        )

    else:
        if args.load_in_8bit:
            logger.info("Model in INT8")

            quantization_config = BitsAndBytesConfig(
                load_in_8bit=True,
                load_in_4bit=False,
            )

            model = EEGModelForCausalLM.from_separate_pretrained(
                eeg_encoder_path=args.eeg_encoder_path,
                llm_path=args.llm_backbone_name_or_path,
                use_lora=False,
                llm_quantization_config=quantization_config,
                llm_low_cpu_mem_usage=True,
            )

            args.optim = "paged_adamw_8bit"
        else:
            logger.info("Model in FULL")

            model = EEGModelForCausalLM.from_separate_pretrained(
                eeg_encoder_path=args.eeg_encoder_path,
                llm_path=args.llm_backbone_name_or_path,
                use_lora=False,
                llm_low_cpu_mem_usage=True,
            )

    # Keep the quantized Mistral on its device_map placement, and move only
    # the custom EEG/multimodal modules to the selected training device.
    move_non_llm_modules_to_device(
        model=model,
        device=args.device,
    )

    dataset = EEGFineTuningDataset(
        args=args,
        tokenizer_path=args.llm_backbone_name_or_path,
    )

    loaders = {
        split: DataLoader(
            SplitterFineTuning(
                dataset,
                split_path=args.splits_path,
                split_num=args.split_num,
                split_name=split,
            ),
            batch_size=args.batch_size,
            drop_last=(split == "train"),
            shuffle=(split == "train"),
        )
        for split in ["train", "val", "test"]
    }

    if not resume_stage_c:
        clip_model = CLIPVisionModelWithProjection.from_pretrained(
            args.clip_model
        )
        clip_model.requires_grad_(False)
        clip_model.eval()
        clip_model.to(args.device)
        # =========================
        # Stage A
        # =========================
        freeze_for_stage_a(model)
        print_trainable_parameters(
            model,
            title="Before Stage A",
        )

        training_arguments_a = TrainingArguments(
            output_dir=os.path.join(args.output, "stage_a"),
            num_train_epochs=num_epochs_stage_a,
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            gradient_checkpointing=True,
            optim=args.optim,
            save_steps=args.save_steps,
            logging_steps=args.logging_steps,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            fp16=args.fp16,
            bf16=args.bf16,
            max_grad_norm=args.max_grad_norm,
            max_steps=-1,
            warmup_ratio=args.warmup_ratio,
            group_by_length=args.group_by_length,
            lr_scheduler_type=args.lr_scheduler_type,
            report_to="tensorboard",
        )

        trainer_a = StageImageWarmupTrainer(
            model=model,
            args=training_arguments_a,
            train_dataset=dataset,
            eval_dataset=dataset,
            data_loaders=loaders,
            clip_model=clip_model,
            lambda_single=0.25,
        )

        logger.info("===== STAGE A: image-only warmup =====")
        trainer_a.train()

        del trainer_a
        gc.collect()
        torch.cuda.empty_cache()

        # =========================
        # Stage B
        # =========================
        freeze_for_stage_b(model)
        print_trainable_parameters(
            model,
            title="Before Stage B",
        )

        training_arguments_b = TrainingArguments(
            output_dir=os.path.join(args.output, "stage_b"),
            num_train_epochs=num_epochs_stage_b,
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            gradient_checkpointing=True,
            optim=args.optim,
            save_steps=args.save_steps,
            logging_steps=args.logging_steps,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            fp16=args.fp16,
            bf16=args.bf16,
            max_grad_norm=args.max_grad_norm,
            max_steps=-1,
            warmup_ratio=args.warmup_ratio,
            group_by_length=args.group_by_length,
            lr_scheduler_type=args.lr_scheduler_type,
            report_to="tensorboard",
        )

        trainer_b = StageCrossModalTrainer(
            model=model,
            args=training_arguments_b,
            train_dataset=dataset,
            eval_dataset=dataset,
            data_loaders=loaders,
            clip_model=clip_model,
            lambda_anchor=0.1,
        )

        logger.info("===== STAGE B: cross-modal adaptation =====")
        trainer_b.train()

        stage_b_ckpt = os.path.join(
            args.output,
            "stage_b_ckpt",
        )
        os.makedirs(stage_b_ckpt, exist_ok=True)
        # Save only EEG/multimodal parameters for Stage-C initialization.
        # Mistral will be reloaded from --llm_backbone_name_or_path.
        model.save_pretrained(stage_b_ckpt)
        dataset.tokenizer.save_pretrained(stage_b_ckpt)

        del trainer_b
        del clip_model
        gc.collect()
        torch.cuda.empty_cache()

    # =========================
    # Stage C
    # =========================
    move_non_llm_modules_to_device(
        model=model,
        device=args.device,
    )
    freeze_for_stage_c(model)
    model.eeg_encoder.eval()
    print_trainable_parameters(
        model,
        title="Before Stage C",
    )

    training_arguments_c = TrainingArguments(
        output_dir=os.path.join(args.output, "stage_c"),
        num_train_epochs=args.num_epochs_eeg,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        gradient_checkpointing=True,
        optim=args.optim,
        save_steps=args.save_steps,
        logging_steps=args.logging_steps,
        learning_rate=args.learning_rate * 0.5,
        weight_decay=args.weight_decay,
        fp16=args.fp16,
        bf16=args.bf16,
        max_grad_norm=args.max_grad_norm,
        max_steps=-1,
        warmup_ratio=args.warmup_ratio,
        group_by_length=args.group_by_length,
        lr_scheduler_type=args.lr_scheduler_type,
        report_to="tensorboard",
    )

    trainer_c = StageCTrainer(
        model=model,
        args=training_arguments_c,
        train_dataset=dataset,
        eval_dataset=dataset,
        data_loaders=loaders,
        tokenizer=dataset.tokenizer,
        bridge_mode="full",
        lambda_text_align=0.5,
        lambda_div=0.05,
    )

    logger.info(
        "===== STAGE C: image-free EEG-conditioned training ====="
    )
    trainer_c.train()

    # =========================
    # Save and inference
    # =========================
    os.makedirs(args.output, exist_ok=True)
    model.save_pretrained(args.output)
    model.llm.save_pretrained(
        os.path.join(args.output, "llm")
    )
    dataset.tokenizer.save_pretrained(args.output)

    with open(
        os.path.join(args.output, "id2label.json"),
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(dataset.id2label, file)

    if not args.skip_post_inference:
        inference_csv = os.path.join(
            args.output,
            "test_predictions.csv",
        )

        run_post_training_inference(
            model=model,
            tokenizer=dataset.tokenizer,
            args=args,
            id2label=dataset.id2label,
            save_path=inference_csv,
            split_name="test",
            max_new_tokens=24,
        )


if __name__ == "__main__":
    main()
