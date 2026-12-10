from transformers import (
    AutoModelForCausalLM,
    AutoConfig,
)
from transformers.modeling_utils import PreTrainedModel
from transformers.configuration_utils import PretrainedConfig
from config import EEGEncoderConfig, EEGModelForCausalLMConfig
from channelnet.model import ChannelNetModel, ChannelMultiNetModel, ChannelDualViewNetModel
from channelnet.alt_stage1_model import (
    EEGNetDualViewModel,
    ShallowConvNetDualViewModel,
    EEGConformerDualViewModel,
    ATCNetDualViewModel,
)
from channelnet.config import EEGModelConfig
from typing import Optional, Tuple
import torch.nn.functional as F
import torch
import logging
import torch.nn as nn
from peft import LoraConfig, get_peft_model
import os

logger = logging.getLogger(__name__)
IGNORE_INDEX = -100

class ResidualTextToLLMBridge(nn.Module):
    """
    轻量版 text-token semantic space -> LLM hidden。
    参数量从每分支 6710 万降到约 840 万。
    """
    def __init__(self, hidden_size: int, bottleneck: int = 1024, dropout: float = 0.05):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, bottleneck),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(bottleneck, hidden_size),
        )
        self.gate = nn.Parameter(torch.tensor(0.05))

    def forward(self, x):
        return x + self.gate * self.mlp(self.norm(x))
class EEGModelForCausalLM(PreTrainedModel):
    config_class = EEGModelForCausalLMConfig
    base_model_prefix = "eegllm"
    supports_gradient_checkpointing = True

    def __init__(
        self,
        config: Optional[PretrainedConfig] = None,
        eeg_encoder: Optional[PreTrainedModel] = None,
        llm: Optional[PreTrainedModel] = None,
        use_lora=False,
    ):
        if config is None and (eeg_encoder is None or llm is None):
            raise ValueError(
                "Either a configuration or an eeg_encoder and an LLM model has to be provided."
            )
        if config is None:
            config = EEGModelForCausalLMConfig.from_separate_configs(
                eeg_encoder.config, llm.config
            )

        else:
            if not isinstance(config, self.config_class):
                raise ValueError(
                    f"Config: {config} has to be of type {self.config_class}"
                )
        super().__init__(config)
        if eeg_encoder is None:
            eeg_encoder = ChannelDualViewNetModel(config=config.eeg_encoder)

        if llm is None:
            llm = AutoModelForCausalLM.from_config(
                config.llm,
                attn_implementation=config._attn_implementation,
            )

        self.eeg_encoder = eeg_encoder
        self.llm = llm
        self.padding_token_id = self.llm.config.eos_token_id
        self.bos_token_id = self.llm.config.bos_token_id
        self.use_lora = use_lora

        if self.eeg_encoder.config.to_dict() != self.config.eeg_encoder.to_dict():
            logger.warning(
                f"Config of the encoder: {self.encoder.__class__} is overwritten by shared encoder config:"
                f" {self.config.encoder}"
            )
        if self.llm.config.to_dict() != self.config.llm.to_dict():
            logger.warning(
                f"Config of the decoder: {self.decoder.__class__} is overwritten by shared decoder config:"
                f" {self.config.decoder}"
            )

        self.eeg_encoder.config = self.config.eeg_encoder
        self.llm.config = self.config.llm

        if self.eeg_encoder.config.embedding_size != self.llm.config.hidden_size:
            self.mm_proj_sketch = nn.Linear(
                self.eeg_encoder.config.embedding_size,
                self.llm.config.hidden_size,
            )
            self.mm_proj_raw = nn.Linear(
                self.eeg_encoder.config.embedding_size,
                self.llm.config.hidden_size,
            )
        else:
            self.mm_proj_sketch = nn.Linear(
                self.eeg_encoder.config.embedding_size,
                self.eeg_encoder.config.embedding_size,
            )
            self.mm_proj_raw = nn.Linear(
                self.eeg_encoder.config.embedding_size,
                self.eeg_encoder.config.embedding_size,
            )
        self.eeg_s_token = nn.Parameter(
            torch.randn(1, 1, self.llm.config.hidden_size) * 0.02
        )
        self.eeg_r_token = nn.Parameter(
            torch.randn(1, 1, self.llm.config.hidden_size) * 0.02
        )
        self.img_s_token = nn.Parameter(
            torch.randn(1, 1, self.llm.config.hidden_size) * 0.02
        )
        self.img_r_token = nn.Parameter(
            torch.randn(1, 1, self.llm.config.hidden_size) * 0.02
        )
        # ================================
        # Text-token aligned EEG bridge
        # ================================
        eeg_dim = self.eeg_encoder.config.embedding_size
        llm_dim = self.llm.config.hidden_size

        # 每个分支输出 K 个 text-token
        self.num_text_bridge_tokens = 4

        # 用 query 从 token_sketch/token_raw 中抽取语义槽位
        self.text_query_sketch = nn.Parameter(
            torch.randn(1, self.num_text_bridge_tokens, eeg_dim) * 0.02
        )
        self.text_query_raw = nn.Parameter(
            torch.randn(1, self.num_text_bridge_tokens, eeg_dim) * 0.02
        )

        # EEG token -> text-token semantic space
        self.eeg_to_text_proj_sketch = nn.Sequential(
            nn.LayerNorm(eeg_dim),
            nn.Linear(eeg_dim, llm_dim),
            nn.GELU(),
            nn.Linear(llm_dim, llm_dim),
            nn.LayerNorm(llm_dim),
        )

        self.eeg_to_text_proj_raw = nn.Sequential(
            nn.LayerNorm(eeg_dim),
            nn.Linear(eeg_dim, llm_dim),
            nn.GELU(),
            nn.Linear(llm_dim, llm_dim),
            nn.LayerNorm(llm_dim),
        )

        # text-token semantic space -> LLM-readable hidden
        self.text_to_llm_bridge_sketch = ResidualTextToLLMBridge(llm_dim)
        self.text_to_llm_bridge_raw = ResidualTextToLLMBridge(llm_dim)
    def build_mm_sequence(self, blocks):
        """
        blocks: list of tuples
            e.g. [("eeg_s", token_sketch), ("img_r", h_r)]
        每个 x 可以是 [B, D] 或 [B, T, D]
        返回:
            [B, T_total, D_llm]
        """
        seqs = []

        token_map = {
            "eeg_s": self.eeg_s_token,
            "eeg_r": self.eeg_r_token,
            "img_s": self.img_s_token,
            "img_r": self.img_r_token,
        }

        proj_map = {
            "eeg_s": self.mm_proj_sketch,
            "img_s": self.mm_proj_sketch,
            "eeg_r": self.mm_proj_raw,
            "img_r": self.mm_proj_raw,
        }

        target_device = self.mm_proj_raw.weight.device

        for name, x in blocks:
            if x.dim() == 2:
                x = x.unsqueeze(1)

            proj = proj_map[name]
            target_dtype = proj.weight.dtype

            x = x.to(device=target_device, dtype=target_dtype)

            if x.size(-1) != self.llm.config.hidden_size:
                x = proj(x)

            type_tok = token_map[name].to(device=target_device, dtype=x.dtype)
            type_tok = type_tok.expand(x.size(0), -1, -1)

            seqs.append(type_tok)
            seqs.append(x)

        return torch.cat(seqs, dim=1)
    def get_llm_embed_tokens(self):
        """
        返回 LLM 输入 embedding 层。
        """
        if self.use_lora:
            try:
                return self.llm.model.model.embed_tokens
            except Exception:
                try:
                    return self.llm.model.model.decoder.embed_tokens
                except Exception:
                    pass

        try:
            return self.llm.model.embed_tokens
        except Exception:
            return self.llm.model.decoder.embed_tokens
    def eeg_tokens_to_text_tokens(self, token_seq: torch.Tensor, branch: str):
        """
        token_seq:
            [B, T, D_eeg] 或 [B, D_eeg]

        return:
            eeg_text_tokens: [B, K, H_llm]
        """
        if token_seq.dim() == 2:
            token_seq = token_seq.unsqueeze(1)

        B, T, D = token_seq.shape

        if branch == "sketch":
            queries = self.text_query_sketch
            proj = self.eeg_to_text_proj_sketch
        elif branch == "raw":
            queries = self.text_query_raw
            proj = self.eeg_to_text_proj_raw
        else:
            raise ValueError(f"Unknown branch: {branch}")

        queries = queries.to(device=token_seq.device, dtype=token_seq.dtype)

        attn_logits = torch.matmul(
            queries.expand(B, -1, -1),
            token_seq.transpose(1, 2)
        ) / (D ** 0.5)

        attn = torch.softmax(attn_logits, dim=-1)
        slots = torch.matmul(attn, token_seq)

        eeg_text_tokens = proj(slots)
        return eeg_text_tokens
    def text_tokens_to_llm_tokens(self, eeg_text_tokens: torch.Tensor, branch: str):
        if branch == "sketch":
            return self.text_to_llm_bridge_sketch(eeg_text_tokens)
        elif branch == "raw":
            return self.text_to_llm_bridge_raw(eeg_text_tokens)
        else:
            raise ValueError(f"Unknown branch: {branch}")
    def build_text_aligned_eeg_mm_sequence(
        self,
        token_sketch: torch.Tensor,
        token_raw: torch.Tensor,
        return_text_tokens: bool = False,
    ):
        """
        EEG -> text-token semantic space -> LLM-readable soft prompt
        """
        eeg_text_s = self.eeg_tokens_to_text_tokens(token_sketch, branch="sketch")
        eeg_text_r = self.eeg_tokens_to_text_tokens(token_raw, branch="raw")

        llm_s = self.text_tokens_to_llm_tokens(eeg_text_s, branch="sketch")
        llm_r = self.text_tokens_to_llm_tokens(eeg_text_r, branch="raw")

        mm_seq = self.build_mm_sequence([
            ("eeg_s", llm_s),
            ("eeg_r", llm_r),
        ])

        if return_text_tokens:
            return mm_seq, eeg_text_s, eeg_text_r

        return mm_seq
    def get_eeg_encoder(self):
        return self.eeg_encoder

    def get_llm(self):
        return self.llm

    def save_pretrained(self, output_dir, *model_args, **kwargs):
        os.makedirs(output_dir, exist_ok=True)

        self.eeg_encoder.save_pretrained(
            os.path.join(output_dir, "eeg_encoder"), *model_args, **kwargs
        )

        torch.save(
            {
                "mm_proj_sketch": self.mm_proj_sketch.state_dict(),
                "mm_proj_raw": self.mm_proj_raw.state_dict(),
                "eeg_s_token": self.eeg_s_token.detach().cpu(),
                "eeg_r_token": self.eeg_r_token.detach().cpu(),
                "img_s_token": self.img_s_token.detach().cpu(),
                "img_r_token": self.img_r_token.detach().cpu(),
                "text_query_sketch": self.text_query_sketch.detach().cpu(),
                "text_query_raw": self.text_query_raw.detach().cpu(),
                "eeg_to_text_proj_sketch": self.eeg_to_text_proj_sketch.state_dict(),
                "eeg_to_text_proj_raw": self.eeg_to_text_proj_raw.state_dict(),
                "text_to_llm_bridge_sketch": self.text_to_llm_bridge_sketch.state_dict(),
                "text_to_llm_bridge_raw": self.text_to_llm_bridge_raw.state_dict(),
            },
            os.path.join(output_dir, "multimodal_adapter.pth"),
        )

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path,
        use_lora=False,
        *model_args,
        **kwargs,
    ):
        eeg_encoder_path = os.path.join(pretrained_model_name_or_path, "eeg_encoder")
        llm_path = os.path.join(pretrained_model_name_or_path, "llm")

        adapter_path = os.path.join(pretrained_model_name_or_path, "multimodal_adapter.pth")
        old_projector_path = os.path.join(pretrained_model_name_or_path, "projector.pth")

        if use_lora:
            model = None
        else:
            model = cls.from_separate_pretrained(
                eeg_encoder_path=eeg_encoder_path,
                llm_path=llm_path,
                *model_args,
                **kwargs,
            )

        if os.path.exists(adapter_path):
            ckpt = torch.load(adapter_path, map_location="cpu")

            # 新版双 projector
            if "mm_proj_sketch" in ckpt and "mm_proj_raw" in ckpt:
                model.mm_proj_sketch.load_state_dict(ckpt["mm_proj_sketch"])
                model.mm_proj_raw.load_state_dict(ckpt["mm_proj_raw"])

            elif "mm_proj_eeg" in ckpt and "mm_proj_img" in ckpt:
                # 兼容旧 checkpoint：简单初始化到新结构
                model.mm_proj_sketch.load_state_dict(ckpt["mm_proj_img"])
                model.mm_proj_raw.load_state_dict(ckpt["mm_proj_eeg"])

            elif "mm_proj" in ckpt:
                model.mm_proj_sketch.load_state_dict(ckpt["mm_proj"])
                model.mm_proj_raw.load_state_dict(ckpt["mm_proj"])
            else:
                raise KeyError(f"Unsupported adapter keys: {list(ckpt.keys())}")

            if "eeg_s_token" in ckpt:
                model.eeg_s_token.data.copy_(ckpt["eeg_s_token"].to(model.eeg_s_token.device))
            if "eeg_r_token" in ckpt:
                model.eeg_r_token.data.copy_(ckpt["eeg_r_token"].to(model.eeg_r_token.device))
            if "img_s_token" in ckpt:
                model.img_s_token.data.copy_(ckpt["img_s_token"].to(model.img_s_token.device))
            if "img_r_token" in ckpt:
                model.img_r_token.data.copy_(ckpt["img_r_token"].to(model.img_r_token.device))
            if "text_query_sketch" in ckpt:
                model.text_query_sketch.data.copy_(
                    ckpt["text_query_sketch"].to(model.text_query_sketch.device)
                )

            if "text_query_raw" in ckpt:
                model.text_query_raw.data.copy_(
                    ckpt["text_query_raw"].to(model.text_query_raw.device)
                )

            if "eeg_to_text_proj_sketch" in ckpt:
                model.eeg_to_text_proj_sketch.load_state_dict(
                    ckpt["eeg_to_text_proj_sketch"]
                )

            if "eeg_to_text_proj_raw" in ckpt:
                model.eeg_to_text_proj_raw.load_state_dict(
                    ckpt["eeg_to_text_proj_raw"]
                )

            if "text_to_llm_bridge_sketch" in ckpt:
                model.text_to_llm_bridge_sketch.load_state_dict(
                    ckpt["text_to_llm_bridge_sketch"]
                )

            if "text_to_llm_bridge_raw" in ckpt:
                model.text_to_llm_bridge_raw.load_state_dict(
                    ckpt["text_to_llm_bridge_raw"]
                )
        elif os.path.exists(old_projector_path):
            old_ckpt = torch.load(old_projector_path, map_location="cpu")

            # 更老的纯 Linear state_dict
            if isinstance(old_ckpt, dict) and "weight" in old_ckpt:
                model.mm_proj_eeg.load_state_dict(old_ckpt)
                model.mm_proj_img.load_state_dict(old_ckpt)
            # 旧版字典格式
            elif isinstance(old_ckpt, dict) and "mm_proj" in old_ckpt:
                model.mm_proj_eeg.load_state_dict(old_ckpt["mm_proj"])
                model.mm_proj_img.load_state_dict(old_ckpt["mm_proj"])
            else:
                raise KeyError(f"Unsupported projector checkpoint format: {type(old_ckpt)}")

        return model

    @classmethod
    def from_separate_pretrained(
        cls,
        eeg_encoder_path: str = None,
        llm_path: str = None,
        use_lora=False,
        *model_args,
        **kwargs,
    ) -> PreTrainedModel:

        kwargs_eeg_encoder = {
            argument[len("eeg_encoder_") :]: value
            for argument, value in kwargs.items()
            if argument.startswith("eeg_encoder_")
        }

        kwargs_llm = {
            argument[len("llm_") :]: value
            for argument, value in kwargs.items()
            if argument.startswith("llm_")
        }
        for key in kwargs_eeg_encoder.keys():
            del kwargs["eeg_encoder_" + key]
        for key in kwargs_llm.keys():
            del kwargs["llm_" + key]

        eeg_encoder = kwargs_eeg_encoder.pop("model", None)

        if eeg_encoder is None:
            if eeg_encoder_path is None:
                raise ValueError(
                    "If `eeg_encoder_model` is not defined as an argument, a `eeg_encoder_pretrained_model_name_or_path` has "
                    "to be defined."
                )

            if "config" not in kwargs_eeg_encoder:
                eeg_encoder_config, kwargs_eeg_encoder = (
                    EEGEncoderConfig.from_pretrained(
                        eeg_encoder_path,
                        **kwargs_eeg_encoder,
                        return_unused_kwargs=True,
                    )
                )

                kwargs_eeg_encoder["config"] = eeg_encoder_config

            eeg_encoder = ChannelDualViewNetModel.from_pretrained(
                eeg_encoder_path, *model_args, **kwargs_eeg_encoder
            )
        llm = kwargs_llm.pop("model", None)
        if llm is None:
            if llm_path is None:
                raise ValueError(
                    "If `llm` is not defined as an argument, a `llm_path` has "
                    "to be defined."
                )

            if "config" not in kwargs_llm:
                llm_config, kwargs_llm = AutoConfig.from_pretrained(
                    llm_path,
                    **kwargs_llm,
                    return_unused_kwargs=True,
                )

                kwargs_llm["config"] = llm_config

            llm = AutoModelForCausalLM.from_pretrained(
                llm_path, device_map="auto", **kwargs_llm
            )

        if use_lora:
            peft_config = LoraConfig(
                r=16,
                lora_alpha=16,
                lora_dropout=0.05,
                bias="none",
                task_type="CAUSAL_LM",
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj"],
            )
            llm = get_peft_model(llm, peft_config)
            llm.print_trainable_parameters()
        config = EEGModelForCausalLMConfig.from_separate_configs(
            eeg_encoder_config=eeg_encoder.config, llm_config=llm.config, **kwargs
        )
        return cls(eeg_encoder=eeg_encoder, llm=llm, config=config, use_lora=use_lora)

    def prepare_inputs(self, input_ids1, input_ids2, mm_emb, type="train"):
        batch_size, max_length = input_ids1.shape
        hidden_dim = mm_emb.shape[-1]
        mm_seq_len = mm_emb.shape[1]

        # Compute token embeddings
        if self.use_lora:
            try:
                input_embeds1 = self.llm.model.model.embed_tokens(input_ids1)
                input_embeds2 = self.llm.model.model.embed_tokens(input_ids2)
            except:
                # for decoder only models like OPT
                input_embeds1 = self.llm.model.model.decoder.embed_tokens(input_ids1)
                input_embeds2 = self.llm.model.model.decoder.embed_tokens(input_ids2)
        else:
            try:
                input_embeds1 = self.llm.model.embed_tokens(input_ids1)
                input_embeds2 = self.llm.model.embed_tokens(input_ids2)
            except:
                input_embeds1 = self.llm.model.decoder.embed_tokens(input_ids1)
                input_embeds2 = self.llm.model.decoder.embed_tokens(input_ids2)

        # Create attention masks (1 for non-padding tokens, 0 for padding tokens)
        attention_masks1 = (input_ids1 != self.padding_token_id).float()
        attention_masks2 = (input_ids2 != self.padding_token_id).float()

        # Compute the effective length for each input
        effective_lengths1 = attention_masks1.sum(dim=1).long()
        effective_lengths2 = attention_masks2.sum(dim=1).long()

        # Calculate the maximum effective lengths for positioning
        max_effective_length1 = max(effective_lengths1).item()
        max_effective_length2 = max(effective_lengths2).item()

        # Initialize final embeddings and labels
        final_max_length = mm_seq_len + max_effective_length1 + max_effective_length2

        final_input_embeds = torch.zeros(
            batch_size, final_max_length, hidden_dim, device=input_embeds1.device
        )
        attention_masks = torch.zeros(
            batch_size, final_max_length, device=input_embeds1.device
        )
        labels = torch.full(
            (batch_size, final_max_length),
            IGNORE_INDEX,
            device=input_ids1.device,
        )

        for i in range(batch_size):
            effective_length1 = effective_lengths1[i].item()
            effective_length2 = effective_lengths2[i].item()

            total_len = mm_seq_len + effective_length1 + effective_length2
            start_idx = final_max_length - total_len
            
            final_input_embeds[
                i,
                start_idx: start_idx + effective_length1,
                :,
            ] = input_embeds1[i, -effective_length1:, :]

            final_input_embeds[i, start_idx+ effective_length1 : start_idx + effective_length1+ mm_seq_len, :] = mm_emb[
                i, :, :
            ]

            final_input_embeds[
                i, start_idx + effective_length1 + mm_seq_len : final_max_length, :
            ] = input_embeds2[i, -effective_length2:, :]

            attention_masks[i, start_idx:] = 1
            labels[
                i, start_idx: start_idx + effective_length1
            ] = IGNORE_INDEX
            
            # labels[i, start_idx+ effective_length1 : start_idx + effective_length1+ mm_seq_len] = IGNORE_INDEX
            

            labels[i, start_idx + effective_length1 + mm_seq_len : final_max_length] = (
                input_ids2[i, -effective_length2:]
            )

        # Create position ids
        final_input_embeds = final_input_embeds.to(input_embeds1.dtype)

        attention_masks = attention_masks.to(input_embeds1.dtype)
        # print(attention_masks)
        # if type != "train":
        #     attention_masks = None

        return final_input_embeds, attention_masks, labels

    def forward(
        self,
        input_ids1,
        input_ids2,
        mm_embeds=None,
        past_key_values=None,
        use_cache=None,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
        **kwargs,
    ):
        if mm_embeds is None:
            raise ValueError("mm_embeds cannot be None")

        if mm_embeds.dim() != 3 or mm_embeds.size(-1) != self.llm.config.hidden_size:
            raise ValueError(
                f"Expected mm_embeds from build_mm_sequence with shape [B, T, H], got {mm_embeds.shape}"
            )

        final_input_embeds, attention_masks, labels = self.prepare_inputs(
            input_ids1=input_ids1,
            input_ids2=input_ids2,
            mm_emb=mm_embeds,
        )

        try:
            llm_outputs = self.llm(
                input_ids=None,
                attention_mask=attention_masks,
                inputs_embeds=final_input_embeds,
                labels=labels,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                use_cache=use_cache,
                past_key_values=past_key_values,
                return_dict=return_dict,
                **kwargs,
            )
        except:
            llm_outputs = self.llm(
                input_ids=None,
                inputs_embeds=final_input_embeds,
                labels=labels,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                use_cache=use_cache,
                past_key_values=past_key_values,
                return_dict=return_dict,
                **kwargs,
            )

        return llm_outputs, labels

    def generate(
        self,
        input_ids1,
        input_ids2,
        mm_embeds=None,
        **kwargs,
    ):
        if mm_embeds is None:
            raise ValueError("mm_embeds cannot be None")

        if mm_embeds.dim() != 3 or mm_embeds.size(-1) != self.llm.config.hidden_size:
            raise ValueError(
                f"Expected mm_embeds from build_mm_sequence with shape [B, T, H], got {mm_embeds.shape}"
            )

        final_input_embeds, attention_masks, labels = self.prepare_inputs(
            input_ids1=input_ids1,
            input_ids2=input_ids2,
            mm_emb=mm_embeds,
            type="inference",
        )

        output_ids = self.llm.generate(
            input_ids=None,
            attention_mask=attention_masks,
            position_ids=None,
            inputs_embeds=final_input_embeds,
            pad_token_id=self.padding_token_id,
            eos_token_id=self.llm.config.eos_token_id,
            **kwargs,
        )
        return output_ids, labels