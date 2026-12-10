import os
import random
import json
import torch
import numpy as np
from tqdm import tqdm
from datautils import EEGDataset, Splitter
from channelnet.model import ChannelNetModel, ChannelMultiNetModel, ChannelDualViewNetModel
from channelnet.config import EEGModelConfig
from args import get_args_for_encoder_training
from loss import MSELoss
from transformers import (
    Trainer,
    TrainingArguments,
    AutoProcessor,
    CLIPVisionModelWithProjection,
)
from torch.utils.data import DataLoader, Dataset
# import evaluate
import torch.nn.functional as F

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

def token_diversity_loss(token_seq):
    """
    token_seq: [B, K, D]
    目标: 轻量去塌缩，不让 K 个 token 学成一样
    做法: 归一化后计算 token-token 相似度，只惩罚非对角项
    """
    z = F.normalize(token_seq, dim=-1)              # [B, K, D]
    sim = torch.matmul(z, z.transpose(1, 2))        # [B, K, K]

    K = sim.size(1)
    eye = torch.eye(K, device=sim.device).unsqueeze(0)
    off_diag = sim * (1.0 - eye)

    return (off_diag ** 2).mean()


def token_variance_loss(token_seq, target_std=1.0, eps=1e-4):
    """
    防止所有 token 一起塌缩到很小的范围
    在 [B*K, D] 上做方差保持
    """
    z = token_seq.reshape(-1, token_seq.size(-1))   # [B*K, D]
    std = torch.sqrt(z.var(dim=0, unbiased=False) + eps)
    return torch.mean(F.relu(target_std - std))
class EEGEncoderTrainer(Trainer):
    def __init__(
        self,
        emb_loss_fn=None,
        cls_loss_fn=None,
        clip_model=None,
        data_loaders=None,
        **kwargs
    ):
        super().__init__(**kwargs)
        self.emb_loss_fn = emb_loss_fn
        self.cls_loss_fn = cls_loss_fn
        self.clip_model = clip_model
        self.data_loaders = data_loaders
        self.softmax = torch.nn.Softmax(dim=1)
        self.device = "cpu"

        # 你可以后面调这些权重
        self.lambda_sketch = 1.0
        self.lambda_raw = 1.0
        self.lambda_fuse = 0.5
        self.lambda_div = 0.05
        self.lambda_var = 0.05

    def compute_accuracy_local(self, preds, labels):
        if len(labels) == 0:
            return 0.0
        correct = sum(int(p == l) for p, l in zip(preds, labels))
        return correct / len(labels)

    def compute_loss(self, model, inputs, return_outputs=False):
        self.model.train()
        img_data, eeg, labels = inputs

        device = eeg.device
        labels = labels.to(device)
        eeg = eeg.to(device)

        sketch_pixels = img_data["sketch_pixel_values"].to(device)
        raw_pixels = img_data["raw_pixel_values"].to(device)

        self.clip_model = self.clip_model.to(device)
        self.clip_model.eval()

        with torch.no_grad():
            h_sketch = self.clip_model(pixel_values=sketch_pixels).image_embeds
            h_raw = self.clip_model(pixel_values=raw_pixels).image_embeds
            # h_fuse = 0.7 * h_sketch + 0.3 * h_raw

        outputs = model(eeg)
        global_emb = outputs["global_emb"]
        cls_output = outputs["cls_logits"]
        token_seq = outputs["token_seq"]
        token_sketch = outputs["token_sketch"]
        token_raw = outputs["token_raw"]
        z_sketch = outputs["z_sketch"]
        z_raw = outputs["z_raw"]

        loss_sketch = self.emb_loss_fn(E1=z_sketch, E2=h_sketch)
        loss_raw = self.emb_loss_fn(E1=z_raw, E2=h_raw)
        # loss_fuse = self.emb_loss_fn(E1=global_emb, E2=h_fuse)
        cls_loss = self.cls_loss_fn(cls_output, labels)

        div_loss = 0.5 * (
            token_diversity_loss(token_sketch) + token_diversity_loss(token_raw)
        )
        var_loss = token_variance_loss(token_seq)

        loss = (
            cls_loss
            + self.lambda_sketch * loss_sketch
            + self.lambda_raw * loss_raw
            # + self.lambda_fuse * loss_fuse
            + self.lambda_div * div_loss
            + self.lambda_var * var_loss
        )

        self.device = device
        return (loss, cls_output) if return_outputs else loss

    def get_train_dataloader(self):
        return self.data_loaders["train"]

    def get_eval_dataloader(self, eval_dataset=None):
        return self.data_loaders["val"]

    def get_test_dataloader(self, test_dataset: Dataset) -> DataLoader:
        return self.data_loaders["test"]

    @torch.no_grad()
    def _run_eval_loop(self, dataloader, split_name="eval"):
        self.model.eval()
        self.clip_model.eval()

        total_loss = 0.0
        all_labels = []
        all_preds = []

        for batch in tqdm(dataloader):
            img_data, eeg_data, labels = batch

            device = next(self.model.parameters()).device
            eeg_data = eeg_data.to(device)
            labels = labels.to(device)

            sketch_pixels = img_data["sketch_pixel_values"].to(device)
            raw_pixels = img_data["raw_pixel_values"].to(device)

            h_sketch = self.clip_model(pixel_values=sketch_pixels).image_embeds
            h_raw = self.clip_model(pixel_values=raw_pixels).image_embeds
            # h_fuse = 0.7 * h_sketch + 0.3 * h_raw

            outputs = self.model(eeg_data)
            global_emb = outputs["global_emb"]
            cls_output = outputs["cls_logits"]
            token_seq = outputs["token_seq"]
            token_sketch = outputs["token_sketch"]
            token_raw = outputs["token_raw"]
            z_sketch = outputs["z_sketch"]
            z_raw = outputs["z_raw"]

            loss_sketch = self.emb_loss_fn(E1=z_sketch, E2=h_sketch)
            loss_raw = self.emb_loss_fn(E1=z_raw, E2=h_raw)
            # loss_fuse = self.emb_loss_fn(E1=global_emb, E2=h_fuse)
            cls_loss = self.cls_loss_fn(cls_output, labels)

            div_loss = 0.5 * (
                token_diversity_loss(token_sketch) + token_diversity_loss(token_raw)
            )
            var_loss = token_variance_loss(token_seq)

            loss = (
                cls_loss
                + self.lambda_sketch * loss_sketch
                + self.lambda_raw * loss_raw
                # + self.lambda_fuse * loss_fuse
                + self.lambda_div * div_loss
                + self.lambda_var * var_loss
            )

            total_loss += loss.item()
            preds = self.softmax(cls_output).argmax(dim=1)
            all_labels.extend(labels.tolist())
            all_preds.extend(preds.tolist())

        acc = self.compute_accuracy_local(all_preds, all_labels)
        print({f"{split_name}_loss": total_loss, "acc": acc})
        return total_loss, acc

    def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix="eval"):
        eval_loss, eval_acc = self._run_eval_loop(
            self.get_eval_dataloader(eval_dataset), split_name="eval"
        )
        test_loss, test_acc = self._run_eval_loop(
            self.get_test_dataloader(None), split_name="test"
        )
        return {"eval_loss": eval_loss, "eval_acc": eval_acc, "test_acc": test_acc}

def set_gradients(module, requires_grad):
    for param in module.parameters():
        param.requires_grad = requires_grad


def main():
    args = get_args_for_encoder_training()
    set_seed(42)
    # processor = AutoProcessor.from_pretrained(args.clip_model)
    clip_model = CLIPVisionModelWithProjection.from_pretrained(args.clip_model)
    clip_model.to(args.device)
    clip_model.requires_grad_(False)
    set_gradients(clip_model, False)
    clip_model.eval()
    # =========================
    # 打印当前使用的 CLIP 模型信息
    # =========================
    print("\n" + "=" * 80)
    print("[CLIP MODEL CHECK]")
    print(f"args.clip_model: {args.clip_model}")
    print(f"model class: {clip_model.__class__.__name__}")

    if hasattr(clip_model, "config"):
        print(f"config.model_type: {getattr(clip_model.config, 'model_type', None)}")
        print(f"config.projection_dim: {getattr(clip_model.config, 'projection_dim', None)}")

        if hasattr(clip_model.config, "vision_config"):
            vision_cfg = clip_model.config.vision_config
            print(f"vision hidden_size: {getattr(vision_cfg, 'hidden_size', None)}")
            print(f"vision image_size: {getattr(vision_cfg, 'image_size', None)}")
            print(f"vision patch_size: {getattr(vision_cfg, 'patch_size', None)}")
            print(f"vision num_hidden_layers: {getattr(vision_cfg, 'num_hidden_layers', None)}")
            print(f"vision num_attention_heads: {getattr(vision_cfg, 'num_attention_heads', None)}")

    # 用假图像测试输出维度，防止 z_sketch / z_raw 维度对不上
    try:
        if hasattr(clip_model.config, "vision_config"):
            image_size = getattr(clip_model.config.vision_config, "image_size", 224)
        else:
            image_size = 224

        dummy_pixels = torch.randn(2, 3, image_size, image_size).to(args.device)

        with torch.no_grad():
            dummy_embeds = clip_model(pixel_values=dummy_pixels).image_embeds

        print(f"test image_embeds shape: {tuple(dummy_embeds.shape)}")
    except Exception as e:
        print(f"[WARNING] Failed to test CLIP output shape: {e}")

    print("=" * 80 + "\n")
    dataset = EEGDataset(args=args)
    train_split = Splitter(
        dataset,
        split_path=args.splits_path,
        split_num=args.split_num,
        split_name="train",
    )
    
    val_split = Splitter(
        dataset,
        split_path=args.splits_path,
        split_num=args.split_num,
        split_name="val",
    )
    
    test_split = Splitter(
        dataset,
        split_path=args.splits_path,
        split_num=args.split_num,
        split_name="test",
    )
    
    loaders = {
        "train": DataLoader(
            train_split,
            batch_size=args.batch_size,
            drop_last=True,
            shuffle=True,
        ),
        "val": DataLoader(
            val_split,
            batch_size=args.batch_size,
            drop_last=False,
            shuffle=False,
        ),
        "test": DataLoader(
            test_split,
            batch_size=args.batch_size,
            drop_last=False,
            shuffle=False,
        ),
    }

    config = EEGModelConfig()
    config.num_tokens = 8   # 建议先 8，后面再做 4/8/12 消融
    config.save_pretrained(args.output)
    # model = ChannelNetModel(config=config)
    # model = ChannelMultiNetModel(config=config)
    model = ChannelDualViewNetModel(config=config)

    training_arguments = TrainingArguments(
        output_dir=args.output,
        num_train_epochs=args.num_epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        optim=args.optim,
        save_steps=args.save_steps,
        logging_steps=args.logging_steps,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        max_grad_norm=args.max_grad_norm,
        max_steps=args.max_steps,
        warmup_ratio=args.warmup_ratio,
        group_by_length=args.group_by_length,
        lr_scheduler_type=args.lr_scheduler_type,
        load_best_model_at_end=True,
        save_strategy="epoch",
        eval_strategy="epoch",
        report_to="none", 
    )
    trainer = EEGEncoderTrainer(
        model=model,
        args=training_arguments,
        train_dataset=dataset,
        eval_dataset=dataset,
        emb_loss_fn=MSELoss(),
        cls_loss_fn=torch.nn.CrossEntropyLoss(),
        data_loaders=loaders,
        clip_model=clip_model,
    )
    trainer.train()
    model.save_pretrained(args.output)


if __name__ == "__main__":
    main()