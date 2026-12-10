import os
import json
import torch
import torch.nn.functional as F
from tqdm import tqdm
from torch.utils.data import DataLoader

from datautils_txt_window import EEGDataset, Splitter
from channelnet.model_window import ChannelDualViewNetModel
from args_vit16 import get_args_for_encoder_training
from transformers import CLIPVisionModelWithProjection

@torch.no_grad()
def evaluate_stage1(model, clip_model, loader, device):
    model.eval()
    clip_model.eval()

    total = 0

    # classification
    correct_top1 = 0
    correct_top5 = 0

    # CLIP alignment
    mse_sketch_sum = 0.0
    mse_raw_sum = 0.0

    # mean MSE version, easier to interpret
    mse_sketch_mean_sum = 0.0
    mse_raw_mean_sum = 0.0

    # cosine similarity, higher is better
    cos_sketch_sum = 0.0
    cos_raw_sum = 0.0

    for img_data, eeg, labels in tqdm(loader):
        eeg = eeg.to(device)
        labels = labels.to(device)

        sketch_pixels = img_data["sketch_pixel_values"].to(device)
        raw_pixels = img_data["raw_pixel_values"].to(device)

        with torch.no_grad():
            h_sketch = clip_model(pixel_values=sketch_pixels).image_embeds
            h_raw = clip_model(pixel_values=raw_pixels).image_embeds

        out = model(eeg)

        cls_logits = out["cls_logits"]
        z_sketch = out["z_sketch"]
        z_raw = out["z_raw"]

        batch_size = labels.size(0)
        total += batch_size

        # =========================================================
        # 1. Top-1 accuracy
        # =========================================================
        pred_top1 = cls_logits.argmax(dim=1)
        correct_top1 += (pred_top1 == labels).sum().item()

        # =========================================================
        # 2. Top-5 accuracy
        # =========================================================
        k = min(5, cls_logits.size(1))
        pred_top5 = cls_logits.topk(k=k, dim=1).indices  # [B, 5]
        correct_top5 += (pred_top5 == labels.unsqueeze(1)).any(dim=1).sum().item()

        # =========================================================
        # 3. Original summed MSE
        #    这个和你之前的 mse_sketch/mse_raw 保持一致，方便不改旧结果解释
        # =========================================================
        mse_sketch_sum += F.mse_loss(
            z_sketch,
            h_sketch,
            reduction="sum"
        ).item()

        mse_raw_sum += F.mse_loss(
            z_raw,
            h_raw,
            reduction="sum"
        ).item()

        # =========================================================
        # 4. Mean MSE per sample
        #    这个数值更小，更适合论文展示
        # =========================================================
        mse_sketch_per_sample = F.mse_loss(
            z_sketch,
            h_sketch,
            reduction="none"
        ).mean(dim=1)  # [B]

        mse_raw_per_sample = F.mse_loss(
            z_raw,
            h_raw,
            reduction="none"
        ).mean(dim=1)  # [B]

        mse_sketch_mean_sum += mse_sketch_per_sample.sum().item()
        mse_raw_mean_sum += mse_raw_per_sample.sum().item()

        # =========================================================
        # 5. Cosine similarity
        # =========================================================
        cos_sketch = F.cosine_similarity(
            F.normalize(z_sketch, dim=-1),
            F.normalize(h_sketch, dim=-1),
            dim=-1,
        )  # [B]

        cos_raw = F.cosine_similarity(
            F.normalize(z_raw, dim=-1),
            F.normalize(h_raw, dim=-1),
            dim=-1,
        )  # [B]

        cos_sketch_sum += cos_sketch.sum().item()
        cos_raw_sum += cos_raw.sum().item()

    top1_acc = correct_top1 / max(total, 1)
    top5_acc = correct_top5 / max(total, 1)

    return {
        # classification
        "top1_acc": top1_acc,
        "top5_acc": top5_acc,

        # 兼容旧字段，旧表里 acc 就是 Top-1
        "acc": top1_acc,

        # original summed MSE divided by sample number
        # 这就是你之前得到的 41.19 / 52.32 那种数值
        "mse_sketch": mse_sketch_sum / max(total, 1),
        "mse_raw": mse_raw_sum / max(total, 1),

        # mean MSE per feature dimension
        # 论文表格如果想更直观，可以用这两个
        "mse_sketch_mean": mse_sketch_mean_sum / max(total, 1),
        "mse_raw_mean": mse_raw_mean_sum / max(total, 1),

        # cosine similarity
        "cos_sketch": cos_sketch_sum / max(total, 1),
        "cos_raw": cos_raw_sum / max(total, 1),

        "num_samples": total,
    }


def main():
    args = get_args_for_encoder_training()
    device = args.device

    print("=" * 80)
    print("[NEURO MASK]")
    print("NEURO_TIME_KEEP:", os.environ.get("NEURO_TIME_KEEP", ""))
    print("NEURO_TIME_DROP:", os.environ.get("NEURO_TIME_DROP", ""))
    print("NEURO_CHANNEL_KEEP:", os.environ.get("NEURO_CHANNEL_KEEP", ""))
    print("NEURO_CHANNEL_DROP:", os.environ.get("NEURO_CHANNEL_DROP", ""))
    print("NEURO_TAG:", os.environ.get("NEURO_TAG", ""))
    print("=" * 80)

    dataset = EEGDataset(args=args)

    test_loader = DataLoader(
        Splitter(
            dataset,
            split_path=args.splits_path,
            split_num=args.split_num,
            split_name="test",
        ),
        batch_size=args.batch_size,
        drop_last=False,
        shuffle=False,
    )

    model = ChannelDualViewNetModel.from_pretrained(args.output)
    model.to(device)

    clip_model = CLIPVisionModelWithProjection.from_pretrained(args.clip_model)
    clip_model.to(device)
    clip_model.requires_grad_(False)

    result = evaluate_stage1(model, clip_model, test_loader, device)

    tag = os.environ.get("NEURO_TAG", "full")
    out_dir = os.path.join(args.output, "neuro_analysis")
    os.makedirs(out_dir, exist_ok=True)

    out_path = os.path.join(out_dir, f"stage1_neuro_{tag}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print(result)
    print("[Saved]", out_path)


if __name__ == "__main__":
    main()