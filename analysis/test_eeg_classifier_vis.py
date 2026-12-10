import os
import csv
import json
import random
import torch
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from torch.utils.data import DataLoader
import torch.nn.functional as F

from transformers import (
    CLIPVisionModelWithProjection,
)
from datautils import EEGDataset, Splitter
from channelnet.model import ChannelDualViewNetModel
from channelnet.config import EEGModelConfig
from args import get_args_for_encoder_training


THINGS_40_CLASS_NAMES = [
    "airplane",
    "ball",
    "bicycle",
    "brush",
    "butterfly",
    "camera",
    "camp or camping",
    "canoe or boat",
    "car",
    "cat",
    "cell phone",
    "chair",
    "clownfish or fish",
    "coffee maker",
    "coffee mug",
    "computer",
    "dog",
    "elephant",
    "flower",
    "fruits and vegetables",
    "girl",
    "gloves",
    "guitar",
    "gun",
    "handbag",
    "horse",
    "ironing machine",
    "monkey",
    "mushroom",
    "panda or pandas",
    "parachute",
    "piano",
    "pizza",
    "pool table",
    "pumpkin",
    "rocket",
    "shoes",
    "tower",
    "train",
    "watch or watches",
]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def cosine_similarity_per_sample(
    feature_a: torch.Tensor,
    feature_b: torch.Tensor,
):
    """
    输入：
        feature_a: [B, D]
        feature_b: [B, D]

    输出：
        每个样本的余弦相似度：[B]
    """
    if feature_a.dim() != 2:
        raise ValueError(
            f"feature_a should be [B,D], got {feature_a.shape}"
        )

    if feature_b.dim() != 2:
        raise ValueError(
            f"feature_b should be [B,D], got {feature_b.shape}"
        )

    if feature_a.shape != feature_b.shape:
        raise ValueError(
            "Feature shape mismatch: "
            f"{feature_a.shape} vs {feature_b.shape}"
        )

    feature_a = F.normalize(
        feature_a.float(),
        dim=-1,
    )

    feature_b = F.normalize(
        feature_b.float(),
        dim=-1,
    )

    return (
        feature_a * feature_b
    ).sum(dim=-1)
def bootstrap_mean_ci(
    values,
    n_bootstrap=5000,
    confidence=0.95,
    seed=42,
):
    """
    对样本均值计算 bootstrap 置信区间。

    values:
        一维 numpy 数组
    """
    values = np.asarray(
        values,
        dtype=np.float64,
    )

    if values.ndim != 1:
        raise ValueError(
            f"values must be 1D, got {values.shape}"
        )

    if len(values) == 0:
        raise ValueError(
            "Cannot bootstrap an empty array."
        )

    rng = np.random.default_rng(seed)

    bootstrap_means = np.empty(
        n_bootstrap,
        dtype=np.float64,
    )

    num_samples = len(values)

    for index in range(n_bootstrap):
        sampled_indices = rng.integers(
            low=0,
            high=num_samples,
            size=num_samples,
        )

        bootstrap_means[index] = values[
            sampled_indices
        ].mean()

    alpha = 1.0 - confidence

    lower = np.quantile(
        bootstrap_means,
        alpha / 2.0,
    )

    upper = np.quantile(
        bootstrap_means,
        1.0 - alpha / 2.0,
    )

    return {
        "mean": float(values.mean()),
        "std": float(values.std(ddof=1)),
        "ci_lower": float(lower),
        "ci_upper": float(upper),
        "n": int(num_samples),
    }
def plot_branch_alignment_matrix(
    alignment_matrix,
    save_path,
):
    """
    alignment_matrix:
        [[S_ss, S_sr],
         [S_rs, S_rr]]
    """
    alignment_matrix = np.asarray(
        alignment_matrix,
        dtype=np.float64,
    )

    if alignment_matrix.shape != (2, 2):
        raise ValueError(
            "alignment_matrix must have shape [2,2], "
            f"got {alignment_matrix.shape}"
        )

    row_names = [
        "Sketch EEG",
        "Raw EEG",
    ]

    column_names = [
        "Sketch Image",
        "Raw Image",
    ]

    plt.figure(
        figsize=(6.5, 5.5)
    )

    image = plt.imshow(
        alignment_matrix,
        interpolation="nearest",
        cmap="Blues",
    )

    plt.colorbar(
        image,
        fraction=0.046,
        pad=0.04,
    )

    plt.xticks(
        np.arange(2),
        column_names,
        fontsize=11,
    )

    plt.yticks(
        np.arange(2),
        row_names,
        fontsize=11,
    )

    plt.xlabel(
        "CLIP image representation",
        fontsize=12,
    )

    plt.ylabel(
        "EEG representation",
        fontsize=12,
    )

    plt.title(
        "Branch-Level EEG–Image Alignment",
        fontsize=13,
    )

    threshold = (
        alignment_matrix.max()
        + alignment_matrix.min()
    ) / 2.0

    for row in range(2):
        for column in range(2):
            value = alignment_matrix[
                row,
                column,
            ]

            plt.text(
                column,
                row,
                f"{value:.4f}",
                horizontalalignment="center",
                verticalalignment="center",
                fontsize=13,
                color=(
                    "white"
                    if value > threshold
                    else "black"
                ),
            )

    plt.tight_layout()

    plt.savefig(
        save_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()
def get_class_names(dataset, num_classes):
    """
    Try to obtain class names from dataset. If unavailable, use the THINGS-40 fallback list.
    You must make sure that the class order is exactly the same as the label index order.
    """
    candidate_attrs = ["class_names", "classes", "label_names", "id2label"]

    for attr in candidate_attrs:
        if hasattr(dataset, attr):
            value = getattr(dataset, attr)

            if isinstance(value, (list, tuple)) and len(value) == num_classes:
                return [str(x) for x in value]

            if isinstance(value, dict) and len(value) == num_classes:
                return [str(value.get(i, value.get(str(i), f"class_{i}"))) for i in range(num_classes)]

    if num_classes == 40:
        return THINGS_40_CLASS_NAMES

    return [f"class_{i}" for i in range(num_classes)]


def build_confusion_matrix(y_true, y_pred, num_classes):
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    return cm


def save_confusion_matrix_csv(cm, class_names, save_path):
    with open(save_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["True \\ Pred"] + class_names)
        for i, row in enumerate(cm):
            writer.writerow([class_names[i]] + row.tolist())


def plot_confusion_matrix(cm, class_names, save_path, normalize=False):
    """
    Save confusion matrix figure.
    Rows are true labels and columns are predicted labels.
    """
    if normalize:
        row_sum = cm.sum(axis=1, keepdims=True)
        cm_show = cm / np.maximum(row_sum, 1)
        fmt = ".2f"
        title = "Normalized Confusion Matrix"
    else:
        cm_show = cm
        fmt = "d"
        title = "Confusion Matrix"

    num_classes = len(class_names)

    plt.figure(figsize=(18, 16))
    im = plt.imshow(cm_show, interpolation="nearest", cmap="Blues")
    plt.title(title, fontsize=16)
    plt.colorbar(im, fraction=0.046, pad=0.04)

    tick_marks = np.arange(num_classes)
    plt.xticks(tick_marks, class_names, rotation=90, fontsize=8)
    plt.yticks(tick_marks, class_names, fontsize=8)

    plt.xlabel("Predicted label", fontsize=12)
    plt.ylabel("True label", fontsize=12)

    thresh = cm_show.max() / 2.0 if cm_show.max() > 0 else 0.5

    for i in range(num_classes):
        for j in range(num_classes):
            value = cm_show[i, j]
            if normalize:
                text = format(value, fmt)
            else:
                text = format(int(value), fmt)

            plt.text(
                j,
                i,
                text,
                ha="center",
                va="center",
                fontsize=6,
                color="white" if value > thresh else "black",
            )

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


def save_top5_predictions_csv(records, class_names, save_path):
    """
    Save top-5 predicted classes and probabilities for each test sample.
    """
    header = [
        "sample_idx",
        "true_label",
        "true_name",
        "pred_label",
        "pred_name",
        "correct",
    ]

    for k in range(1, 6):
        header += [f"top{k}_label", f"top{k}_name", f"top{k}_prob"]

    with open(save_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(header)

        for r in records:
            row = [
                r["sample_idx"],
                r["true_label"],
                class_names[r["true_label"]],
                r["pred_label"],
                class_names[r["pred_label"]],
                int(r["correct"]),
            ]

            for label, prob in zip(r["top5_labels"], r["top5_probs"]):
                row += [label, class_names[label], f"{prob:.6f}"]

            writer.writerow(row)


def save_wrong_predictions_csv(records, class_names, save_path):
    wrong_records = [r for r in records if not r["correct"]]

    header = [
        "sample_idx",
        "true_label",
        "true_name",
        "pred_label",
        "pred_name",
        "pred_prob",
        "top5",
    ]

    with open(save_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(header)

        for r in wrong_records:
            top5_str = "; ".join(
                [
                    f"{class_names[label]}({prob:.4f})"
                    for label, prob in zip(r["top5_labels"], r["top5_probs"])
                ]
            )

            writer.writerow(
                [
                    r["sample_idx"],
                    r["true_label"],
                    class_names[r["true_label"]],
                    r["pred_label"],
                    class_names[r["pred_label"]],
                    f"{r['top5_probs'][0]:.6f}",
                    top5_str,
                ]
            )


def save_per_class_accuracy(cm, class_names, save_path):
    total = cm.sum(axis=1)
    correct = np.diag(cm)
    acc = correct / np.maximum(total, 1)

    with open(save_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["class_id", "class_name", "correct", "total", "accuracy"])

        for i, name in enumerate(class_names):
            writer.writerow(
                [
                    i,
                    name,
                    int(correct[i]),
                    int(total[i]),
                    f"{acc[i]:.6f}",
                ]
            )


def main():
    args = get_args_for_encoder_training()
    set_seed(42)

    dataset = EEGDataset(args=args)

    loaders = {}
    for split in ["train", "val", "test"]:
        loaders[split] = DataLoader(
            Splitter(
                dataset,
                split_path=args.splits_path,
                split_num=args.split_num,
                split_name=split,
            ),
            batch_size=args.batch_size,
            drop_last=False if split != "train" else True,
            shuffle=True if split == "train" else False,
        )

    test_loader = loaders["test"]

    # 从训练输出目录读取当时保存的真实配置，
    # 避免测试时重新使用默认 num_tokens 等参数
    config = EEGModelConfig.from_pretrained(
        args.output
    )

    print("\n" + "=" * 80)
    print("[EEG MODEL CONFIG CHECK]")
    print(f"Model path: {args.output}")
    print(f"num_tokens: {getattr(config, 'num_tokens', None)}")
    print("=" * 80)

    model = ChannelDualViewNetModel.from_pretrained(
        pretrained_model_name_or_path=args.output,
        config=config,
    )

    model.to(args.device)
    model.eval()
    # ============================================================
    # Load the exact same CLIP vision encoder used in Stage 1
    # ============================================================
    print("\n" + "=" * 80)
    print("[ALIGNMENT EVALUATION: CLIP MODEL]")
    print(f"CLIP source: {args.clip_model}")
    print("=" * 80)

    clip_model = (
        CLIPVisionModelWithProjection
        .from_pretrained(
            args.clip_model
        )
    )

    clip_model.to(args.device)
    clip_model.requires_grad_(False)
    clip_model.eval()

    if hasattr(
        clip_model.config,
        "projection_dim",
    ):
        print(
            "CLIP projection dimension:",
            clip_model.config.projection_dim,
        )
    softmax = torch.nn.Softmax(dim=1)

    all_labels = []
    all_preds = []
    all_top5_labels = []
    all_top5_probs = []
    # ============================================================
    # Branch-level 2x2 alignment results
    # ============================================================
    all_s_ss = []
    all_s_sr = []
    all_s_rs = []
    all_s_rr = []

    # 额外记录 sketch/raw 图像本身有多相似
    all_image_view_cosine = []

    alignment_records = []
    sample_idx = 0
    records = []

    save_dir = os.path.join(
        args.output,
        "test_eval_results",
    )

    # 必须先创建目录，后面才能写 CSV、JSON 和图片
    os.makedirs(
        save_dir,
        exist_ok=True,
    )

    # 这里只定义路径，不能提前写入结果
    alignment_csv = os.path.join(
        save_dir,
        "branch_alignment_per_sample.csv",
    )

    alignment_json = os.path.join(
        save_dir,
        "branch_alignment_summary.json",
    )

    alignment_heatmap = os.path.join(
        save_dir,
        "branch_alignment_2x2.png",
    )
    with torch.no_grad():
        for batch in tqdm(
            test_loader,
            desc="Testing and computing 2x2 alignment",
        ):
            img_data, eeg_data, labels = batch

            eeg_data = eeg_data.to(args.device)
            labels = labels.to(args.device)

            # ----------------------------------------------------
            # 1. Obtain the two image views
            # ----------------------------------------------------
            if not isinstance(img_data, dict):
                raise TypeError(
                    "The first item returned by EEGDataset must be "
                    "a dictionary containing sketch_pixel_values "
                    "and raw_pixel_values."
                )

            if "sketch_pixel_values" not in img_data:
                raise KeyError(
                    "img_data has no key: sketch_pixel_values"
                )

            if "raw_pixel_values" not in img_data:
                raise KeyError(
                    "img_data has no key: raw_pixel_values"
                )

            sketch_pixels = img_data[
                "sketch_pixel_values"
            ].to(args.device)

            raw_pixels = img_data[
                "raw_pixel_values"
            ].to(args.device)

            # ----------------------------------------------------
            # 2. CLIP image representations
            # ----------------------------------------------------
            h_sketch = clip_model(
                pixel_values=sketch_pixels
            ).image_embeds

            h_raw = clip_model(
                pixel_values=raw_pixels
            ).image_embeds

            # ----------------------------------------------------
            # 3. EEG representations
            # ----------------------------------------------------
            output = model(eeg_data)

            cls_logits = output["cls_logits"]

            if "z_sketch" not in output:
                raise KeyError(
                    "Model output has no z_sketch."
                )

            if "z_raw" not in output:
                raise KeyError(
                    "Model output has no z_raw."
                )

            z_sketch = output["z_sketch"]
            z_raw = output["z_raw"]

            # ----------------------------------------------------
            # 4. Shape checks
            # ----------------------------------------------------
            if z_sketch.shape != h_sketch.shape:
                raise RuntimeError(
                    "z_sketch and h_sketch shape mismatch: "
                    f"{z_sketch.shape} vs {h_sketch.shape}"
                )

            if z_raw.shape != h_raw.shape:
                raise RuntimeError(
                    "z_raw and h_raw shape mismatch: "
                    f"{z_raw.shape} vs {h_raw.shape}"
                )

            # ----------------------------------------------------
            # 5. Four matched-sample cosine similarities
            # ----------------------------------------------------
            score_ss = cosine_similarity_per_sample(
                z_sketch,
                h_sketch,
            )

            score_sr = cosine_similarity_per_sample(
                z_sketch,
                h_raw,
            )

            score_rs = cosine_similarity_per_sample(
                z_raw,
                h_sketch,
            )

            score_rr = cosine_similarity_per_sample(
                z_raw,
                h_raw,
            )

            # 图像两个视图本身的相似度
            image_view_cosine = (
                cosine_similarity_per_sample(
                    h_sketch,
                    h_raw,
                )
            )

            all_s_ss.extend(
                score_ss.detach().cpu().tolist()
            )

            all_s_sr.extend(
                score_sr.detach().cpu().tolist()
            )

            all_s_rs.extend(
                score_rs.detach().cpu().tolist()
            )

            all_s_rr.extend(
                score_rr.detach().cpu().tolist()
            )

            all_image_view_cosine.extend(
                image_view_cosine
                .detach()
                .cpu()
                .tolist()
            )

            probs = softmax(cls_logits)
            preds = probs.argmax(dim=1)

            num_classes = probs.shape[1]
            topk = min(5, num_classes)
            top5_probs, top5_labels = torch.topk(probs, k=topk, dim=1)

            labels_cpu = labels.detach().cpu().numpy()
            preds_cpu = preds.detach().cpu().numpy()
            top5_labels_cpu = top5_labels.detach().cpu().numpy()
            top5_probs_cpu = top5_probs.detach().cpu().numpy()
            score_ss_cpu = (
                score_ss.detach().cpu().numpy()
            )

            score_sr_cpu = (
                score_sr.detach().cpu().numpy()
            )

            score_rs_cpu = (
                score_rs.detach().cpu().numpy()
            )

            score_rr_cpu = (
                score_rr.detach().cpu().numpy()
            )

            image_view_cosine_cpu = (
                image_view_cosine
                .detach()
                .cpu()
                .numpy()
            )
            for i in range(labels_cpu.shape[0]):
                true_label = int(labels_cpu[i])
                pred_label = int(preds_cpu[i])

                all_labels.append(true_label)
                all_preds.append(pred_label)
                all_top5_labels.append(top5_labels_cpu[i].tolist())
                all_top5_probs.append(top5_probs_cpu[i].tolist())

                records.append(
                    {
                        "sample_idx": sample_idx,
                        "true_label": true_label,
                        "pred_label": pred_label,
                        "correct": pred_label == true_label,
                        "top5_labels": [int(x) for x in top5_labels_cpu[i].tolist()],
                        "top5_probs": [float(x) for x in top5_probs_cpu[i].tolist()],
                    }
                )
                alignment_records.append(
                    {
                        "sample_idx": sample_idx,
                        "true_label": true_label,
                        "pred_label": pred_label,

                        "S_ss": float(
                            score_ss_cpu[i]
                        ),

                        "S_sr": float(
                            score_sr_cpu[i]
                        ),

                        "S_rs": float(
                            score_rs_cpu[i]
                        ),

                        "S_rr": float(
                            score_rr_cpu[i]
                        ),

                        "delta_sketch": float(
                            score_ss_cpu[i]
                            - score_sr_cpu[i]
                        ),

                        "delta_raw": float(
                            score_rr_cpu[i]
                            - score_rs_cpu[i]
                        ),

                        "image_view_cosine": float(
                            image_view_cosine_cpu[i]
                        ),
                    }
                )
                sample_idx += 1

    # ============================================================
    # Aggregate classification and 2x2 alignment results
    # ============================================================
    all_labels = np.asarray(
        all_labels,
        dtype=np.int64,
    )

    all_preds = np.asarray(
        all_preds,
        dtype=np.int64,
    )

    all_s_ss = np.asarray(
        all_s_ss,
        dtype=np.float64,
    )

    all_s_sr = np.asarray(
        all_s_sr,
        dtype=np.float64,
    )

    all_s_rs = np.asarray(
        all_s_rs,
        dtype=np.float64,
    )

    all_s_rr = np.asarray(
        all_s_rr,
        dtype=np.float64,
    )

    all_image_view_cosine = np.asarray(
        all_image_view_cosine,
        dtype=np.float64,
    )

    # 防止测试集没有实际产生样本
    if len(all_labels) == 0:
        raise RuntimeError(
            "No test samples were evaluated. "
            "Please check the test split and DataLoader."
        )

    # 五个相似度数组必须与测试样本数一致
    num_test_samples = len(all_labels)

    alignment_lengths = {
        "S_ss": len(all_s_ss),
        "S_sr": len(all_s_sr),
        "S_rs": len(all_s_rs),
        "S_rr": len(all_s_rr),
        "image_view_cosine": len(
            all_image_view_cosine
        ),
    }

    for name, length in alignment_lengths.items():
        if length != num_test_samples:
            raise RuntimeError(
                f"{name} sample count mismatch: "
                f"{length} vs {num_test_samples}"
            )

    # ============================================================
    # Paired specialization margins
    # 必须先计算差值，才能做 bootstrap
    # ============================================================
    delta_sketch = (
        all_s_ss - all_s_sr
    )

    delta_raw = (
        all_s_rr - all_s_rs
    )

    # ============================================================
    # 2x2 alignment matrix
    # Rows: EEG branch
    # Columns: image view
    # ============================================================
    alignment_matrix = np.array(
        [
            [
                all_s_ss.mean(),
                all_s_sr.mean(),
            ],
            [
                all_s_rs.mean(),
                all_s_rr.mean(),
            ],
        ],
        dtype=np.float64,
    )

    # ============================================================
    # Bootstrap statistics
    # ============================================================
    statistics_ss = bootstrap_mean_ci(
        all_s_ss,
        n_bootstrap=5000,
        seed=42,
    )

    statistics_sr = bootstrap_mean_ci(
        all_s_sr,
        n_bootstrap=5000,
        seed=43,
    )

    statistics_rs = bootstrap_mean_ci(
        all_s_rs,
        n_bootstrap=5000,
        seed=44,
    )

    statistics_rr = bootstrap_mean_ci(
        all_s_rr,
        n_bootstrap=5000,
        seed=45,
    )

    # 对配对差值做 bootstrap，而不是分别比较两个独立均值
    statistics_delta_sketch = bootstrap_mean_ci(
        delta_sketch,
        n_bootstrap=5000,
        seed=46,
    )

    statistics_delta_raw = bootstrap_mean_ci(
        delta_raw,
        n_bootstrap=5000,
        seed=47,
    )

    statistics_image_view = bootstrap_mean_ci(
        all_image_view_cosine,
        n_bootstrap=5000,
        seed=48,
    )
    # ============================================================
    # Save per-sample alignment results
    # ============================================================
    alignment_fieldnames = [
        "sample_idx",
        "true_label",
        "pred_label",
        "S_ss",
        "S_sr",
        "S_rs",
        "S_rr",
        "delta_sketch",
        "delta_raw",
        "image_view_cosine",
    ]

    with open(
        alignment_csv,
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=alignment_fieldnames,
        )

        writer.writeheader()
        writer.writerows(
            alignment_records
        )
    # ============================================================
    # Build and save alignment summary
    # ============================================================
    alignment_summary = {
        "definition": {
            "S_ss": (
                "cosine(z_sketch, h_sketch)"
            ),
            "S_sr": (
                "cosine(z_sketch, h_raw)"
            ),
            "S_rs": (
                "cosine(z_raw, h_sketch)"
            ),
            "S_rr": (
                "cosine(z_raw, h_raw)"
            ),
            "delta_sketch": (
                "S_ss - S_sr"
            ),
            "delta_raw": (
                "S_rr - S_rs"
            ),
        },

        "matrix": {
            "rows": [
                "Sketch EEG",
                "Raw EEG",
            ],
            "columns": [
                "Sketch Image",
                "Raw Image",
            ],
            "values": (
                alignment_matrix.tolist()
            ),
        },

        "S_ss": statistics_ss,
        "S_sr": statistics_sr,
        "S_rs": statistics_rs,
        "S_rr": statistics_rr,

        "delta_sketch": (
            statistics_delta_sketch
        ),

        "delta_raw": (
            statistics_delta_raw
        ),

        "image_view_cosine": (
            statistics_image_view
        ),

        "specialization_checks": {
            "S_ss_greater_than_S_sr": bool(
                all_s_ss.mean()
                > all_s_sr.mean()
            ),

            "S_rr_greater_than_S_rs": bool(
                all_s_rr.mean()
                > all_s_rs.mean()
            ),

            "delta_sketch_ci_above_zero": bool(
                statistics_delta_sketch[
                    "ci_lower"
                ] > 0.0
            ),

            "delta_raw_ci_above_zero": bool(
                statistics_delta_raw[
                    "ci_lower"
                ] > 0.0
            ),
        },

        "n_test": int(
            num_test_samples
        ),
    }

    with open(
        alignment_json,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            alignment_summary,
            file,
            ensure_ascii=False,
            indent=4,
        )
    num_classes = int(max(all_labels.max(), all_preds.max()) + 1)
    class_names = get_class_names(dataset, num_classes)

    top1_acc = float((all_labels == all_preds).mean())

    top5_correct = 0
    for true_label, top5_labels in zip(all_labels, all_top5_labels):
        if int(true_label) in [int(x) for x in top5_labels]:
            top5_correct += 1

    top5_acc = top5_correct / len(all_labels)

    cm = build_confusion_matrix(all_labels, all_preds, num_classes)

    confusion_png = os.path.join(save_dir, "confusion_matrix_counts.png")
    confusion_norm_png = os.path.join(save_dir, "confusion_matrix_normalized.png")
    confusion_csv = os.path.join(save_dir, "confusion_matrix_counts.csv")
    top5_csv = os.path.join(save_dir, "top5_predictions.csv")
    wrong_csv = os.path.join(save_dir, "wrong_predictions.csv")
    per_class_csv = os.path.join(save_dir, "per_class_accuracy.csv")
    summary_json = os.path.join(save_dir, "summary.json")

    plot_confusion_matrix(cm, class_names, confusion_png, normalize=False)
    plot_confusion_matrix(cm, class_names, confusion_norm_png, normalize=True)
    save_confusion_matrix_csv(cm, class_names, confusion_csv)
    save_top5_predictions_csv(records, class_names, top5_csv)
    save_wrong_predictions_csv(records, class_names, wrong_csv)
    save_per_class_accuracy(cm, class_names, per_class_csv)

    summary = {
        "top1_acc": top1_acc,
        "top5_acc": top5_acc,
        "n_test": int(len(all_labels)),
        "num_classes": int(num_classes),
        "save_dir": save_dir,

        "confusion_matrix_counts_png": (
            confusion_png
        ),

        "confusion_matrix_normalized_png": (
            confusion_norm_png
        ),

        "top5_predictions_csv": (
            top5_csv
        ),

        "wrong_predictions_csv": (
            wrong_csv
        ),

        "per_class_accuracy_csv": (
            per_class_csv
        ),

        # 新增
        "alignment_matrix": (
            alignment_matrix.tolist()
        ),

        "delta_sketch": (
            statistics_delta_sketch
        ),

        "delta_raw": (
            statistics_delta_raw
        ),

        "branch_alignment_csv": (
            alignment_csv
        ),

        "branch_alignment_json": (
            alignment_json
        ),

        "branch_alignment_heatmap": (
            alignment_heatmap
        ),
    }

    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4, ensure_ascii=False)

    print("=" * 80)
    print(f"Top-1 Accuracy: {top1_acc:.6f}")
    print(f"Top-5 Accuracy: {top5_acc:.6f}")
    print(f"N test        : {len(all_labels)}")
    print(f"Num classes   : {num_classes}")
    print(f"Save dir      : {save_dir}")
    print("=" * 80)

    print("Saved files:")
    print(f"  Confusion matrix counts     : {confusion_png}")
    print(f"  Confusion matrix normalized : {confusion_norm_png}")
    print(f"  Confusion matrix csv        : {confusion_csv}")
    print(f"  Top-5 predictions csv       : {top5_csv}")
    print(f"  Wrong predictions csv       : {wrong_csv}")
    print(f"  Per-class accuracy csv      : {per_class_csv}")
    print(f"  Summary json                : {summary_json}")
    print("\n" + "=" * 80)
    print("BRANCH-LEVEL 2x2 ALIGNMENT MATRIX")
    print("=" * 80)

    print(
        "                    "
        "Sketch Image    Raw Image"
    )

    print(
        "Sketch EEG       "
        f"{alignment_matrix[0, 0]:.6f}       "
        f"{alignment_matrix[0, 1]:.6f}"
    )

    print(
        "Raw EEG          "
        f"{alignment_matrix[1, 0]:.6f}       "
        f"{alignment_matrix[1, 1]:.6f}"
    )

    print("-" * 80)

    print(
        "Sketch specialization margin:"
    )

    print(
        f"  Delta_sketch = "
        f"{statistics_delta_sketch['mean']:.6f}"
        f" "
        f"[95% CI: "
        f"{statistics_delta_sketch['ci_lower']:.6f}, "
        f"{statistics_delta_sketch['ci_upper']:.6f}]"
    )

    print(
        "Raw specialization margin:"
    )

    print(
        f"  Delta_raw = "
        f"{statistics_delta_raw['mean']:.6f}"
        f" "
        f"[95% CI: "
        f"{statistics_delta_raw['ci_lower']:.6f}, "
        f"{statistics_delta_raw['ci_upper']:.6f}]"
    )

    print(
        "Sketch condition passed:",
        statistics_delta_sketch[
            "ci_lower"
        ] > 0.0,
    )

    print(
        "Raw condition passed:",
        statistics_delta_raw[
            "ci_lower"
        ] > 0.0,
    )

    print(
        "Image sketch/raw cosine:",
        f"{statistics_image_view['mean']:.6f}",
    )

    print(
        f"Per-sample CSV: {alignment_csv}"
    )

    print(
        f"Summary JSON: {alignment_json}"
    )

    print(
        f"Heatmap: {alignment_heatmap}"
    )

    print("=" * 80)

if __name__ == "__main__":
    main()