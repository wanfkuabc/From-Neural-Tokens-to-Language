import os
import argparse
import random
from collections import defaultdict, Counter
import torch


def to_int(x):
    if isinstance(x, torch.Tensor):
        return int(x.item())
    return int(x)


def split_list(items, train_ratio=0.67, val_ratio=0.167, seed=42):
    """Deterministically shuffle and split a list."""
    items = list(items)
    rng = random.Random(seed)
    rng.shuffle(items)

    n = len(items)
    n_train = int(round(n * train_ratio))
    n_val = int(round(n * val_ratio))

    # make sure not exceeding
    n_train = min(n_train, n)
    n_val = min(n_val, n - n_train)
    n_test = n - n_train - n_val

    train_items = items[:n_train]
    val_items = items[n_train:n_train + n_val]
    test_items = items[n_train + n_val:]

    assert len(train_items) + len(val_items) + len(test_items) == n
    return train_items, val_items, test_items


def build_subject_local_dataset(full_dataset, subject_id):
    """Return samples belonging to one subject, preserving original order."""
    subject_data = [x for x in full_dataset if to_int(x["subject"]) == subject_id]
    return subject_data


def make_single_per_image_split(subject_data, train_ratio=0.67, val_ratio=0.167, seed=42):
    """
    For each unique image in one subject, keep only ONE sample (the first local index),
    then split by image.
    Returns local indices relative to subject_data.
    """
    image_to_first_local_idx = {}
    for local_idx, sample in enumerate(subject_data):
        image_id = to_int(sample["image"])
        if image_id not in image_to_first_local_idx:
            image_to_first_local_idx[image_id] = local_idx

    unique_images = sorted(image_to_first_local_idx.keys())
    train_imgs, val_imgs, test_imgs = split_list(
        unique_images, train_ratio=train_ratio, val_ratio=val_ratio, seed=seed
    )

    train_idx = [image_to_first_local_idx[i] for i in train_imgs]
    val_idx = [image_to_first_local_idx[i] for i in val_imgs]
    test_idx = [image_to_first_local_idx[i] for i in test_imgs]

    return {
        "train": train_idx,
        "val": val_idx,
        "test": test_idx,
    }


def make_all_trials_by_image_split(subject_data, train_ratio=0.67, val_ratio=0.167, seed=42):
    """
    Split by image ID, but keep ALL local samples belonging to the selected images.
    This avoids image leakage across train/val/test while using all trials.
    Returns local indices relative to subject_data.
    """
    image_to_local_indices = defaultdict(list)
    for local_idx, sample in enumerate(subject_data):
        image_id = to_int(sample["image"])
        image_to_local_indices[image_id].append(local_idx)

    unique_images = sorted(image_to_local_indices.keys())
    train_imgs, val_imgs, test_imgs = split_list(
        unique_images, train_ratio=train_ratio, val_ratio=val_ratio, seed=seed
    )

    train_idx = []
    for img in train_imgs:
        train_idx.extend(image_to_local_indices[img])

    val_idx = []
    for img in val_imgs:
        val_idx.extend(image_to_local_indices[img])

    test_idx = []
    for img in test_imgs:
        test_idx.extend(image_to_local_indices[img])

    train_idx = sorted(train_idx)
    val_idx = sorted(val_idx)
    test_idx = sorted(test_idx)

    return {
        "train": train_idx,
        "val": val_idx,
        "test": test_idx,
    }


def summarize_subject(subject_data):
    cnt = Counter(to_int(x["image"]) for x in subject_data)
    return {
        "num_samples": len(subject_data),
        "num_unique_images": len(cnt),
        "min_trials_per_image": min(cnt.values()) if len(cnt) > 0 else 0,
        "max_trials_per_image": max(cnt.values()) if len(cnt) > 0 else 0,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eeg_dataset", type=str, required=True,
                        help="Path to eeg_55_95_std-002.pth or similar")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Directory to save generated split files")
    parser.add_argument("--subjects", type=int, nargs="*", default=[1, 2, 3, 4, 5, 6],
                        help="Subject IDs to generate")
    parser.add_argument("--mode", type=str, default="single_per_image",
                        choices=["single_per_image", "all_trials_by_image"],
                        help="Split mode")
    parser.add_argument("--train_ratio", type=float, default=0.67)
    parser.add_argument("--val_ratio", type=float, default=0.167)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    loaded = torch.load(args.eeg_dataset, map_location="cpu")
    if "dataset" not in loaded:
        raise KeyError(f"'dataset' not in {args.eeg_dataset}. keys={list(loaded.keys())}")

    full_dataset = loaded["dataset"]
    print(f"Loaded dataset: {args.eeg_dataset}")
    print(f"Total full dataset size: {len(full_dataset)}")
    print(f"Mode: {args.mode}")
    print("=" * 100)

    for subject_id in args.subjects:
        subject_data = build_subject_local_dataset(full_dataset, subject_id)
        stats = summarize_subject(subject_data)

        print(f"[subject {subject_id}]")
        print(f"  num_samples         = {stats['num_samples']}")
        print(f"  num_unique_images   = {stats['num_unique_images']}")
        print(f"  min_trials_per_img  = {stats['min_trials_per_image']}")
        print(f"  max_trials_per_img  = {stats['max_trials_per_image']}")

        if args.mode == "single_per_image":
            split_dict = make_single_per_image_split(
                subject_data,
                train_ratio=args.train_ratio,
                val_ratio=args.val_ratio,
                seed=args.seed,
            )
            out_name = f"block_splits_subject{subject_id}_single_local.pth"
        else:
            split_dict = make_all_trials_by_image_split(
                subject_data,
                train_ratio=args.train_ratio,
                val_ratio=args.val_ratio,
                seed=args.seed,
            )
            out_name = f"block_splits_subject{subject_id}_alltrials_local.pth"

        train_n = len(split_dict["train"])
        val_n = len(split_dict["val"])
        test_n = len(split_dict["test"])

        print(f"  train/val/test      = {train_n} / {val_n} / {test_n}")
        print(f"  total in split file = {train_n + val_n + test_n}")

        # 保存格式要兼容你当前 Splitter:
        # loaded["splits"][split_num][split_name]
        save_obj = {
            "splits": [
                {
                    "train": split_dict["train"],
                    "val": split_dict["val"],
                    "test": split_dict["test"],
                }
            ]
        }

        out_path = os.path.join(args.output_dir, out_name)
        torch.save(save_obj, out_path)
        print(f"  saved to            = {out_path}")
        print("-" * 100)

    print("Done.")


if __name__ == "__main__":
    main()