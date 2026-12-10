import torch

eeg_dataset = "dataset/eeg_55_95_std-002.pth"
splits_path = "dataset/block/block_splits_by_image_all.pth"
split_num = 0

data_obj = torch.load(eeg_dataset, map_location="cpu")
split_obj = torch.load(splits_path, map_location="cpu")

dataset = data_obj["dataset"]
images = data_obj["images"]
splits = split_obj["splits"][split_num]

def valid(i):
    return 450 <= dataset[i]["eeg"].size(1) <= 600

def get_image_ids(split_name):
    idxs = [i for i in splits[split_name] if valid(i)]
    image_ids = [dataset[i]["image"] for i in idxs]
    image_names = [images[dataset[i]["image"]] for i in idxs]
    labels = [dataset[i]["label"] for i in idxs]
    return set(image_ids), set(image_names), set(labels), idxs

train_imgs, train_names, train_labels, train_idxs = get_image_ids("train")
val_imgs, val_names, val_labels, val_idxs = get_image_ids("val")
test_imgs, test_names, test_labels, test_idxs = get_image_ids("test")

print("num train samples:", len(train_idxs))
print("num val samples:", len(val_idxs))
print("num test samples:", len(test_idxs))

print("train-val image overlap:", len(train_imgs & val_imgs))
print("train-test image overlap:", len(train_imgs & test_imgs))
print("val-test image overlap:", len(val_imgs & test_imgs))

print("train labels:", len(train_labels))
print("val labels:", len(val_labels))
print("test labels:", len(test_labels))

assert len(train_imgs & val_imgs) == 0
assert len(train_imgs & test_imgs) == 0
assert len(val_imgs & test_imgs) == 0

print("PASS: image-level split is disjoint across train/val/test.")