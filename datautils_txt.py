import os
import random
import torch
import logging
import tqdm
import torch.nn.functional as F

from PIL import Image
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoProcessor
from constants import label_map, id2label


logger = logging.getLogger(__name__)

from torchvision import transforms
import json
from collections import defaultdict
def build_within_category_permutation(gt_labels, seed=42):
    """
    在 GT category 内部交换 EEG soft prompt。

    保证：
    1. target 和 donor 属于同一个 GT category
    2. donor != target
    3. 固定 seed，可复现
    """
    rng = random.Random(seed)

    groups = defaultdict(list)

    for idx, label in enumerate(gt_labels):
        groups[str(label)].append(idx)

    permutation = list(range(len(gt_labels)))

    for label, indices in groups.items():
        if len(indices) < 2:
            raise RuntimeError(
                f"Category {label} has only {len(indices)} sample(s), "
                "cannot perform within-category shuffle."
            )

        # 先随机排列这个类别内部的样本
        order = indices.copy()
        rng.shuffle(order)

        # 再循环移动一位
        # 从而保证每个 target 都拿到另一个样本的 prompt
        donors = order[1:] + order[:1]

        for target_idx, donor_idx in zip(order, donors):
            permutation[target_idx] = donor_idx

    # sanity check
    changed = 0

    for target_idx, donor_idx in enumerate(permutation):
        assert str(gt_labels[target_idx]) == str(gt_labels[donor_idx])

        if target_idx == donor_idx:
            raise RuntimeError(
                f"Sample {target_idx} was mapped to itself."
            )

        changed += 1

    print(
        f"[Within-category shuffle] "
        f"{changed}/{len(permutation)} samples changed."
    )

    return permutation
class EEGDataset:
    def __init__(self, args, fine_tuning=False):
        self.args = args
        loaded = torch.load(args.eeg_dataset)

        if args.subject != 0:
            self.data = [
                loaded["dataset"][i]
                for i in range(len(loaded["dataset"]))
                if loaded["dataset"][i]["subject"] == args.subject
            ]
        else:
            self.data = loaded["dataset"]

        self.labels = loaded["labels"]
        self.images = loaded["images"]
        self.size = len(self.data)
        self.image_dir = args.image_dir
        self.processor = AutoProcessor.from_pretrained(args.clip_model)
        self.fine_tuning = fine_tuning

    def __len__(self):
        return self.size

    def __getitem__(self, i):
        eeg = self.data[i]["eeg"].float().t()
        eeg = eeg[self.args.time_low:self.args.time_high, :]
        eeg = eeg.t()
        eeg = eeg.view(1, 128, self.args.time_high - self.args.time_low)

        label = self.data[i]["label"]
        image_name = self.images[self.data[i]["image"]]
        cls_folder = image_name.split("_")[0]

        sketch_path = os.path.join(
            self.image_dir, cls_folder, image_name + "_sketch.JPEG"
        )
        raw_path = os.path.join(
            self.image_dir, cls_folder, image_name + ".JPEG"
        )

        sketch_img = Image.open(sketch_path).convert("RGB")
        raw_img = Image.open(raw_path).convert("RGB")

        sketch_proc = self.processor(images=sketch_img, return_tensors="pt", padding=True)
        raw_proc = self.processor(images=raw_img, return_tensors="pt", padding=True)

        image_data = {
            "sketch_pixel_values": sketch_proc["pixel_values"].squeeze(0),
            "raw_pixel_values": raw_proc["pixel_values"].squeeze(0),
        }

        if self.fine_tuning:
            label_string = label_map[cls_folder]
            return image_data, eeg, label_string
        else:
            return image_data, eeg, label

class EEGReconstructionDataset:
    """
    For EEG-guided image reconstruction.

    return:
        pixel_values: raw image normalized to [-1, 1], for VAE
        eeg:          EEG tensor
        caption:      generated caption or ground-truth caption
        label_string
        image_path
        image_name
    """

    def __init__(
        self,
        args,
        caption_cache_path=None,
        resolution=512,
        use_generated_caption=True,
    ):
        self.args = args
        self.resolution = resolution
        self.use_generated_caption = use_generated_caption

        loaded = torch.load(args.eeg_dataset)

        if args.subject != 0:
            self.data = [
                loaded["dataset"][i]
                for i in range(len(loaded["dataset"]))
                if loaded["dataset"][i]["subject"] == args.subject
            ]
        else:
            self.data = loaded["dataset"]

        self.labels = loaded["labels"]
        self.images = loaded["images"]
        self.size = len(self.data)
        self.image_dir = args.image_dir

        self.caption_cache = {}
        if caption_cache_path is not None and caption_cache_path != "" and os.path.exists(caption_cache_path):
            with open(caption_cache_path, "r", encoding="utf-8") as f:
                self.caption_cache = json.load(f)

        self.image_transform = transforms.Compose([
            transforms.Resize((resolution, resolution), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(resolution),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
        ])

    def __len__(self):
        return self.size

    def _read_caption_file(self, caption_path):
        with open(caption_path, "r", encoding="utf-8") as f:
            lines = [x.strip() for x in f.readlines() if x.strip()]

        if len(lines) == 0:
            return "a photo of an object."

        text = lines[0]
        text = text.replace("<s>", "").replace("</s>", "").strip()
        return text

    def __getitem__(self, i):
        eeg = self.data[i]["eeg"].float().t()
        eeg = eeg[self.args.time_low:self.args.time_high, :]
        eeg = eeg.t()
        eeg = eeg.view(1, 128, self.args.time_high - self.args.time_low)

        label = self.data[i]["label"]
        image_name = self.images[self.data[i]["image"]]
        cls_folder = image_name.split("_")[0]

        raw_path = os.path.join(
            self.image_dir,
            cls_folder,
            image_name + ".JPEG",
        )

        caption_path = os.path.join(
            self.image_dir,
            cls_folder,
            image_name + "_caption.txt",
        )

        label_string = label_map[cls_folder]

        gt_caption = self._read_caption_file(caption_path)

        # 优先使用 generated caption cache
        # cache key 同时支持 image_name 和 image_path 两种形式
        caption = gt_caption
        if self.use_generated_caption and len(self.caption_cache) > 0:
            caption = (
                self.caption_cache.get(image_name)
                or self.caption_cache.get(raw_path)
                or self.caption_cache.get(os.path.abspath(raw_path))
                or gt_caption
            )

        image = Image.open(raw_path).convert("RGB")
        pixel_values = self.image_transform(image)

        return {
            "pixel_values": pixel_values,
            "eeg": eeg,
            "caption": caption,
            "gt_caption": gt_caption,
            "label_string": label_string,
            "label": label,
            "image_path": raw_path,
            "image_name": image_name,
        }
class Splitter:

    def __init__(
        self, dataset, split_path, split_num=0, split_name="train", fine_tuning=False
    ):
        # Set EEG dataset
        self.dataset = dataset
        # Load split
        loaded = torch.load(split_path)
        self.split_idx = loaded["splits"][split_num][split_name]
        # Filter data
        self.split_idx = [
            i
            for i in self.split_idx
            if 450 <= self.dataset.data[i]["eeg"].size(1) <= 600
        ]
        # Compute size
        self.size = len(self.split_idx)
        self.fine_tuning = fine_tuning
        print(f"Total examples in the spllit{split_name} {self.size}")

    # Get size
    def __len__(self):
        return self.size

    # Get item
    def __getitem__(self, i):
        # Get sample from dataset
        if self.fine_tuning:
            img_data, eeg, label_string = self.dataset[self.split_idx[i]]
            return img_data, eeg, label_string
        else:
            img_data, eeg, label = self.dataset[self.split_idx[i]]
            return img_data, eeg, label



        

class EEGFineTuningDataset:

    # Constructor
    def __init__(
        self,
        args,
        tokenizer_path=None,
        max_len=512,
        max_caption_len=64,
    ):
        
        self.args = args
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
        self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        self.tokenizer.padding_side = "left"
        self.max_len = max_len
        self.max_caption_len = max_caption_len
        if "gemma" in tokenizer_path.lower():
            self.messages = [
                {"role": "user", "content": f"<image> <label_string> Describe this image in one sentence:"},
            ]
            # Gemmas do not have system role
        else:
            self.messages = [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": f"<image> <label_string> Describe this image in one sentence:"},
            ]
        
        
        # Load EEG signals
        loaded = torch.load(args.eeg_dataset)
        if args.subject != 0:
            self.data = [
                loaded["dataset"][i]
                for i in range(len(loaded["dataset"]))
                if loaded["dataset"][i]["subject"] == args.subject
            ]
        else:
            self.data = loaded["dataset"]
        self.labels = loaded["labels"]
        self.images = loaded["images"]

        # Compute size
        self.size = len(self.data)
        self.image_dir = args.image_dir
        self.id2label = {}

        # Initialize image processor
        self.processor = AutoProcessor.from_pretrained(args.clip_model)

    # Get size
    def __len__(self):
        return self.size

    # Get item
    def __getitem__(self, i):
        # Process EEG
        eeg = self.data[i]["eeg"].float().t()
        eeg = eeg[self.args.time_low : self.args.time_high, :]
        eeg = eeg.t()
        eeg = eeg.view(1, 128, self.args.time_high - self.args.time_low)
        label = self.data[i]["label"]
        # print(label)
        image_name = self.images[self.data[i]["image"]]
        image_path = os.path.join(
            self.image_dir, image_name.split("_")[0], image_name + "_sketch.JPEG"
        )
        label_string = label_map[image_name.split("_")[0]]
        self.id2label[label] = label_string
        caption_path = os.path.join(
            self.image_dir, image_name.split("_")[0], image_name + "_caption.txt"
        )
        with open(caption_path) as f:
            content = f.readlines()[0].strip()
            content = content.replace("<s>", "")
            content = content.replace("</s>", "")
            caption_ids = self.tokenizer(
                content,
                padding="max_length",
                add_special_tokens=False,
                max_length=self.max_caption_len,
                truncation=True,
                return_tensors="pt",
            ).input_ids.squeeze(0)
        message = self.messages+[{"role": "assistant", "content" : content}]
        
        text = self.tokenizer.apply_chat_template(message, tokenize=False, add_generation_prompt=False)
        new_text = text.replace("<label_string>", label_string)
        ps = new_text.split("<image>")
        prefix = ps[0]
        suffix = ps[1]
        #print (suffix)
        input_ids1 = self.tokenizer(
            prefix,
            padding="max_length",
            add_special_tokens=False,
            max_length=self.max_len,
            truncation=True,
            return_tensors="pt",
        ).input_ids
        input_ids2 = self.tokenizer(
            suffix,
            padding="max_length",
            add_special_tokens=False,
            max_length=self.max_len,
            truncation=True,
            return_tensors="pt",
        ).input_ids

        input_ids1 = input_ids1.squeeze(0)
        input_ids2 = input_ids2.squeeze(0)

        image_name = self.images[self.data[i]["image"]]
        cls_folder = image_name.split("_")[0]

        sketch_path = os.path.join(
            self.image_dir, cls_folder, image_name + "_sketch.JPEG"
        )
        raw_path = os.path.join(
            self.image_dir, cls_folder, image_name + ".JPEG"
        )

        sketch_img = Image.open(sketch_path).convert("RGB")
        raw_img = Image.open(raw_path).convert("RGB")

        sketch_proc = self.processor(images=sketch_img, return_tensors="pt", padding=True)
        raw_proc = self.processor(images=raw_img, return_tensors="pt", padding=True)

        img_data = {
            "sketch_pixel_values": sketch_proc["pixel_values"].squeeze(0),
            "raw_pixel_values": raw_proc["pixel_values"].squeeze(0),
        }

        return img_data, eeg, input_ids1, input_ids2, label_string, caption_ids, label


class SplitterFineTuning:

    def __init__(self, dataset, split_path, split_num=0, split_name="train"):
        # f.dataset = dataset
        self.dataset = dataset
        # Load split
        loaded = torch.load(split_path)
        self.split_idx = loaded["splits"][split_num][split_name]
        # Filter data
        self.split_idx = [
            i
            for i in self.split_idx
            if 450 <= self.dataset.data[i]["eeg"].size(1) <= 600
        ]
        # Compute size
        self.size = len(self.split_idx)
        print(f"Total examples in the spllit{split_name} {self.size}")

    # Get size
    def __len__(self):
        return self.size

    # Get item
    def __getitem__(self, i):
        # Get sample from dataset
        img_data, eeg, input_ids1, input_ids2, label_string, caption_ids, label = self.dataset[self.split_idx[i]]
        return img_data, eeg, input_ids1, input_ids2, label_string, caption_ids, label


class Filter:
    # this is to filter datapoints which have valid predicted object labels
    def __init__(self, dataset, eeg_encoder, device = "cpu") -> None:
        dl = DataLoader(dataset=dataset, batch_size=128, shuffle=False)
        self.data = []

        for batch in tqdm.tqdm(dl):
            _, eeg, input_ids1, input_ids2, label_string = batch
            
            eeg = eeg.to(device)
            with torch.no_grad():
                mm_embeds, cls_logits, token_seq = eeg_encoder(eeg)
            obj_labels = F.softmax(cls_logits, dim=1).argmax(dim=1)
            for i, ls in enumerate(label_string):
                mm_embeds_i = mm_embeds[i]
                input_ids1_i = input_ids1[i]
                input_ids2_i = input_ids2[i]
                label_string_predicted_i = id2label[str(obj_labels[i].item())]
                if label_string_predicted_i == ls:
                    self.data.append([mm_embeds_i, input_ids1_i, input_ids2_i])
        self.size = len(self.data)
        print(f"Total filtered examples {self.size}")
    
    def __len__(self):
        return self.size
    
    def __getitem__(self, i):
        # Get sample from dataset
        mm_embeds, input_ids1, input_ids2 = self.data[i]
        return mm_embeds, input_ids1, input_ids2
            

class EEGInferenceDataset:

    # Constructor
    def __init__(self, args):
        self.args = args
        # Load EEG signals
        loaded = torch.load(args.eeg_dataset)
        if args.subject != 0:
            self.data = [
                loaded["dataset"][i]
                for i in range(len(loaded["dataset"]))
                if loaded["dataset"][i]["subject"] == args.subject
            ]
        else:
            self.data = loaded["dataset"]
        self.labels = loaded["labels"]
        self.images = loaded["images"]

        # Compute size
        self.size = len(self.data)
        self.image_dir = args.image_dir

    # Get size
    def __len__(self):
        return self.size

    # Get item
    def __getitem__(self, i):
        # Process EEG
        eeg = self.data[i]["eeg"].float().t()
        eeg = eeg[self.args.time_low : self.args.time_high, :]
        eeg = eeg.t()
        eeg = eeg.view(1, 128, self.args.time_high - self.args.time_low)
        image_name = self.images[self.data[i]["image"]]
        image_path = os.path.join(
            self.image_dir, image_name.split("_")[0], image_name + ".JPEG"
        )

        # label_strings are only returned as references, not used in predictions
        label_string = label_map[image_name.split("_")[0]]

        caption_path = os.path.join(
            self.image_dir, image_name.split("_")[0], image_name + "_caption.txt"
        )
        # captions are only returned as references, not used in predictions
        with open(caption_path) as f:
            caption_raw = f.readlines()[0].strip()

        return eeg, label_string, caption_raw, image_path


class SplitterInference:

    def __init__(self, dataset, split_path, split_num=0, split_name="train"):
        # f.dataset = dataset
        self.dataset = dataset
        # Load split
        loaded = torch.load(split_path)
        self.split_idx = loaded["splits"][split_num][split_name]
        # Filter data
        self.split_idx = [
            i
            for i in self.split_idx
            if 450 <= self.dataset.data[i]["eeg"].size(1) <= 600
        ]
        # Compute size
        self.size = len(self.split_idx)
        print(f"Total examples in the spllit{split_name} {self.size}")

    # Get size
    def __len__(self):
        return self.size

    # Get item
    def __getitem__(self, i):
        # Get sample from dataset
        eeg, label_string, expected_caption, image_path = self.dataset[
            self.split_idx[i]
        ]
        return eeg, label_string, expected_caption, image_path
