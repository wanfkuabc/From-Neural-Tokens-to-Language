#!/usr/bin/env python
# -*- coding: utf-8 -*-

import argparse
import csv
import importlib
import json
import os
import sys
from pathlib import Path

import torch


def find_model_module(channelnet_dir: Path):
    """
    自动在 channelnet 目录下寻找包含 ChannelDualViewNetModel 的 .py 文件。
    例如找到 /home/.../channelnet/model.py 后，返回 channelnet.model。
    """
    for py_file in channelnet_dir.glob("*.py"):
        if py_file.name.startswith("__"):
            continue
        text = py_file.read_text(encoding="utf-8", errors="ignore")
        if "class ChannelDualViewNetModel" in text:
            return f"channelnet.{py_file.stem}", py_file
    raise FileNotFoundError(
        f"Cannot find class ChannelDualViewNetModel in {channelnet_dir}"
    )


def shape_str(x):
    if torch.is_tensor(x):
        return str(list(x.shape))
    if isinstance(x, dict):
        return "{" + ", ".join([f"{k}: {shape_str(v)}" for k, v in x.items()]) + "}"
    if isinstance(x, (tuple, list)):
        return "[" + ", ".join([shape_str(v) for v in x]) + "]"
    return str(type(x))


def count_params(obj):
    if isinstance(obj, torch.nn.Parameter):
        total = obj.numel()
        trainable = obj.numel() if obj.requires_grad else 0
        return total, trainable

    total = sum(p.numel() for p in obj.parameters())
    trainable = sum(p.numel() for p in obj.parameters() if p.requires_grad)
    return total, trainable


def count_active_params(obj, active_ids):
    if isinstance(obj, torch.nn.Parameter):
        return obj.numel() if id(obj) in active_ids else 0

    active = 0
    for p in obj.parameters():
        if id(p) in active_ids:
            active += p.numel()
    return active


def register_hooks(model):
    """
    记录关键模块的输入输出 shape。
    """
    shape_records = {}
    hooks = []

    modules = {}

    if hasattr(model, "encoder"):
        modules["P_enc / FeaturesExtractor"] = model.encoder
        if hasattr(model.encoder, "temporal_block"):
            modules["TemporalBlock"] = model.encoder.temporal_block
        if hasattr(model.encoder, "spatial_block"):
            modules["SpatialBlock"] = model.encoder.spatial_block
        if hasattr(model.encoder, "res_blocks"):
            modules["ResidualBlocks"] = model.encoder.res_blocks
        if hasattr(model.encoder, "final_conv"):
            modules["FinalConv"] = model.encoder.final_conv

    for name in [
        "token_pool",
        "token_proj",
        "token_ln",
        "sketch_pool",
        "raw_pool",
        "sketch_proj",
        "raw_proj",
        "fuse_proj",
        "classifier",
    ]:
        if hasattr(model, name):
            modules[name] = getattr(model, name)

    def make_hook(name):
        def hook(module, inputs, output):
            in_shape = shape_str(inputs[0]) if len(inputs) > 0 else ""
            out_shape = shape_str(output)
            shape_records[name] = {
                "input": in_shape,
                "output": out_shape,
            }
        return hook

    for name, module in modules.items():
        if isinstance(module, torch.nn.Module):
            hooks.append(module.register_forward_hook(make_hook(name)))

    return hooks, shape_records


def get_active_param_ids(model, dummy_x):
    """
    跑一次 forward + backward，判断哪些参数真正参与了当前 forward 路径。
    fuse_proj 在你的 forward 里没有用，所以它不会出现在 active params 里面。
    """
    model.zero_grad(set_to_none=True)
    output = model(dummy_x)

    loss = None

    def add_tensor(t):
        nonlocal loss
        v = t.float().sum()
        loss = v if loss is None else loss + v

    if torch.is_tensor(output):
        add_tensor(output)
    elif isinstance(output, dict):
        for v in output.values():
            if torch.is_tensor(v):
                add_tensor(v)
    elif isinstance(output, (tuple, list)):
        for v in output:
            if torch.is_tensor(v):
                add_tensor(v)

    if loss is None:
        raise RuntimeError("No tensor output found. Cannot run backward.")

    loss.backward()

    active_ids = set()
    active_names = []

    for name, p in model.named_parameters():
        if p.grad is not None:
            active_ids.add(id(p))
            active_names.append(name)

    return active_ids, active_names, output


def add_row(rows, name, obj, shape_records, active_ids, note=""):
    total, trainable = count_params(obj)
    active = count_active_params(obj, active_ids)

    rows.append({
        "Module": name,
        "Input shape": shape_records.get(name, {}).get("input", ""),
        "Output shape": shape_records.get(name, {}).get("output", ""),
        "Total params": total,
        "Trainable params": trainable,
        "Active forward params": active,
        "Note": note,
    })


def latex_escape(s):
    s = str(s)
    repl = {
        "\\": r"\textbackslash{}",
        "_": r"\_",
        "%": r"\%",
        "&": r"\&",
        "#": r"\#",
        "{": r"\{",
        "}": r"\}",
        "$": r"\$",
    }
    for k, v in repl.items():
        s = s.replace(k, v)
    return s


def save_csv(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def save_latex(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8") as f:
        f.write(r"""\begin{table*}[t]
	\centering
	\caption{
		Architecture and parameter statistics of ChannelDualViewNetModel.
		``Active forward params'' denotes parameters that receive gradients in a dummy forward and backward pass, excluding modules defined in the model but not used in the final forward path.
	}
	\label{tab:appendix_channel_dual_view_params}
	\renewcommand{\arraystretch}{1.12}
	\setlength{\tabcolsep}{3.0pt}
	\scriptsize
	\resizebox{\textwidth}{!}{
		\begin{tabular}{l l l r r r l}
			\toprule
			Module & Input shape & Output shape & Total params & Trainable params & Active forward params & Note \\
			\midrule
""")

        for row in rows:
            f.write(
                f"\t\t\t{latex_escape(row['Module'])} & "
                f"{latex_escape(row['Input shape'])} & "
                f"{latex_escape(row['Output shape'])} & "
                f"{int(row['Total params']):,} & "
                f"{int(row['Trainable params']):,} & "
                f"{int(row['Active forward params']):,} & "
                f"{latex_escape(row['Note'])} \\\\\n"
            )

        f.write(r"""			\bottomrule
		\end{tabular}
	}
\end{table*}
""")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--project_root",
        type=str,
        default="/home/swj/lyy/Thought2Text-main",
        help="你的项目根目录"
    )
    parser.add_argument(
        "--channelnet_dir",
        type=str,
        default="/home/swj/lyy/Thought2Text-main/channelnet",
        help="channelnet 目录，里面应该有 config.py、layers.py 和模型文件"
    )
    parser.add_argument(
        "--config_json",
        type=str,
        default=None,
        help="如果有保存好的 config.json，可以传这个；没有就使用 EEGModelConfig 默认值"
    )
    parser.add_argument(
        "--checkpoint_dir",
        type=str,
        default=None,
        help="如果想从 checkpoint 目录读取 config.json，可以传这个目录"
    )
    parser.add_argument(
        "--load_pretrained",
        action="store_true",
        help="是否从 checkpoint_dir 加载权重。仅统计参数量不需要打开"
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=2
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        choices=["cpu", "cuda"]
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default="appendix_model_stats"
    )

    args = parser.parse_args()

    project_root = Path(args.project_root).resolve()
    channelnet_dir = Path(args.channelnet_dir).resolve()

    if not project_root.exists():
        raise FileNotFoundError(f"project_root not found: {project_root}")
    if not channelnet_dir.exists():
        raise FileNotFoundError(f"channelnet_dir not found: {channelnet_dir}")

    # 让 Python 能 import channelnet.xxx
    sys.path.insert(0, str(project_root))

    model_module_name, model_file = find_model_module(channelnet_dir)
    print(f"[Found model file] {model_file}")
    print(f"[Import model module] {model_module_name}")

    config_module = importlib.import_module("channelnet.config")
    model_module = importlib.import_module(model_module_name)

    EEGModelConfig = getattr(config_module, "EEGModelConfig")
    ChannelDualViewNetModel = getattr(model_module, "ChannelDualViewNetModel")

    # 读取配置
    if args.checkpoint_dir is not None:
        ckpt_dir = Path(args.checkpoint_dir)
        cfg_path = ckpt_dir / "config.json"
        if cfg_path.exists():
            print(f"[Config] load from checkpoint config: {cfg_path}")
            config = EEGModelConfig.from_pretrained(str(ckpt_dir))
        else:
            print("[Config] checkpoint_dir has no config.json, use default EEGModelConfig")
            config = EEGModelConfig()
    elif args.config_json is not None:
        cfg_path = Path(args.config_json)
        print(f"[Config] load from json: {cfg_path}")
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg_dict = json.load(f)
        config = EEGModelConfig(**cfg_dict)
    else:
        print("[Config] use default EEGModelConfig()")
        config = EEGModelConfig()

    print("\n[Config values]")
    for k in [
        "in_channels",
        "input_height",
        "input_width",
        "temp_channels",
        "out_channels",
        "num_temp_layers",
        "num_spatial_layers",
        "num_residual_blocks",
        "embedding_size",
        "num_classes",
        "num_tokens",
        "temporal_kernel",
        "temporal_stride",
        "spatial_stride",
        "down_kernel",
        "down_stride",
        "temporal_dilation_list",
        "lambda_sketch",
        "lambda_raw",
        "lambda_div",
        "lambda_var",
    ]:
        if hasattr(config, k):
            print(f"  {k}: {getattr(config, k)}")

    # 构建模型
    if args.load_pretrained:
        if args.checkpoint_dir is None:
            raise ValueError("--load_pretrained requires --checkpoint_dir")
        print(f"[Model] load pretrained from {args.checkpoint_dir}")
        model = ChannelDualViewNetModel.from_pretrained(args.checkpoint_dir, config=config)
    else:
        print("[Model] initialize ChannelDualViewNetModel from config")
        model = ChannelDualViewNetModel(config)

    device = torch.device(args.device)
    model.to(device)
    model.train()

    B = args.batch_size
    C_in = int(config.in_channels)
    H = int(config.input_height)
    W = int(config.input_width)

    dummy_x = torch.zeros(B, C_in, H, W, device=device)
    print(f"\n[Dummy input shape] {list(dummy_x.shape)}")

    hooks, shape_records = register_hooks(model)
    active_ids, active_names, output = get_active_param_ids(model, dummy_x)

    for h in hooks:
        h.remove()

    rows = []

    if hasattr(model, "encoder"):
        add_row(
            rows,
            "P_enc / FeaturesExtractor",
            model.encoder,
            shape_records,
            active_ids,
            "TemporalBlock + SpatialBlock + ResBlocks + FinalConv"
        )
        if hasattr(model.encoder, "temporal_block"):
            add_row(
                rows,
                "TemporalBlock",
                model.encoder.temporal_block,
                shape_records,
                active_ids,
                "Temporal convolution block"
            )
        if hasattr(model.encoder, "spatial_block"):
            add_row(
                rows,
                "SpatialBlock",
                model.encoder.spatial_block,
                shape_records,
                active_ids,
                "Spatial channel block"
            )
        if hasattr(model.encoder, "res_blocks"):
            add_row(
                rows,
                "ResidualBlocks",
                model.encoder.res_blocks,
                shape_records,
                active_ids,
                "Residual convolutional blocks"
            )
        if hasattr(model.encoder, "final_conv"):
            add_row(
                rows,
                "FinalConv",
                model.encoder.final_conv,
                shape_records,
                active_ids,
                "Final convolution of EEG encoder"
            )

    add_row(rows, "token_pool", model.token_pool, shape_records, active_ids, "AdaptiveAvgPool2d((1,K)); no trainable parameter")
    add_row(rows, "token_proj", model.token_proj, shape_records, active_ids, "Linear from encoder channels to token dimension D")
    add_row(rows, "token_pos", model.token_pos, shape_records, active_ids, "Learnable position embedding [1,K,D]")
    add_row(rows, "token_ln", model.token_ln, shape_records, active_ids, "LayerNorm over token dimension D")

    add_row(rows, "sketch_pool", model.sketch_pool, shape_records, active_ids, "Attention pooling over first K/2 EEG tokens")
    add_row(rows, "raw_pool", model.raw_pool, shape_records, active_ids, "Attention pooling over second K/2 EEG tokens")
    add_row(rows, "sketch_proj", model.sketch_proj, shape_records, active_ids, "Projection aligned with sketch image semantics")
    add_row(rows, "raw_proj", model.raw_proj, shape_records, active_ids, "Projection aligned with raw image semantics")

    if hasattr(model, "fuse_proj"):
        add_row(
            rows,
            "fuse_proj",
            model.fuse_proj,
            shape_records,
            active_ids,
            "Defined in model but inactive because forward uses g_raw + g_sketch"
        )

    add_row(rows, "classifier", model.classifier, shape_records, active_ids, "Classification head")

    total, trainable = count_params(model)
    active = count_active_params(model, active_ids)
    rows.append({
        "Module": "Total model",
        "Input shape": "",
        "Output shape": "",
        "Total params": total,
        "Trainable params": trainable,
        "Active forward params": active,
        "Note": "Total includes all defined parameters; active excludes inactive forward path parameters",
    })

    print("\n[Model output shapes]")
    print(shape_str(output))

    print("\n[Parameter table]")
    print("-" * 130)
    print(f"{'Module':<32} {'Total':>15} {'Trainable':>15} {'Active':>15}  Note")
    print("-" * 130)
    for r in rows:
        print(
            f"{r['Module']:<32} "
            f"{int(r['Total params']):>15,} "
            f"{int(r['Trainable params']):>15,} "
            f"{int(r['Active forward params']):>15,}  "
            f"{r['Note']}"
        )
    print("-" * 130)

    print("\n[Active parameter names]")
    for name in active_names:
        print("  " + name)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_path = out_dir / "channel_dual_view_params.csv"
    tex_path = out_dir / "channel_dual_view_params_table.tex"
    shape_path = out_dir / "channel_dual_view_shapes.txt"

    save_csv(rows, csv_path)
    save_latex(rows, tex_path)

    with open(shape_path, "w", encoding="utf-8") as f:
        f.write("[Model output shapes]\n")
        f.write(shape_str(output))
        f.write("\n\n[Forward module shapes]\n")
        for name, rec in shape_records.items():
            f.write(f"\n{name}\n")
            f.write(f"  input : {rec['input']}\n")
            f.write(f"  output: {rec['output']}\n")

    print("\n[Saved files]")
    print(f"  CSV   : {csv_path}")
    print(f"  LaTeX : {tex_path}")
    print(f"  Shapes: {shape_path}")


if __name__ == "__main__":
    main()