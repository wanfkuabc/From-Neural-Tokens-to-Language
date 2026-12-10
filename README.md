# From Neural Tokens to Language: Dual-View EEG Semantic Bridging for Brain-to-Text Generation

<div align="center">
  <a href="https://arxiv.org/abs/2611.24197">
    <img src="https://img.shields.io/badge/arXiv-2611.24197-b31b1b.svg" alt="arXiv:2611.24197">
  </a>
  <p>
    <strong>YaoYang Liu<sup>1</sup>, Jun Dai<sup>1</sup>, ZhuoShi Tang<sup>1</sup>, Weijun Sun<sup>1,†</sup>, Xiaozhao Fang<sup>1</sup>, and Jie Wen<sup>2</sup></strong>
  </p>
  <p>
    <sup>1</sup> School of Automation, Guangdong University of Technology, Guangzhou 510006, China<br>
    <sup>2</sup> School of Computer Science and Technology, Harbin Institute of Technology, Shenzhen 518055, China
  </p>
</div>

## Framework Overview

![Framework Overview](figs/overviewarct.jpg)

Overview of the proposed two-stage EEG-to-text framework. 

## Abstract
	Visually evoked EEG-to-text generation aims to produce natural-language descriptions from neural responses elicited by visual stimuli. Existing approaches typically compress EEG signals into a single global representation and directly project it into the hidden space of a large language model (LLM), which may limit the preservation of complementary visual semantics under noisy and subject-dependent EEG signals. We propose a dual-view semantic token bridging framework that exploits raw images and sketch images as complementary visual supervision to learn raw-oriented and sketch-oriented EEG semantic token streams. To interface these structured neural representations with an LLM, we introduce a branch-specific semantic query bridge that aggregates each token stream into compact semantic slots and converts them into LLM-compatible soft prompts. A progressive adaptation strategy further transitions the learned visual-semantic interface from image-supported training to image-free EEG-conditioned generation. Experiments demonstrate strong subject-wise EEG classification performance and competitive EEG-to-text generation across multiple LLM backbones. Ablation, branch-level representation, and EEG–label disentanglement analyses further show that the two EEG streams learn complementary view-oriented representations and that EEG-derived prompts provide sample-specific information beyond category labels.

## Repository Structure

``` text
neural2token/
├── args.py                      # CLI arguments for Stage 1, Stage 2, and inference
├── config.py                    # Composite EEG-LLM PretrainedConfig
├── constants.py                 # 40-class ImageNet-EEG label mappings
├── loss.py                      # MSE alignment and contrastive losses
├── datautils.py                 # Stage-1 dual-view (raw + sketch) dataset and splitter
├── datautils_txt.py             # Stage-2 fine-tuning and inference datasets
├── channelnet/
│   ├── config.py                # EEGModelConfig (K=8 tokens, D=512)
│   ├── layers.py                # Temporal, spatial, and residual EEG blocks
│   ├── model.py                 # ChannelDualViewNetModel (Stage-1 encoder)
│   └── alt_stage1_model.py      # EEGNet / ATCNet / EEGConformer / ShallowConvNet wrappers
├── model_txt_source.py          # EEGModelForCausalLM + ResidualTextToLLMBridge
├── train_stage1.py              # Stage 1: dual-view EEG semantic-token encoder training
├── train_stage2.py              # Stage 2: three-phase adaptation and inference
├── inference_stage2.py          # Standalone Stage-2 EEG-to-text inference
├── scripts/
│   ├── generate_sketches.py      # Offline Gaussian blur + Canny sketch generation
│   ├── make_subject_splits.py    # Subject-wise local split builder
│   ├── run_stage1.sh             # Stage-1 launcher (all / single / loop)
│   └── run_stage2.sh             # Stage-2 training launcher
├── analysis/
│   ├── check_split.py                       # Verify zero image leakage across splits
│   ├── inspect_channel_dualview_params.py   # Stage-1 parameter breakdown (Table 13)
│   ├── test_eeg_classifier_vis.py           # Confusion matrix, t-SNE, similarity matrices
│   ├── analyze_attribute_specialization_v2.py # Branch-level view specialization (Tables 14–16)
│   └── eval_stage1_neuro_mask.py             # Stage-1 temporal masking analysis (Table 5)
└── eval/
    ├── metrics_based_evaluation_notebook.ipynb # ROUGE, BLEU, METEOR, BERTScore
    └── GPT4_evaluation_of_EEG_results.ipynb   # GPT-4o fluency and adequacy evaluation
```

## 1. Environment Setup

Install the required dependencies:

``` bash
pip install -r requirements.txt
```

## 2. Dataset Preparation

Place the ImageNet-EEG dataset (following Thought2Text) under
`dataset/`:

``` text
dataset/
├── block/
│   ├── eeg_55_95_std.pth
│   └── block_splits_by_image_all.pth
└── images/
    └── <synset_id>/
        ├── <image_name>.JPEG
        ├── <image_name>_sketch.JPEG
        └── <image_name>_caption.txt
```

If the sketch images have not been generated, create them offline:

``` bash
python scripts/generate_sketches.py --image_dir dataset/images/
```

## 3. Stage 1: Dual-View EEG Semantic Token Encoder

Train `ChannelDualViewNetModel` using classification cross-entropy,
dual-view CLIP MSE alignment, token diversity regularization (`0.05`),
and token variance regularization (`0.05`):

``` bash
python train_stage1.py \
    --eeg_dataset dataset/block/eeg_55_95_std.pth \
    --splits_path dataset/block/block_splits_by_image_all.pth \
    --image_dir dataset/images/ \
    --clip_model openai/clip-vit-base-patch32 \
    --output outputs_stage1/stage1_all_subjects_split0
```

Alternatively, use the Stage-1 launcher. It supports `all`,
`single <id>`, and `loop` modes:

``` bash
bash scripts/run_stage1.sh all 0
```

## 4. Stage 2: Three-Phase EEG-to-LLM Fine-Tuning

Stage 2 runs the following phases in sequence:

-   **Stage 2-A --- Image Warm-Up:** initializes the visual-to-language
    interface using CLIP raw/sketch embeddings. The projectors and image
    type tokens are trained with caption cross-entropy
    (`lambda_single = 0.25`).
-   **Stage 2-B --- Cross-Modal Adaptation:** pairs EEG Raw with Image
    Sketch and EEG Sketch with Image Raw. Projectors and type tokens are
    trained with cross-view caption loss and an image-anchor loss
    (`lambda_anchor = 0.1`).
-   **Stage 2-C --- EEG-Conditioned Text Generation:** removes image
    inputs and trains the semantic queries, branch projectors, residual
    bridges, and EEG type tokens. The objective combines caption
    generation, auxiliary semantic alignment, and diversity
    regularization (`lambda_text_align = 0.5`, `lambda_div = 0.05`,
    `beta_con = 0.5`, `tau = 0.07`).

Example training command:

``` bash
python train_stage2.py \
    --eeg_dataset dataset/block/eeg_55_95_std.pth \
    --splits_path dataset/block/block_splits_by_image_all.pth \
    --eeg_encoder_path outputs_stage1/stage1_all_subjects_split0 \
    --clip_model openai/clip-vit-base-patch32 \
    --image_dir dataset/images/ \
    --llm_backbone_name_or_path mistralai/Mistral-7B-Instruct-v0.3 \
    --output outputs_stage2/mistral7b_dualview \
    --load_in_8bit \
    --bf16
```

### Resume Stage 2-C from a Stage 2-B checkpoint

To resume Stage 2-C only from a saved Stage 2-B checkpoint:

``` bash
python train_stage2.py ... \
    --only_stage_c \
    --resume_stage_b_ckpt outputs_stage2/mistral7b_dualview/stage_b_ckpt
```

## 5. Standalone Inference

Run EEG-to-text inference using a trained Stage-2 model:

``` bash
python inference_stage2.py \
    --model_path outputs_stage2/mistral7b_dualview \
    --llm_backbone_name_or_path mistralai/Mistral-7B-Instruct-v0.3 \
    --eeg_dataset dataset/block/eeg_55_95_std.pth \
    --splits_path dataset/block/block_splits_by_image_all.pth \
    --image_dir dataset/images/ \
    --dest outputs_stage2/mistral7b_dualview/test_predictions.csv \
    --load_in_8bit
```

The output is written to `test_predictions.csv` at the destination
specified by `--dest`.

## 6. Evaluation

1.  **Automatic NLG metrics:** run
    `eval/metrics_based_evaluation_notebook.ipynb` on
    `test_predictions.csv` to calculate ROUGE, BLEU, METEOR, and
    BERTScore.

2.  **GPT-4o fluency and adequacy:** set the API key and run
    `eval/GPT4_evaluation_of_EEG_results.ipynb`:

    ``` bash
    export OPENAI_API_KEY="YOUR_API_KEY"
    ```

## Citation

If you use this work, please cite the arXiv preprint:

``` bibtex
@misc{liu2026neural,
  title         = {From Neural Tokens to Language: Dual-View EEG Semantic Bridging for Brain-to-Text Generation},
  author        = {Liu, YaoYang and Dai, Jun and Tang, ZhuoShi and Sun, Weijun and Fang, Xiaozhao and Wen, Jie},
  year          = {2026},
  eprint        = {2611.24197},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2611.24197}
}
```
