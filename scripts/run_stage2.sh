#!/usr/bin/env bash
set -euo pipefail

# Stage 2: Three-Phase EEG-to-LLM Fine-Tuning (Stage A -> Stage B -> Stage C + Test Inference)
PYTHON=${PYTHON:-python}
EEG_DATASET=${EEG_DATASET:-dataset/block/eeg_55_95_std.pth}
SPLITS_PATH=${SPLITS_PATH:-dataset/block/block_splits_by_image_all.pth}
IMAGE_DIR=${IMAGE_DIR:-dataset/images/}
EEG_ENCODER_PATH=${EEG_ENCODER_PATH:-outputs_stage1/stage1_all_subjects_split0}
CLIP_MODEL=${CLIP_MODEL:-openai/clip-vit-base-patch32}
LLM_BACKBONE=${LLM_BACKBONE:-mistralai/Mistral-7B-Instruct-v0.3}
OUTPUT_DIR=${OUTPUT_DIR:-outputs_stage2/mistral7b_dualview}
SUBJECT=${SUBJECT:-0}
SPLIT_NUM=${SPLIT_NUM:-0}

${PYTHON} train_stage2.py \
    --eeg_dataset "${EEG_DATASET}" \
    --splits_path "${SPLITS_PATH}" \
    --split_num "${SPLIT_NUM}" \
    --subject "${SUBJECT}" \
    --eeg_encoder_path "${EEG_ENCODER_PATH}" \
    --clip_model "${CLIP_MODEL}" \
    --image_dir "${IMAGE_DIR}" \
    --llm_backbone_name_or_path "${LLM_BACKBONE}" \
    --output "${OUTPUT_DIR}" \
    --load_in_8bit \
    --bf16
