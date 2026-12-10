#!/usr/bin/env bash
set -euo pipefail

# Stage 1: Dual-View EEG Semantic Token Encoder Training
PYTHON=${PYTHON:-python}
EEG_DATASET=${EEG_DATASET:-dataset/block/eeg_55_95_std.pth}
IMAGE_DIR=${IMAGE_DIR:-dataset/images/}
SPLIT_ALL=${SPLIT_ALL:-dataset/block/block_splits_by_image_all.pth}
SPLIT_SINGLE_DIR=${SPLIT_SINGLE_DIR:-dataset/block/subject_local_splits}
CLIP_MODEL=${CLIP_MODEL:-openai/clip-vit-base-patch32}
OUT_ROOT=${OUT_ROOT:-outputs_stage1}

MODE=${1:-all}

if [ "${MODE}" = "all" ]; then
    SPLIT_NUM=${2:-0}
    OUT_DIR="${OUT_ROOT}/stage1_all_subjects_split${SPLIT_NUM}"
    ${PYTHON} train_stage1.py \
        --eeg_dataset "${EEG_DATASET}" \
        --splits_path "${SPLIT_ALL}" \
        --split_num "${SPLIT_NUM}" \
        --subject 0 \
        --clip_model "${CLIP_MODEL}" \
        --image_dir "${IMAGE_DIR}" \
        --output "${OUT_DIR}"

elif [ "${MODE}" = "single" ]; then
    SUBJECT_ID=${2:-1}
    SPLIT_FILE="${SPLIT_SINGLE_DIR}/block_splits_subject${SUBJECT_ID}_single_local.pth"
    OUT_DIR="${OUT_ROOT}/stage1_subject_${SUBJECT_ID}"
    ${PYTHON} train_stage1.py \
        --eeg_dataset "${EEG_DATASET}" \
        --splits_path "${SPLIT_FILE}" \
        --split_num 0 \
        --subject "${SUBJECT_ID}" \
        --clip_model "${CLIP_MODEL}" \
        --image_dir "${IMAGE_DIR}" \
        --output "${OUT_DIR}"

elif [ "${MODE}" = "loop" ]; then
    for SUBJECT_ID in 1 2 3 4 5 6; do
        SPLIT_FILE="${SPLIT_SINGLE_DIR}/block_splits_subject${SUBJECT_ID}_single_local.pth"
        OUT_DIR="${OUT_ROOT}/stage1_subject_${SUBJECT_ID}"
        ${PYTHON} train_stage1.py \
            --eeg_dataset "${EEG_DATASET}" \
            --splits_path "${SPLIT_FILE}" \
            --split_num 0 \
            --subject "${SUBJECT_ID}" \
            --clip_model "${CLIP_MODEL}" \
            --image_dir "${IMAGE_DIR}" \
            --output "${OUT_DIR}"
    done
else
    echo "Usage: bash scripts/run_stage1.sh [all [split_num] | single <subject_id> | loop]"
    exit 1
fi
