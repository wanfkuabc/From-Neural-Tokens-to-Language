"""Evaluate generated EEG-to-text CSV predictions (ROUGE-1/2/L, BLEU-1/4, METEOR, optional BERTScore).

Matches the exact text cleaning and metric computation in
eval/metrics_based_evaluation_notebook.ipynb.
"""

import argparse
import re

import numpy as np
import pandas as pd
from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu
from nltk.translate.meteor_score import single_meteor_score
from rouge import Rouge


def clean_text(text: str) -> str:
    regex = r"[^a-zA-Z0-9.,!?;:'\"()\[\]{}\-\s]"
    cleaned = re.sub(regex, "", str(text))
    lines = re.split(r"(?<=[.!?]) +", cleaned)
    seen = set()
    unique_lines = []
    for line in lines:
        line = re.sub(r"\s+", " ", line).strip()
        if line and line not in seen:
            seen.add(line)
            unique_lines.append(line)
    return " ".join(unique_lines[:1])


def cleanup_pred_captions(predicted_captions):
    predicted_captions = predicted_captions.fillna("")
    clean_captions = []
    for caption in predicted_captions:
        cleaned = "No response."
        if str(caption).strip():
            c = clean_text(caption)
            if c.strip():
                cleaned = c
        if len(cleaned) <= 1 or not re.search(r"[a-zA-Z0-9]", cleaned):
            cleaned = "No response"
        clean_captions.append(cleaned)
    return clean_captions


def compute_bleu(references, candidates, weights=(0.25, 0.25, 0.25, 0.25)):
    ref_tok = [[str(r).split()] for r in references]
    cand_tok = [str(c).split() for c in candidates]
    sf = SmoothingFunction().method4
    scores = [
        corpus_bleu([r], [c], smoothing_function=sf, weights=weights)
        for r, c in zip(ref_tok, cand_tok)
    ]
    return float(np.mean(scores)), float(np.std(scores))


def compute_rouge(references, candidates):
    rouge = Rouge()
    scores = [rouge.get_scores(c, r, avg=True) for r, c in zip(references, candidates)]
    r1 = [s["rouge-1"]["f"] for s in scores]
    r2 = [s["rouge-2"]["f"] for s in scores]
    rl = [s["rouge-l"]["f"] for s in scores]
    return (
        (float(np.mean(r1)), float(np.std(r1))),
        (float(np.mean(r2)), float(np.std(r2))),
        (float(np.mean(rl)), float(np.std(rl))),
    )


def compute_meteor(references, candidates):
    scores = []
    for r, c in zip(references, candidates):
        r_tok = str(r).strip().split()
        c_tok = str(c).replace("<s>", "").replace("</s>", "").strip().split()
        scores.append(single_meteor_score(r_tok, c_tok))
    return float(np.mean(scores)), float(np.std(scores))


def evaluate_csv(csv_path: str, with_bertscore: bool = False):
    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    refs = df["Expected Caption"].fillna("No response").astype(str).tolist()
    cands = cleanup_pred_captions(df["Generated Caption"])

    acc = None
    if "Expected object" in df.columns and "Predicted object" in df.columns:
        acc = (
            df["Expected object"].astype(str).str.strip()
            == df["Predicted object"].astype(str).str.strip()
        ).mean() * 100.0

    (r1, r1_sd), (r2, r2_sd), (rl, rl_sd) = compute_rouge(refs, cands)
    b1, b1_sd = compute_bleu(refs, cands, weights=(1, 0, 0, 0))
    b4, b4_sd = compute_bleu(refs, cands, weights=(0.25, 0.25, 0.25, 0.25))
    meteor, meteor_sd = compute_meteor(refs, cands)

    res = {
        "file": csv_path,
        "N": len(df),
        "Acc(%)": round(acc, 2) if acc is not None else None,
        "R-1": round(r1 * 100, 2),
        "R-2": round(r2 * 100, 2),
        "R-L": round(rl * 100, 2),
        "B-1": round(b1 * 100, 2),
        "B-4": round(b4 * 100, 2),
        "METEOR": round(meteor * 100, 2),
    }

    if with_bertscore:
        import bert_score

        _, _, f1 = bert_score.score(cands, refs, lang="en", verbose=False)
        res["BERTScore"] = round(f1.mean().item(), 4)

    return res


def main():
    parser = argparse.ArgumentParser(description="Evaluate EEG-to-text prediction CSV files.")
    parser.add_argument("csv_paths", nargs="+", help="One or more prediction CSV files.")
    parser.add_argument("--bertscore", action="store_true", help="Also compute BERTScore F1 (slower, uses GPU).")
    args = parser.parse_args()

    for path in args.csv_paths:
        res = evaluate_csv(path, with_bertscore=args.bertscore)
        parts = [f"{k}={v}" for k, v in res.items() if k != "file" and v is not None]
        print(f"{path}\n  " + " | ".join(parts))


if __name__ == "__main__":
    main()
