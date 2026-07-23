# Face Verification Pipeline

A face-verification pipeline using pretrained ArcFace embeddings, evaluated on the LFW (Labeled Faces in the Wild) pairs dataset.

## Overview
This project builds a pipeline to determine whether two face images belong to the same person, using pretrained deep embedding models rather than training from scratch. The focus is on building the verification pipeline, running inference at scale, and rigorously evaluating performance.

## Approach
1. Load LFW pairs dataset (via scikit-learn) — 2,200 labeled pairs (same/different person)
2. Sample 150 pairs for evaluation
3. Generate face embeddings using the pretrained **ArcFace** model (via DeepFace)
4. Verify face pairs using the pretrained ArcFace model through DeepFace and compare the resulting embeddings using DeepFace's verification pipeline.
5. Evaluate against ground-truth labels

## Results (150 sampled pairs)
| Metric | Score |
|---|---|
| Accuracy | 96.00% |
| Precision | 100.00% |
| Recall | 92.59% |
| F1 Score | 96.15% |

Confusion Matrix:[[69 0]
[ 6 75]]
Zero false positives — every predicted match was correct. All errors were false negatives (missed matches).

## Tech Stack
Python, DeepFace (ArcFace), NumPy, Pandas, scikit-learn

## Files
- `download_data.py` — downloads and saves LFW pairs dataset
- `run_verification.py` — runs face verification on sampled pairs
- `evaluate_results.py` — computes accuracy, precision, recall, F1
- `results/verification_results.csv` — raw predictions
- `results/summary.txt` — evaluation summary