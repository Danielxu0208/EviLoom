#!/usr/bin/env bash
# Run EviLoom on ATM-Bench end to end, from the downloaded data to the scores.
#
# Prerequisites (see README): the ATM-Bench data under ./data, OPENAI_API_KEY (or an Azure
# configuration), a vLLM server for Qwen3-VL-8B-Instruct-FP8 on :8000 and the
# Qwen3-VL-Embedding-8B server on :8005.
#
#   bash scripts/run_atm_bench.sh [path/to/config.yaml]
set -euo pipefail

CONFIG="${1:-configs/eviloom.yaml}"

# Query-agnostic memory (built once, without the questions).
eviloom build-records answer --config "${CONFIG}"   # Qwen3-VL-8B Answerer records, then OCR repair
eviloom build-cards --config "${CONFIG}"            # trip, spending, place and persona cards
eviloom build-index --config "${CONFIG}"            # text index over item records and cards
eviloom build-visual-index --config "${CONFIG}"     # visual index over images and video first frames

# Temporal scopes (one per question).
eviloom build-scopes --config "${CONFIG}"

# Query-time evidence assembly, answering and scoring.
eviloom retrieve --config "${CONFIG}"
eviloom answer --config "${CONFIG}"
eviloom evaluate --config "${CONFIG}"
