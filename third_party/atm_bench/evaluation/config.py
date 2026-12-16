#!/usr/bin/env python3
# Adapted from ATM-Bench (https://github.com/JingbiaoMei/ATM-Bench, MIT License),
# memqa/utils/evaluator/config.py. Changes: a 4000-token judge output budget (gpt-5-mini spends
# part of it on hidden reasoning), no default fallback judge model, values previously imported
# from memqa/global_config.py inlined, and example default paths removed.
"""Configuration for QA evaluator."""

import os

# Values of memqa.global_config.OPENAI_CONFIG / VLLM_TEXT_CONFIG in ATM-Bench.
GLOBAL_OPENAI_CONFIG = {
    "provider": "openai",
    "model": "gpt-4o-mini",
    "api_key": os.environ.get("OPENAI_API_KEY", ""),
    "max_tokens": 1000,
    "temperature": 0.2,
    "timeout": 30,
}
VLLM_TEXT_CONFIG = {
    "provider": "vllm",
    "endpoint": "http://localhost:8000/v1/chat/completions",
    "model": "Qwen/Qwen2.5-7B-Instruct",
    "api_key": os.environ.get("VLLM_API_KEY", ""),
    "max_tokens": 1000,
    "temperature": 0.2,
    "timeout": 60,
}

DEFAULT_OUTPUT_DIR = "eval"
DEFAULT_GROUND_TRUTH = "data/atm-bench/atm-bench.json"
DEFAULT_PREDICTIONS = "predictions.jsonl"

ABSTENTION_PHRASES = [
    "unknown",
    "abstention",
    "no information",
    "not available",
    "no evidence",
    "no evidnece",
    "insufficient information",
]

LLM_JUDGE_PROMPT = (
    "You are an evaluator, and you are given a task to evaluate a model predictions "
    "with a given question. Let's follow the instructions step by step to make a "
    "judgement.  "
    "1. As the first step, you need to check whether the prediction was really "
    "answering the question.  "
    "2. If the model prediction does provide a meaningful answer, judge whether "
    "the model Prediction matches the ground truth answer by reasoning according "
    "to the following steps:  "
    "2.1: Always assume the ground truth is correct.  "
    "2.2: Pay attention to theses special cases:  "
    'a. If the ground truth answer contains numbers, the value of "accuracy" '
    "is true only if numbers in ground truth and numbers in model predictions "
    'match very well; in case of math questions, "accuracy" is true only if '
    "the numbers in model predictions EXACTLY matches the numbers in ground truth;  "
    'b. If the ground truth answer contains time, and/or time range, "accuracy" '
    'is "true" only if if times and time ranges in ground truth and model '
    "predictions match very well.  "
    'c. If the ground truth answer contains a set of objects, "accuracy" is '
    '"true" if the model prediction covers most of the objects in the ground truth; '
    'however, "accuracy" if "false" if the  model prediction has a lot of objects '
    "that are not in the ground truth.  "
    'd. If the ground truth is something similar to "I don\'t know", "accuracy" '
    'is "true" only if the model prediction also implies the similar thing.  '
    "2.3: Even if the prediction statement is reasonable, if it conflicts with or does "
    'not match the ground truth, "accuracy" should be "false".  '
    '2.4. "Accuracy" is true if the ground truth information is covered by the prediction. '
    "The prediction is allowed to provide more information but should not be against "
    "the ground truth. If it is hard to  decide whether the prediction matches ground "
    'truth, "accuracy" should be "false".  '
    "Think step by step following the instructions above, and then make a judgment. "
    'Respond with only a single JSON blob with an "explanation" field that has your '
    'short(less than 100 word) reasoning  steps and an "accuracy" field which is '
    '"true" or "false".  '
    "Question: {{question}}  "
    "Ground truth: {{answer}}  "
    "Prediction: {{prediction}}"
)

EVALUATOR_CONFIG = {
    "output_dir": str(DEFAULT_OUTPUT_DIR),
    "ground_truth_path": str(DEFAULT_GROUND_TRUTH),
    "predictions_path": str(DEFAULT_PREDICTIONS),
    "abstention_phrases": ABSTENTION_PHRASES,
    "llm_judge": {
        **GLOBAL_OPENAI_CONFIG,
        "provider": "openai",
        "model": "gpt-5-mini",
        # No default silent fallback: gpt-4o-mini is not deployed on the Azure judge
        # endpoint (404) and switching to it just wastes retries. Pass an explicit
        # --judge-fallback-model (+ --judge-fallback-base-url/api-key)
        # when a cross-endpoint backup is wanted.
        "fallback_model": "",
        "fallback_after_retries": 3,
        # gpt-5-mini is a REASONING model on the Responses API: hidden reasoning tokens are
        # charged against max_output_tokens. A tight 600 cap gets fully consumed by reasoning
        # on harder judgments -> empty output_text -> spurious retries/failures (marked wrong).
        # 4000 leaves room for reasoning + the short judge JSON. Verdict-preserving: it only
        # rescues judgments that used to truncate to empty; ones that already fit are unchanged.
        "max_tokens": 4000,
    },
    "vllm_text": {
        **VLLM_TEXT_CONFIG,
        "temperature": 0.0,
        "thinking_mode": "disabled",
    },
}

__all__ = [
    "DEFAULT_OUTPUT_DIR",
    "DEFAULT_GROUND_TRUTH",
    "DEFAULT_PREDICTIONS",
    "ABSTENTION_PHRASES",
    "LLM_JUDGE_PROMPT",
    "EVALUATOR_CONFIG",
]
