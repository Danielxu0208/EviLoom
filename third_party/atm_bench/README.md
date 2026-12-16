# ATM-Bench code used by EviLoom

This directory is installed as the Python package `atm_bench`. It contains code from
[ATM-Bench](https://github.com/JingbiaoMei/ATM-Bench), released under the MIT License (see
[LICENSE](LICENSE)). Each file states its origin and any changes in its header.

| Package | Used by | ATM-Bench source |
| --- | --- | --- |
| `atm_bench.records` | `eviloom build-records` (item records for images and videos) | `memqa/mem_processor/{image,video}/`, `memqa/utils/copy_gps_info.py`, `memqa/global_config.py` (subset) |
| `atm_bench.evaluation` | `eviloom evaluate` (number EM, list Jaccard, LLM judge) | `memqa/utils/evaluator/` |

Smaller pieces adapted from ATM-Bench's Oracle answerer live in the EviLoom package and say so in
their comments: the evidence layout in `eviloom/answering.py`, the Answerer user prompts in
`eviloom/prompts.py`, and the frame sampler in `eviloom/media.py`.
