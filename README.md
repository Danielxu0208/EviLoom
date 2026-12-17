<div align="center">

# EviLoom: Query-Time Evidence Weaving from Multimodal Memory

Dannong Xu, Xinjiang Wang, Jinglu Wang, Zongyu Guo, Yan Lu

[Paper](https://arxiv.org/abs/2612.26268) ·
[Method](#method) ·
[Installation](#installation) ·
[Reproducing ATM-Bench results](#reproducing-results-on-atm-bench) ·
[Your own memory](#running-eviloom-on-your-own-memory) ·
[Citation](#citation)

</div>

<p align="center">
  <img src="assets/teaser.png" width="100%" alt="EviLoom teaser">
</p>

**Figure 1. EviLoom decides which records to combine and which details to examine only after the
query is known.** (a) Methods that prepare memory in advance fix links and descriptions offline.
Following valid links brings irrelevant records into the answer context, and the descriptions omit
the dishes, so the reader cannot answer. (b) EviLoom keeps searchable records and the source media
without precomputed links. Once the query arrives, it cites the reservation email and the
restaurant photo, adds the dish photos taken minutes later in the same city, and gives the reader a
bounded evidence set together with its source media.

## Overview

Years of personal photos, videos and e-mails hold answers to questions that no single item
contains. Answering them requires combining records, such as a reservation e-mail that dates the
dinner and the photos taken there, and examining visual details that an offline description may
omit, such as which dish a photo shows. Approaches that link records or summarize them in advance
must make both decisions before any question is known.

EviLoom defers them to query time. Offline, it only converts every item into a searchable text
record, indexes the records and the source pixels, and keeps the source media. When a question
arrives:

- **Which records to combine** is decided by a Router that retrieves over several rounds and cites
  the items its reasoning depends on (the *referenced items*), by local evidence completion around
  the referenced images, and by a Consolidator that fits the evidence into a fixed budget.
- **Which details to examine** is decided by the Answerer, which reads the source media of the
  bounded evidence set.

## Method

<p align="center">
  <img src="assets/framework_overview.png" width="100%" alt="Overview of EviLoom">
</p>

**Figure 2. Overview of EviLoom.** The offline stage is on the left, and everything to its right
runs only after the question is known. Solid red squares trace referenced items from the Router to
the evidence set. Dashed red boxes mark items added by local evidence completion, and orange arrows
show where source media enter the pipeline.

1. **Query-agnostic memory.** A vision-language model writes a record (caption, OCR text, tags,
   time and place) for every image and video; e-mails keep their summary and body. Aggregate cards
   state values that span many items, such as the total spending at a merchant. Records and cards
   are embedded into a text index, and the source images into a visual index.
2. **Query-guided retrieval.** In each round, the Router reads new candidates ranked by text
   similarity fused with a gated visual channel, with a soft bonus for items inside the question's
   time window and city. It updates its evidence and gaps, cites the items it relies on, and
   retrieves again with a new query, reflects, or stops.
3. **Local evidence completion.** Around every referenced image (an *anchor image*), EviLoom adds
   the closest images taken in the same city within a short time window. The step reads neither the
   question nor any description and makes no model call.
4. **Bounded evidence consolidation.** The first referenced items enter the evidence set directly;
   the Consolidator selects the rest from the candidates' text records, guided by the question, the
   Router's query sequence and its evidence notes.
5. **Answering from source media.** The Answerer receives every evidence item's record together
   with its pixels (images, or uniformly sampled video frames), plus e-mails and cards as text.

## Installation

```bash
git clone https://github.com/Danielxu0208/EviLoom.git && cd EviLoom
python -m venv .venv && source .venv/bin/activate
pip install -e ".[records]"        # add ".[azure]" for Azure OpenAI with Entra ID
```

EviLoom needs Python 3.9 or newer and `ffmpeg` / `ffprobe` on `PATH`. Building item records and
serving the visual embedding model require GPUs (see [Model services](#model-services)).

### Model services

| Service | Role in EviLoom | Default endpoint |
| --- | --- | --- |
| OpenAI API (or Azure OpenAI) | Router, Consolidator, Answerer, temporal anchors, text embeddings | `OPENAI_API_KEY` |
| vLLM, Qwen3-VL-8B-Instruct-FP8 | item records for the Answerer and their OCR repair, memory cards | `http://127.0.0.1:8000` |
| Qwen3-VL-Embedding-8B | visual index and visual query embeddings | `http://127.0.0.1:8005` |

```bash
export OPENAI_API_KEY=...

vllm serve Qwen/Qwen3-VL-8B-Instruct-FP8 --port 8000 \
  --served-model-name Qwen/Qwen3-VL-8B-Instruct-FP8 Qwen3-VL-8B-Instruct-FP8 \
  --limit-mm-per-prompt '{"image": 8}'

pip install -e ".[visual-server]"
python tools/serve_visual_embedding.py --model Qwen/Qwen3-VL-Embedding-8B \
  --served-name Qwen3-VL-Embedding-8B --port 8005 --expected-dim 4096 \
  --allowed-image-root data/raw_memory --allowed-image-root "${TMPDIR:-/tmp}"
```

The embedding server must be able to read the source images and the temporary video frames written
by `eviloom build-visual-index`. To use Azure OpenAI, set `provider: azure`, `azure_endpoint`, and
either `api_key_env` or `use_entra_id: true` for each client in
[`configs/eviloom.yaml`](configs/eviloom.yaml).

## Reproducing results on ATM-Bench

We evaluate EviLoom on [ATM-Bench](https://github.com/JingbiaoMei/ATM-Bench), a benchmark of
1,013 questions over about four years of personal photos, videos and e-mails. Download it
into `./data`:

```bash
huggingface-cli download Jingbiao/ATM-Bench --repo-type dataset --local-dir . \
  --include "data/atm-bench/*" "data/processed_memory/*" "data/raw_memory/**"
```

Then run the pipeline (`bash scripts/run_atm_bench.sh` runs every step in order):

```bash
# Query-agnostic memory, built once without the questions
eviloom build-records answer      # Qwen3-VL-8B records shown to the Answerer, then OCR repair
eviloom build-cards               # aggregate memory cards (trips, spending, places, persona)
eviloom build-index               # text index over records and cards
eviloom build-visual-index        # visual index over images and video first frames

# Temporal scope of every question (anchor named by an LLM, window taken from the corpus)
eviloom build-scopes

# Query-time evidence assembly, answering and scoring
eviloom retrieve                  # Router -> local evidence completion -> Consolidator
eviloom answer                    # Answerer
eviloom evaluate                  # ATM-Bench evaluator (number EM, list Jaccard, LLM judge)
```

ATM-Bench already provides the Qwen3-VL-2B records that EviLoom uses for indexing, routing and
consolidation (`data/processed_memory/`). `build-records answer` generates the Qwen3-VL-8B records,
re-reads OCR text that ran into repetition loops at higher sampling temperatures, and empties
"no visible text" replies. `build-cards` writes trip cards and extracts transactions from e-mails
with the local VLM, then derives spending, place, venue and persona cards deterministically;
extraction progress is saved, so rerunning it retries only failed e-mails. `retrieve` and `answer`
save every finished question; if some questions fail, the command lists them and `--resume`
retries only those. `--limit N` runs `build-scopes` and `retrieve` on the first N questions for a
quick trial.

Results are written under `runs/atmbench/`:

```text
records/qwen3vl8b/{image,video}/                    generated records; batch_results_ocrclean.json is shown to the Answerer
cards/                                               memory cards (cards/sources/ holds the per-type inputs)
index/text/, index/visual/                           embeddings and manifests
temporal_scopes.json                                 temporal scope per question
retrieval/evidence.json                              evidence set (item IDs) per question
retrieval/trace.jsonl                                Router rounds, referenced and completed items, token usage
answers/predictions.jsonl                            answers and token usage
eval/atm_gpt-5-mini_summary.json                     scores by question type
```

## Running EviLoom on your own memory

Point the `data` section of the config at your files. EviLoom reads:

| Input | Format |
| --- | --- |
| Images and videos | Source files; the file name without extension is the item ID |
| Item records | JSON lists of `{"image_path" or "video_path", "timestamp", "city", "location_name", "short_caption", "caption", "ocr_text", "tags"}`, generated with `eviloom build-records retrieval` and `eviloom build-records answer` |
| E-mails | JSON list of `{"id", "timestamp", "short_summary", "detail"}`; IDs start with `email` |
| Questions | JSON list of `{"id", "question"}`; add `answer` and `qtype` (`number`, `list_recall` or `open_end`) to score with `eviloom evaluate` |

Image timestamps must be local times in the form `YYYY-MM-DD HH:MM:SS` and every image needs a
city, because local evidence completion relies on both. `build-records retrieval` writes
`<dir>/batch_results.json`, so point `data.retrieval_records` at files with that name;
`build-records answer` writes its raw output next to `data.answer_records` and the repaired records
to that path.

## Configuration

Every setting is in [`configs/eviloom.yaml`](configs/eviloom.yaml). All commands accept
`--config FILE` and repeated `--set key.path=value`, for example
`eviloom retrieve --set retrieval.max_workers=16`; unknown keys are rejected.

| Component | Setting | Default |
| --- | --- | --- |
| Item records | retrieval / Answerer records | Qwen3-VL-2B-Instruct / Qwen3-VL-8B-Instruct-FP8 |
| Indexes | text / visual embeddings | `text-embedding-3-large` (3072-d) / Qwen3-VL-Embedding-8B (4096-d) |
| Router | model, reasoning effort | `gpt-5.6-luna`, medium |
| | rounds, new candidates per round | 3, 20 |
| Retrieval | visual gate, visual items per round, RRF weight, RRF k | 0.30, 5, 0.75, 60 |
| | in-window / in-city bonus | 0.05 / 0.03 |
| Temporal scoping | anchor model, seed items, cluster gap | `gpt-5.5` (low), 40, 3 days |
| Local evidence completion | time window, per anchor, per question | 15 min, 3, 6 |
| Consolidator | model, reasoning effort | `gpt-5.6-luna`, medium |
| | evidence budget K, referenced items kept | 40, floor(K/3) = 13 |
| Answerer | model, reasoning effort, output budget | `gpt-5.6-sol`, xhigh, 18,000 tokens |
| | image long edge, frames per video / question, images per question | 256 px, 8 / 32, 48 |
| Evaluation | judge | `gpt-5-mini` |

## Repository structure

```text
eviloom/
  memory/              query-agnostic memory: item records, aggregate cards, text and visual indexes
  retrieval/           query-guided retrieval: Router, hybrid retriever, rank fusion, temporal scoping
  completion.py        local evidence completion
  consolidation.py     bounded evidence consolidation
  answering.py         answering from source media
  prompts.py           all language-model prompts
  pipeline.py, cli.py  per-question orchestration, checkpoints and the `eviloom` command
  config.py, llm.py    configuration and OpenAI / Azure OpenAI clients
configs/eviloom.yaml   default configuration
scripts/               end-to-end run on ATM-Bench
tools/                 Qwen3-VL-Embedding server
third_party/atm_bench/ record generators and evaluator from ATM-Bench
tests/                 offline tests (no API calls)
```

Run the tests with `pip install -e ".[dev]" && pytest`.

## Citation

```bibtex
@misc{xu2026eviloomquerytimeevidenceweaving,
      title={EviLoom: Query-Time Evidence Weaving from Multimodal Memory}, 
      author={Dannong Xu and Xinjiang Wang and Jinglu Wang and Zongyu Guo and Yan Lu},
      year={2026},
      eprint={2612.26268},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2612.26268}, 
}
```

## Acknowledgements

We thank the authors of [ATM-Bench](https://github.com/JingbiaoMei/ATM-Bench) for the benchmark,
the item-record generators and the evaluator, which we include in `third_party/atm_bench/` under
their MIT License. The Router's evidence-and-gaps loop follows MemR<sup>3</sup>. Item records and
visual embeddings use the Qwen3-VL family of models.

## License

EviLoom is released under the [MIT License](LICENSE). Code in `third_party/atm_bench/` keeps
[its own license](third_party/atm_bench/LICENSE).
