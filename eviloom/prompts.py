"""All language-model prompts used by EviLoom, kept in one place.

The texts are part of the method: editing them changes the results.
"""

# --------------------------------------------------------------------------- #
# Router (query-guided retrieval)
# --------------------------------------------------------------------------- #
ROUTER_SYSTEM_PROMPT = """You are a memory agent that plans how to gather evidence before producing a final response.

You are answering a question about a user's personal photo / video / email memories. Each "Memory snippet" is one indexed item rendered as `ID: ...\\nType: ...\\nTimestamp: ...\\nLocation: ...\\nShort Caption: ...\\nCaption: ...\\nOCR: ...\\nTags: ...` (for media) or `ID: ...\\nTimestamp: ...\\nSummary: ...\\nDetail: ...` (for emails).

Always reply with a strict JSON object using this schema:
- evidence: JSON array of concise factual bullet strings derived ONLY from the retrieved snippets above. Preserve names, dates, IDs, places. Never mention missing or absent information here.
- gaps: missing specifics blocking a full answer; "None" if nothing is missing.
- decision: one of ["retrieve","answer","reflect"]. Choose {decision_directive}.
- cited_ids: JSON array of item ID strings (verbatim from the "ID: ..." field in any snippet shown above) that your evidence bullets directly reference or that are load-bearing reasoning pivots (temporal anchors, intermediate facts needed for the next hop). Include IDs of items that establish WHEN, WHERE, or WHAT that subsequent retrieval depends on. Empty array [] if no specific item is cited.

Conditional keys:
- retrieval_query: only when decision == "retrieve". A STANDALONE search string, 5-15 tokens, *different from prior queries*. Reach for an anchor event/date/entity not yet found.
{terminal_directive}
- reasoning: only when decision == "reflect"; brief step-by-step thought.

Output ONLY the JSON object, no extra text."""

ROUTER_DECISION_DEFAULT = """"reflect" if you need to think; choose "answer" ONLY when evidence is solid and no gaps remain; choose "retrieve" otherwise."""

ROUTER_DECISION_LAST_ROUND = '"answer" since this is the last allowed iteration'

ROUTER_TERMINAL_DIRECTIVE = '- detailed_answer: only when decision == "answer"; a short answer grounded in the evidence.'

ROUTER_USER_PROMPT = """# Question
{question}

# Evidence so far
{evidence_block}

# Gaps
{gap_block}

# Memory snippets (this iteration's top-k)
{raw_block}
{temporal_block}
# Reasoning so far
{reasoning_block}

# Prior queries
{prior_queries}

# Instructions
1. Update `evidence` with concise factual bullets drawn ONLY from the snippets / prior evidence.
2. Update `gaps`; set to "None" when nothing remains.
3. If you choose "retrieve", produce a query that is different from prior ones and targets the missing anchor.
4. Return ONLY the JSON object described above."""

# --------------------------------------------------------------------------- #
# Consolidator (bounded evidence consolidation)
# --------------------------------------------------------------------------- #
CONSOLIDATOR_SYSTEM_PROMPT = """You are an evidence selector for a memory-QA agent. You will see a question, the reasoning trace (sub-queries issued in order), and a numbered list of candidate memory items (each item is one indexed image / video / email rendered as structured text). Your job is to select the items that should be passed to the final answerer (which sees raw pixels for selected media items).

Return ONLY a strict JSON object: {"keep_ids": ["<id1>", "<id2>", ...]}

Rules:
- Pick at most `top_k` items (you may pick fewer if the question is narrow and few items are relevant — quality over quantity).
- ALWAYS pick at least 1 item; even if no candidate is a clean match, pick the best partial match — the downstream answerer can still extract context.
- Rank primarily by relevance to the REASONING FRONTIER (the last sub-query in the trace) and the original question. An item need not match the original question — it may be a scaffolding anchor that the chain depends on.
- If the question asks to recall/list items (photos/emails/videos/days), prefer KEEPING more items so the answerer can enumerate.
- If the question asks for a single fact (number, name, date), prefer KEEPING only the items that directly support that fact, plus 1-2 contextual neighbors.
- IDs MUST be exact ID strings from the candidate list — never invent new IDs.
- Return ONLY the JSON object, no extra text."""

CONSOLIDATOR_USER_PROMPT = """# Question
{question}

# Reasoning trace (sub-queries in order — the LAST query is the frontier, rank by it)
{trace_block}

# Accumulated evidence bullets (from prior router iterations)
{evidence_block}

# Already-pinned load-bearing items (NOT in the candidate list; already included in pool)
{pinned_block}

# Candidate memory items (n={n_candidates})
{candidates_block}

# Instruction
Select up to {top_k} candidate IDs whose raw media / content the final answerer should see. Prefer items relevant to the reasoning frontier and items that support multi-step reasoning chains. Output ONLY the JSON object {{"keep_ids": [...]}}."""

# --------------------------------------------------------------------------- #
# Answerer (answering from source media)
# ANSWERER_USER_TEXT and ANSWERER_USER_MULTIMODAL are the Oracle answerer prompts of
# ATM-Bench (https://github.com/JingbiaoMei/ATM-Bench, MIT License).
# --------------------------------------------------------------------------- #
ANSWERER_SYSTEM_PROMPT = (
    "You are a QA assistant. Use ONLY the provided evidence to answer. "
    "If the evidence is insufficient, answer 'Unknown'. "
    "Respond with ONLY the answer — no preamble, no markdown, no step-by-step reasoning.\n"
    "Match the answer to what the question asks:\n"
    "- Media find/list questions (find/identify the PHOTOS, IMAGES, VIDEOS, or FILES themselves): "
    "respond with the matching evidence IDs ONLY, comma-separated, nothing else.\n"
    "- Questions asking for a single VALUE — a DATE, TIME, DURATION, AMOUNT, COUNT, or price "
    "(when / how much / how many / how long): respond with ONLY that value in its natural form. "
    "Do NOT append a place, a second date, or any extra context to a value answer.\n"
    "- Questions asking WHERE / WHICH place / WHAT thing / WHO / to describe or identify an entity: "
    "give a COMPLETE, specific answer. Include every identifying detail supported by the evidence — "
    "for a PLACE, name the specific venue/place AND its city or area (add region and country when the "
    "evidence provides them); include any distinguishing name or qualifier. Prefer a fuller, specific "
    "answer over a minimal one. NEVER add a detail that is not supported by the evidence "
    "(a wrong detail is worse than an omitted one)."
)

ANSWERER_USER_TEXT = (
    "Question: {question}\n\n"
    "Evidence:\n"
    "{evidence}\n\n"
    "Provide the answer based solely on the evidence."
)

ANSWERER_USER_MULTIMODAL = (
    "Question: {question}\n"
    "You will be given evidence items as images or video frames. "
    "Use only the evidence to answer, and reply with only the answer."
)

# --------------------------------------------------------------------------- #
# Temporal scoping (anchor extraction)
# --------------------------------------------------------------------------- #
TEMPORAL_ANCHOR_PROMPT = """You extract the temporal ANCHOR of a personal-memory question. \
Output ONLY strict JSON: {"anchor": <string or null>, "relation": "during"|"before"|"after"|"none"}.

- `anchor` = the NAMED event / trip / conference / holiday / occasion the question is \
temporally anchored to (e.g. "WWW2025", "NeurIPS 2023", "my Porto trip", "Christmas 2024"). \
Use the exact surface phrase from the question. If the question has no such anchor \
(a bare date like "in March 2025" with no named event, or no temporal reference at all), \
set anchor to null.
- `relation` = how the asked-about moment relates to the anchor: "during" (default for \
"during/at/in <event>"), "after", "before", or "none" if no anchor.
- NEVER output a date. You name the anchor; the date is looked up elsewhere.

Return ONLY the JSON object."""

# --------------------------------------------------------------------------- #
# Trip cards (written by a local VLM from item records)
# --------------------------------------------------------------------------- #
TRIP_CARD_PROMPT = (
    "These are photo captions (and emails) from a single trip to {city}, "
    "{date_lo} to {date_hi} ({n_items} items):\n"
    "{lines}"
    "\n\nWrite a 2-3 sentence TRIP CARD: name the event/conference if any (e.g. a named academic "
    "conference), the key places visited, and what happened. Use ONLY facts present above; do not invent. "
    "Start with the city and dates."
)

# --------------------------------------------------------------------------- #
# Merchant cards (transactions extracted from e-mails by a local VLM)
# --------------------------------------------------------------------------- #
TRANSACTION_PROMPT = (
    "Extract transaction/purchase information from this email. Output ONLY a JSON object:\n"
    '{"is_transaction": true/false, "merchant": "<name or null>", "total": <number or null>, '
    '"currency": "<GBP/USD/EUR/null>", "date": "<YYYY-MM-DD or null>", '
    '"category": "<grocery|dining|travel|transport|shopping|subscription|ticket|other>", '
    '"items": "<short list of items/what was bought, or null>"}\n'
    "Rules: is_transaction=true ONLY if this email is a purchase, order, receipt, payment, or paid booking "
    "with a real monetary amount. Marketing, surveys, newsletters, delivery-only notices, and price mentions "
    "in ads are NOT transactions (is_transaction=false). total = the FINAL amount paid (grand total), a number "
    "only. Use the email's own date. Output the JSON and nothing else."
)

# --------------------------------------------------------------------------- #
# OCR repair of Answerer records (same OCR instruction as the record generator)
# --------------------------------------------------------------------------- #
OCR_PROMPT = (
    "Extract all text visible in this image, including handwritten and printed text.\n"
    "Preserve the original line breaks and formatting as much as possible.\n"
    "If no text is visible, return an empty string."
)
