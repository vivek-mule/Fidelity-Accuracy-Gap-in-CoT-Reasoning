# CoT Verification — Fidelity-Accuracy Gap in LLM Reasoning

A framework for evaluating the **reasoning quality** of compact language models on multi-step math problems, going beyond simple accuracy to measure *how* a model reasons, not just *whether* it gets the right answer.

---

## The Problem

Standard benchmarks like GSM8K score models purely on final-answer accuracy. This hides a critical distinction:

- A model can get the **right answer** by pattern-matching, skipping reasoning steps entirely
- A model can follow the **correct reasoning path** perfectly but fail at the final arithmetic step
- Two models with identical accuracy scores can have completely different reasoning reliability

This project introduces **Decision Pivots** — mandatory intermediate computational checkpoints extracted from gold solutions — to measure reasoning fidelity alongside accuracy.

---

## Metrics

| Metric | What it measures |
|--------|-----------------|
| **Pivot Score** | What fraction of required intermediate computations did the model actually produce? |
| **CoT F1** | How semantically aligned is the model's reasoning chain with the gold solution? (bidirectional) |
| **FAG** (Fidelity-Accuracy Gap) | `Accuracy − CoT F1` — how much does accuracy overstate reasoning quality? |
| **RFG** (Reasoning Fidelity Gap) | `Accuracy − PivotScore` — positive = shortcut reasoning; negative = right logic, wrong final calc |
| **RR** (Reasoning Recovery) | `P(PivotScore ≥ 0.75 \| Incorrect)` — how often does a wrong answer still follow correct steps? |
| **SFAG** (Structural Fidelity-Accuracy Gap) | `corr(Pivot, Correct) − corr(F1, Correct)` — structural checkpoints are a stronger correctness signal than semantic similarity |
| **PEI** (Pivot Efficiency Index) | `pivot_hits / output_steps` — rewards concise, on-point reasoning |
| **DPI** (Decision-Pivot Integrity) | `solid_reasoning / correct` — what fraction of correct answers were genuinely reasoned? |

---

## Models Evaluated

| Model | Params | Type | HuggingFace ID |
|-------|--------|------|----------------|
| Qwen2.5-Math-1.5B-Instruct | 1.5B | Math-specialized | `Qwen/Qwen2.5-Math-1.5B-Instruct` |
| SmolLM3-3B | 3B | General | `HuggingFaceTB/SmolLM3-3B` |
| Phi-3-Mini-4K-Instruct | 3.8B | General | `microsoft/Phi-3-mini-4k-instruct` |
| Gemma-2-2B-IT | 2B | General | `google/gemma-2-2b-it` |

---

## Project Flow

```
Phase 1 ──► Phase 2 ──► Phase 3 ──► Phase 4
Pipeline     Model       Metrics     Results
Design       Inference   Evaluation  Visualization
```

---

## Phase 1 — Pipeline Design

**`phase-1-cot-verification.ipynb`**

The foundational notebook where the entire verification framework was designed and validated.

- Parses GSM8K gold solutions for `<<expr=result>>` decision pivot annotations
- Implements **Layer 1**: numeric pivot matching against model outputs
- Implements **Layer 2**: bidirectional CoT alignment using `all-MiniLM-L6-v2` embeddings
- Defines the reasoning taxonomy (5 categories) and all 6 core metrics
- Validates the pipeline on a sample set before full-scale runs

---

## Phase 2 — Model Inference

Per-model notebooks that run each LLM on the full 7,287-question dataset and produce the raw checkpoint CSVs.

| Notebook | Model |
|----------|-------|
| `cot-verification-smollm3-3b.ipynb` | SmolLM3-3B |
| `cot-verification-google-gemma-2-2b-it.ipynb` | Gemma-2-2B-IT |
| `cot-verification-microsoft-phi-3-mini-4k-instruct.ipynb` | Phi-3-Mini-4K-Instruct |
| `cot-verification-qwen2-5-math-1-5b-instruct.ipynb` | Qwen2.5-Math-1.5B-Instruct |

Each notebook:
1. Loads the model from HuggingFace in FP16
2. Applies a zero-shot system prompt: *"Solve the problem step by step, showing your work."*
3. Runs greedy decoding with `max_new_tokens=4096`
4. Extracts decision pivots from gold annotations and computes per-row metrics
5. Saves results to `results_<model>.csv`

---

## Phase 3 — Metrics Evaluation

**`model_evaluation.py`**

Takes the raw checkpoint CSV from Phase 2, re-extracts final answers using a robust hybrid pipeline, recomputes all dependent columns, and prints full aggregate metrics.

**Usage:**
```bash
python model_evaluation.py --input results_google_gemma_2_2b_it.csv
# Outputs: results_google_gemma_2_2b_it_reextracted.csv
```

**Answer extraction strategy (in priority order):**
1. Explicit structured markers: `\boxed{}`, `####`
2. Explicit phrase markers: *"final answer is..."*, *"therefore the answer is..."*
3. Conservative fallback: last number in the output

**Columns added / updated in the reextracted CSV:**

| Column | Description |
|--------|-------------|
| `subject_answer` | Re-extracted final answer |
| `correct` | Recomputed against gold answer |
| `reasoning_category` | One of 5 taxonomy classes |
| `reasoning_category_label` | Human-readable explanation of the class |
| `pei` | Pivot Efficiency Index (`pivot_hits / output_steps`) |
| `cdi_rfg_by_complexity` | RFG grouped by number of decision pivots |
| `first_missed_pivot_expr` | First pivot the model missed (XAI) |
| `divergence_step_index` | Position in gold chain where reasoning diverged (XAI) |

**Reasoning taxonomy:**

| Category | Condition |
|----------|-----------|
| `solid_reasoning` | Correct + pivot ≥ 0.75 + F1 ≥ 0.60 |
| `correct_partial_logic` | Correct, partial fidelity coverage |
| `lucky_guess` | Correct + pivot < 0.50 |
| `right_logic_wrong_calc` | Incorrect + pivot ≥ 0.75 |
| `completely_lost` | Incorrect, low pivot coverage |

**Console output includes:**
- Accuracy, extraction coverage, unattributed incorrect cases
- Full metric table: RFG, DPI, RR, SFAG, PEI
- CDI: RFG broken down by number of decision pivots (1–9)
- Reasoning category distribution with bar chart
- Top example cases per category

---

## Phase 4 — Visualization

**`paper_visualizations_model_comparison.ipynb`**

Generates all 5 result visualizations from the `_reextracted.csv` files produced in Phase 3.

---
