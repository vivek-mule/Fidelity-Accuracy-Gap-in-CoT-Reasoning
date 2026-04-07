"""
model_evaluation.py
─────────────────────────────
Reads a checkpoint CSV, re-extracts subject_answer from subject_cot_full
using a robust extraction pipeline, recomputes all dependent columns,
adds row-level metrics to the CSV, and prints global aggregate metrics to
the console.

Usage:
    python model_evaluation.py --input checkpoint_ModelX.csv
    -> writes checkpoint_ModelX_reextracted.csv
"""

import re
import json
import argparse
from typing import Optional
from decimal import Decimal, InvalidOperation
import pandas as pd
from tqdm import tqdm


# ══════════════════════════════════════════════════════════════════════════════
#  THRESHOLDS
# ══════════════════════════════════════════════════════════════════════════════
HIGH_PIVOT_THRESH = 0.75
LOW_PIVOT_THRESH  = 0.50
HIGH_ALIGN_THRESH = 0.60


# ══════════════════════════════════════════════════════════════════════════════
#  ANSWER EXTRACTION
# ══════════════════════════════════════════════════════════════════════════════

NUMBER_RE = r'-?\d[\d,]*(?:\.\d+)?'


def canonical_number(value) -> Optional[str]:
    """
    Normalize numeric strings to a canonical form for stable comparison.
    Examples: '1,200' -> '1200', '$1.50' -> '1.5', '10.0' -> '10'.
    Returns None if parsing fails.
    """
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None

    s = str(value).strip()
    if not s:
        return None

    s = s.replace(',', '').replace('$', '').strip()
    s = re.sub(r'^[=:\s]+', '', s)
    s = re.sub(r'[.!?\s]+$', '', s)

    if not re.fullmatch(r'-?\d+(?:\.\d+)?', s):
        return None

    try:
        d = Decimal(s)
    except InvalidOperation:
        return None

    if d == d.to_integral_value():
        return str(int(d))

    normalized = format(d.normalize(), 'f').rstrip('0').rstrip('.')
    return normalized if normalized else '0'


def answers_match(pred, gold) -> bool:
    """Compare answers numerically when possible, else fall back to exact text."""
    p = canonical_number(pred)
    g = canonical_number(gold)
    if p is not None and g is not None:
        return p == g

    if pred is None or (isinstance(pred, float) and pd.isna(pred)):
        return False
    return str(pred).strip() == str(gold).strip()


def extract_explicit_final_answer(text: str) -> Optional[str]:
    """
    Extract only explicit final markers.
    Used for exact extraction-vs-reasoning attribution.
    """
    if not isinstance(text, str) or not text.strip():
        return None

    clean = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL).strip()
    if not clean:
        clean = text

    matches = []

    for m in re.finditer(r'\\boxed\{\s*(' + NUMBER_RE + r')\s*\}', clean):
        val = canonical_number(m.group(1))
        if val is not None:
            matches.append((m.end(), val))

    for m in re.finditer(r'####\s*(' + NUMBER_RE + r')', clean):
        val = canonical_number(m.group(1))
        if val is not None:
            matches.append((m.end(), val))

    for m in re.finditer(
        r'(?:final\s+answer|final\s+result|therefore\s+the\s+answer\s+is|thus\s+the\s+answer\s+is|so\s+the\s+answer\s+is)\s*[:=]?\s*\$?\s*('
        + NUMBER_RE + r')\b',
        clean,
        re.IGNORECASE,
    ):
        val = canonical_number(m.group(1))
        if val is not None:
            matches.append((m.end(), val))

    if not matches:
        return None

    return max(matches, key=lambda x: x[0])[1]


def _collect_candidates(clean: str):
    """Collect high-confidence answer candidates with text position."""
    candidates = []

    def add(pattern: str, score: int, flags: int = 0):
        for m in re.finditer(pattern, clean, flags):
            val = canonical_number(m.group(1))
            if val is not None:
                candidates.append((score, m.end(), val))

    # High-confidence structured markers.
    add(r'\\boxed\{\s*(' + NUMBER_RE + r')\s*\}', 100)
    add(r'####\s*(' + NUMBER_RE + r')', 100)

    # High-confidence final-answer phrasing.
    add(
        r'(?:final\s+answer|final\s+result|therefore\s+the\s+answer\s+is|thus\s+the\s+answer\s+is|so\s+the\s+answer\s+is)\s*[:=]?\s*\$?\s*('
        + NUMBER_RE + r')\b',
        100,
        re.IGNORECASE,
    )

    return candidates

def extract_answer(text: str) -> Optional[str]:
    """
    Model-agnostic extractor for GSM8K-style responses.
    Uses explicit final markers first, then a proven numeric fallback.
    """
    if not isinstance(text, str) or not text.strip():
        return None

    # Remove hidden scratchpad spans.
    clean = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL).strip()
    if not clean:
        clean = text

    candidates = _collect_candidates(clean)
    if candidates:
        # Select highest confidence, then latest occurrence.
        best = max(candidates, key=lambda x: (x[0], x[1]))
        return best[2]

    # Baseline fallback for free-form outputs.
    nums = re.findall(r'\b(\d{1,8})\b', clean)
    return nums[-1] if nums else None


# ══════════════════════════════════════════════════════════════════════════════
#  REASONING CLASSIFICATION
# ══════════════════════════════════════════════════════════════════════════════

def classify_reasoning(correct: bool, pivot_score: float, f1: float) -> str:
    """Classify reasoning quality from correctness and alignment signals."""
    if correct and pivot_score >= HIGH_PIVOT_THRESH and f1 >= HIGH_ALIGN_THRESH:
        return "solid_reasoning"
    if correct and pivot_score < LOW_PIVOT_THRESH:
        return "lucky_guess"
    if not correct and pivot_score >= HIGH_PIVOT_THRESH:
        return "right_logic_wrong_calc"
    if correct:
        return "correct_partial_logic"
    return "completely_lost"


CATEGORY_LABELS = {
    "solid_reasoning":        "CORRECT + high pivot coverage + high CoT alignment — genuine understanding",
    "lucky_guess":            "CORRECT but missed key pivots — likely memorisation or pattern matching",
    "right_logic_wrong_calc": "WRONG answer but high pivot + CoT alignment — near-miss, calculation slip",
    "correct_partial_logic":  "CORRECT but partial pivot coverage or low CoT alignment — incomplete reasoning",
    "completely_lost":        "WRONG answer + poor pivot coverage — reasoning and answer both failed",
}


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Re-extract subject_answer and recompute dependent columns.")
    parser.add_argument("--input", required=True, help="Path to input checkpoint CSV")
    args = parser.parse_args()

    input_path  = args.input
    output_path = (input_path[:-4] if input_path.endswith(".csv") else input_path) + "_reextracted.csv"

    print(f"\nLoading:  {input_path}")
    print(f"Output -> {output_path}")
    df = pd.read_csv(input_path)
    print(f"Rows: {len(df)}  |  Columns: {len(df.columns)}")

    # Validate required input columns.
    required = {
        "subject_cot_full", "gold_answer", "pivot_score", "cot_alignment_f1",
        "cot_alignment_recall", "cot_alignment_precision",
        "subject_answer", "correct", "reasoning_category",
        "pivot_hit_count", "num_subject_steps", "num_pivots",
        "missed_pivot_exprs", "missed_pivot_results", "all_gold_pivots", "question",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in input CSV: {missing}")

    # STEP 1: Extract answers.
    print("\nRe-extracting answers ...")
    df["subject_answer"] = [
        extract_answer(cot)
        for cot in tqdm(df["subject_cot_full"], desc="Extracting")
    ]

    # STEP 2: Recompute dependent columns.

    df["correct"] = df.apply(
        lambda r: (
            answers_match(r["subject_answer"], r["gold_answer"])
        ),
        axis=1,
    )

    df["reasoning_category"] = df.apply(
        lambda r: classify_reasoning(
            bool(r["correct"]),
            float(r["pivot_score"]),
            float(r["cot_alignment_f1"]),
        ),
        axis=1,
    )

    df["reasoning_category_label"] = df["reasoning_category"].map(CATEGORY_LABELS)

    # STEP 3: Compute row-level metrics.

    cdi_map = df.groupby("num_pivots").apply(
        lambda g: round(g["correct"].mean() - g["pivot_score"].mean(), 6)
    )
    df["cdi_rfg_by_complexity"] = df["num_pivots"].map(cdi_map)

    df["pei"] = (
        df["pivot_hit_count"] / df["num_subject_steps"].replace(0, float("nan"))
    ).round(6)


    # STEP 3b: Compute XAI divergence columns.

    def get_xai_fields(row):
        try:
            missed_exprs   = json.loads(row["missed_pivot_exprs"])  if pd.notna(row["missed_pivot_exprs"])  else []
            missed_results = json.loads(row["missed_pivot_results"]) if pd.notna(row["missed_pivot_results"]) else []
            all_pivots     = json.loads(row["all_gold_pivots"])      if pd.notna(row["all_gold_pivots"])     else []
        except (json.JSONDecodeError, TypeError):
            return pd.Series({"first_missed_pivot_expr": None,
                              "first_missed_pivot_result": None,
                              "divergence_step_index": None})
        if not missed_exprs:
            return pd.Series({"first_missed_pivot_expr": None,
                              "first_missed_pivot_result": None,
                              "divergence_step_index": None})
        first_expr   = missed_exprs[0]
        first_result = missed_results[0] if missed_results else None
        divergence_idx = None
        for p in all_pivots:
            if p.get("expr") == first_expr and (first_result is None or p.get("result") == first_result):
                divergence_idx = p.get("pivot_index")
                break
        return pd.Series({
            "first_missed_pivot_expr":   first_expr,
            "first_missed_pivot_result": first_result,
            "divergence_step_index":     divergence_idx,
        })

    print("Computing XAI divergence columns ...")
    xai_df = df.apply(get_xai_fields, axis=1)
    df["first_missed_pivot_expr"]   = xai_df["first_missed_pivot_expr"]
    df["first_missed_pivot_result"] = xai_df["first_missed_pivot_result"]
    df["divergence_step_index"]     = xai_df["divergence_step_index"]

    # STEP 4: Save CSV.
    df.to_csv(output_path, index=False)
    print(f"\nSaved -> {output_path}  ({len(df)} rows x {len(df.columns)} cols)")

    # STEP 5: Compute and print global aggregates.
    from scipy.stats import pointbiserialr

    total       = len(df)
    n_correct   = int(df["correct"].sum())
    n_incorrect = total - n_correct
    accuracy    = df["correct"].mean()

    avg_pivot_score   = df["pivot_score"].mean()
    avg_cot_f1        = df["cot_alignment_f1"].mean()
    avg_cot_recall    = df["cot_alignment_recall"].mean()
    avg_cot_precision = df["cot_alignment_precision"].mean()
    avg_pei           = df["pei"].dropna().mean()
    median_pei        = df["pei"].dropna().median()

    rfg = accuracy - avg_pivot_score

    n_solid = (df["reasoning_category"] == "solid_reasoning").sum()
    dpi = (n_solid / n_correct) if n_correct > 0 else 0.0

    rr = (
        (df.loc[df["correct"] == False, "pivot_score"] >= HIGH_PIVOT_THRESH).sum() / n_incorrect
        if n_incorrect > 0 else 0.0
    )

    correct_int = df["correct"].astype(int)
    corr_pivot, p_pivot = pointbiserialr(correct_int, df["pivot_score"])
    corr_f1,    p_f1    = pointbiserialr(correct_int, df["cot_alignment_f1"])
    sfag_gap = float(corr_pivot) - float(corr_f1)

    none_count = int(df["subject_answer"].isna().sum())
    extracted_count = total - none_count

    # Exact attribution on explicit-final rows.
    explicit_final = df["subject_cot_full"].apply(extract_explicit_final_answer)
    has_explicit = explicit_final.notna()
    explicit_count = int(has_explicit.sum())

    extractor_matches_explicit = pd.Series(
        [answers_match(pred, exp) for pred, exp in zip(df["subject_answer"], explicit_final)],
        index=df.index,
    )
    explicit_is_gold = pd.Series(
        [answers_match(exp, gold) for exp, gold in zip(explicit_final, df["gold_answer"])],
        index=df.index,
    )

    provable_extraction_error = (
        has_explicit
        & explicit_is_gold
        & (~extractor_matches_explicit)
        & (~df["correct"])
    )

    provable_reasoning_error = (
        has_explicit
        & extractor_matches_explicit
        & (~df["correct"])
    )

    unattributed_incorrect = (
        (~df["correct"])
        & (~provable_extraction_error)
        & (~provable_reasoning_error)
    )

    n_provable_extraction_error = int(provable_extraction_error.sum())
    n_provable_reasoning_error = int(provable_reasoning_error.sum())
    n_unattributed_incorrect = int(unattributed_incorrect.sum())

    incorrect_df = df.loc[~df["correct"]].copy()
    divergence_coverage = (
        float(incorrect_df["divergence_step_index"].notna().mean())
        if len(incorrect_df) > 0 else 0.0
    )
    early_divergence_rate = (
        float((incorrect_df["divergence_step_index"].fillna(999) <= 1).mean())
        if len(incorrect_df) > 0 else 0.0
    )
    mean_divergence_step = (
        float(incorrect_df["divergence_step_index"].dropna().mean())
        if incorrect_df["divergence_step_index"].notna().any() else float("nan")
    )
    mean_missed_pivots_incorrect = (
        float(incorrect_df["pivot_miss_count"].mean())
        if len(incorrect_df) > 0 else 0.0
    )

    xai_category_summary = df.groupby("reasoning_category")[["pivot_score", "cot_alignment_f1", "pei"]].mean().round(4)

    # Output: extraction summary.
    print(f"\n{'='*62}")
    print(f"  EXTRACTION SUMMARY")
    print(f"{'='*62}")
    print(f"  Total rows              : {total}")
    print(f"  Answers extracted       : {extracted_count}  ({100*extracted_count/total:.1f}%)")
    print(f"  Still None/unextracted  : {none_count}")
    print(f"  Accuracy                : {n_correct}/{total}  ({100*accuracy:.1f}%)")

    # Output: exact extraction-vs-reasoning attribution.
    print(f"\n{'='*62}")
    print(f"  EXTRACTION VS REASONING")
    print(f"  explicit-marker grounded")
    print(f"{'='*62}")
    print(f"  Rows with explicit final marker      : {explicit_count}/{total}  ({100*explicit_count/total:.1f}%)")
    print(f"  Provable extraction errors           : {n_provable_extraction_error}")
    print(f"  Provable reasoning/calc errors       : {n_provable_reasoning_error}")
    print(f"  Unattributed incorrect (no proof row): {n_unattributed_incorrect}")

    print(f"\n{'='*62}")
    print(f"  XAI GLOBAL SUMMARY")
    print(f"  divergence localization view")
    print(f"{'='*62}")
    print(f"  divergence_coverage      : {100*divergence_coverage:.1f}%  (% incorrect rows with first missed pivot localized)")
    print(f"  early_divergence_rate    : {100*early_divergence_rate:.1f}%  (% incorrect rows diverging by pivot step 0-1)")
    if pd.notna(mean_divergence_step):
        print(f"  mean_divergence_step     : {mean_divergence_step:.3f}")
    else:
        print(f"  mean_divergence_step     : N/A")
    print(f"  mean_missed_pivots_wrong : {mean_missed_pivots_incorrect:.3f}")

    # Output: global aggregate metrics.
    print(f"\n{'='*62}")
    print(f"  GLOBAL AGGREGATE METRICS")
    print(f"  dataset-level summary view")
    print(f"{'='*62}")
    print(f"  accuracy             : {accuracy:.4f}  ({100*accuracy:.1f}%)")
    print(f"  avg_pivot_score      : {avg_pivot_score:.4f}")
    print(f"  avg_cot_f1           : {avg_cot_f1:.4f}")
    print(f"  avg_cot_recall       : {avg_cot_recall:.4f}")
    print(f"  avg_cot_precision    : {avg_cot_precision:.4f}")
    print(f"  avg_pei              : {avg_pei:.4f}  (mean row-wise PEI)")
    print(f"  median_pei           : {median_pei:.4f}")
    print(f"  ---")
    print(f"  rfg                  : {rfg:+.4f}  (accuracy - avg_pivot_score)")
    print(f"  dpi                  : {dpi:.4f}  (solid_reasoning / correct)")
    print(f"  rr                   : {rr:.4f}  (P(pivot>=thresh | incorrect))")
    print(f"  sfag_pivot_corr      : {corr_pivot:+.4f}  (p={p_pivot:.2e})")
    print(f"  sfag_f1_corr         : {corr_f1:+.4f}  (p={p_f1:.2e})")
    print(f"  sfag_gap             : {sfag_gap:+.4f}  (pivot_corr - f1_corr)")

    # Output: CDI by complexity.
    print(f"\n  CDI — RFG by complexity (num_pivots):")
    for np_val, rfg_val in sorted(cdi_map.items()):
        print(f"    {np_val:2d} pivots : RFG = {rfg_val:+.4f}")

    # Output: reasoning category distribution.
    print(f"\n{'='*62}")
    print(f"  REASONING CATEGORY DISTRIBUTION")
    print(f"  category frequency overview")
    print(f"{'='*62}")
    for cat, count in df["reasoning_category"].value_counts().items():
        pct = 100 * count / total
        bar = '#' * int(pct / 2)
        print(f"  {cat:<35}: {count:4d}  ({pct:5.1f}%)  {bar}")

    print(f"\n{'='*62}")
    print(f"  XAI CATEGORY MEANS")
    print(f"  mean pivot/f1/pei by reasoning class")
    print(f"{'='*62}")
    for cat in ["solid_reasoning", "right_logic_wrong_calc", "completely_lost", "correct_partial_logic", "lucky_guess"]:
        if cat not in xai_category_summary.index:
            continue
        row = xai_category_summary.loc[cat]
        print(
            f"  {cat:<24} pivot={row['pivot_score']:.4f}  "
            f"f1={row['cot_alignment_f1']:.4f}  pei={row['pei']:.4f}"
        )

    # Output: key category examples.
    print(f"\n{'='*62}")
    print(f"  KEY CATEGORY EXAMPLES (top 3 per category)")
    print(f"  quick qualitative snapshots")
    print(f"{'='*62}")
    for cat, label in [
        ("lucky_guess",            "LUCKY GUESSES — correct but missed pivots"),
        ("right_logic_wrong_calc", "RIGHT LOGIC / WRONG CALC — right path, wrong answer"),
        ("solid_reasoning",        "SOLID REASONING — correct + full pivot + aligned"),
    ]:
        sub = df[df["reasoning_category"] == cat]
        print(f"\n  {label} ({len(sub)} cases)")
        for _, r in sub.head(3).iterrows():
            missed = json.loads(r["missed_pivot_exprs"]) if pd.notna(r["missed_pivot_exprs"]) else []
            print(f"    Q: {r['question'][:65]}")
            print(f"       Gold={r['gold_answer']}  Got={r['subject_answer']}  "
                  f"pivot={r['pivot_score']:.2f}  f1={r['cot_alignment_f1']:.2f}  "
                  f"steps={r['num_subject_steps']}")
            if missed:
                print(f"       Missed pivots: {missed[:3]}")

    print(f"\n{'='*62}\n")


if __name__ == "__main__":
    main()
