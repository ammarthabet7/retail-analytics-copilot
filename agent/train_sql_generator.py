import os

import dspy
from dspy.teleprompt import BootstrapFewShot

from agent.dspy_signatures import SQLGenerator
from agent.sql_generator_training_data import training_examples, test_examples
import dspy

lm = dspy.LM(
    model="ollama_chat/phi3.5:3.8b-mini-instruct-q8_0",
    api_base="http://127.0.0.1:11434",
    api_key=None,
    max_tokens=2000,
    temperature=0.0,
    cache=False,
)

dspy.configure(lm=lm)

dspy.configure_cache(
    enable_disk_cache=False,
    enable_memory_cache=False,
)





MODEL_DIR = "models"
SQL_GEN_PATH = os.path.join(MODEL_DIR, "sql_generator_compiled.pkl")


def save_compiled_sql_generator(sql_gen):
    os.makedirs(MODEL_DIR, exist_ok=True)
    sql_gen.save(SQL_GEN_PATH)
    print(f"[SQLGen] Saved compiled SQLGenerator to {SQL_GEN_PATH}")


def sql_metric(example, pred, trace=None):
    predicted_sql = pred if isinstance(pred, str) else (
        pred.sql if hasattr(pred, "sql") else str(pred)
    )
    expected_sql = example.sql

    pred_norm = (
        predicted_sql.lower()
        .strip()
        .rstrip(";")
        .replace(" ", "")
        .replace("\n", "")
    )
    exp_norm = (
        expected_sql.lower()
        .strip()
        .rstrip(";")
        .replace(" ", "")
        .replace("\n", "")
    )

    score = 0

    # BETWEEN usage (avoid misspellings like BETWEDIR, BETWEWEN)
    if "between" in exp_norm:
        if "between" in pred_norm and "betwe" not in pred_norm.replace("between", ""):
            score += 2
        else:
            return 0

    # Date handling via strftime (avoid YEAR(), MONTH() etc. for SQLite)
    if "strftime" in exp_norm:
        if "strftime" in pred_norm:
            score += 2
        elif "year(" in pred_norm or "month(" in pred_norm:
            return 0

    # Joins: require at least as many JOINs as reference
    if "join" in exp_norm:
        expected_joins = exp_norm.count("join")
        predicted_joins = pred_norm.count("join")
        if predicted_joins >= expected_joins:
            score += 1

    # Aggregations
    agg_funcs = ["sum", "count", "avg", "max", "min"]
    if any(f in exp_norm for f in agg_funcs):
        if any(f in pred_norm for f in agg_funcs):
            score += 1

    # WHERE clause presence when expected
    if "where" in exp_norm:
        if "where" in pred_norm:
            score += 1

    return int(score >= 4)


def evaluate_sql_generator(sqlgen, dataset, name="Dataset", verbose=True):
    correct = 0
    total = len(dataset)
    errors = []

    if verbose:
        print(f"\n{'=' * 70}")
        print(f"Evaluating: {name}")
        print(f"{'=' * 70}")

    for example in dataset:
        pred = sqlgen(
            question=example.question,
            schema=example.schema,
            error_feedback=example.error_feedback,
        )
        is_correct = sql_metric(example, pred)
        correct += is_correct

        pred_str = pred if isinstance(pred, str) else str(pred)

        if not is_correct:
            errors.append(
                {
                    "question": example.question,
                    "expected": example.sql[:80],
                    "predicted": pred_str[:80],
                }
            )

        if verbose:
            status = "✓" if is_correct else "✗"
            print(f"[{status}] Q: {example.question[:50]}")
            if not is_correct:
                print(f"      Expected pattern: {example.sql[:60]}...")
                print(f"      Got: {pred_str[:60]}...")

    accuracy = (correct / total) * 100

    if verbose:
        print(f"\n{'=' * 70}")
        print(f"Results: {correct}/{total} correct ({accuracy:.1f}%)")
        print(f"{'=' * 70}\n")

    return accuracy, errors


def train_sql_generator():
    print("\n" + "=" * 70)
    print(" DSPy SQL GENERATOR OPTIMIZATION - Training Report")
    print("=" * 70)
    print(f"Training examples: {len(training_examples)}")
    print(f"Test examples:     {len(test_examples)}")
    print("=" * 70)

    print("\nPHASE 1: BASELINE EVALUATION (Untrained)")
    print("=" * 70)
    sqlgen_baseline = SQLGenerator()
    baseline_acc, baseline_errors = evaluate_sql_generator(
        sqlgen_baseline, test_examples, "Test Set - BEFORE Training"
    )

    print("\nPHASE 2: TRAINING")
    print("=" * 70)
    optimizer = BootstrapFewShot(
        metric=sql_metric,
        # Let DSPy see all training examples, including repair-aware ones
        max_bootstrapped_demos=len(training_examples),
        max_labeled_demos=len(training_examples),
    )

    print("Optimizer: BootstrapFewShot")
    print(f"Training on {len(training_examples)} examples...")
    print("Please wait...\n")

    student = SQLGenerator()
    compiled_sqlgen = optimizer.compile(student, trainset=training_examples)

    print("Training complete.\n")

    print("PHASE 3: POST-TRAINING EVALUATION")
    print("=" * 70)
    trained_acc, trained_errors = evaluate_sql_generator(
        compiled_sqlgen, test_examples, "Test Set - AFTER Training"
    )

    print("\n" + "=" * 70)
    print(" FINAL RESULTS - DSPy Optimization Impact")
    print("=" * 70)
    print("Module Optimized: SQLGenerator (NL → SQL)")
    print("Optimizer Used:  BootstrapFewShot")
    print(f"Training Set Size: {len(training_examples)} examples")
    print(f"Test Set Size:     {len(test_examples)} examples")
    print("-" * 70)
    print(f"Baseline Accuracy: {baseline_acc:.1f}%")
    print(f"Trained Accuracy:  {trained_acc:.1f}%")
    print(f"Improvement:       {trained_acc - baseline_acc:+.1f}%")
    print("=" * 70)

    if trained_errors:
        print("\nRemaining Errors After Training:")
        for err in trained_errors:
            print(f" Q: {err['question'][:60]}...")
            print(f"    Expected: {err['expected']}...")
            print(f"    Got: {err['predicted']}...")
    else:
        print("\nPerfect SQL generation on test set.")

    print("\n" + "=" * 70)

    save_compiled_sql_generator(compiled_sqlgen)

    return compiled_sqlgen, baseline_acc, trained_acc


if __name__ == "__main__":
    trained_sql_gen, before, after = train_sql_generator()
    print("\nSQL Generator training complete.")
    print(f"Improvement: {before:.1f}% → {after:.1f}% ({after - before:+.1f}%)")
