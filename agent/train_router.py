import os
import dspy
from dspy.teleprompt import BootstrapFewShot

from agent.dspy_signatures import Router
from agent.router_training_data import training_examples, test_examples

lm = dspy.LM(
    model="ollama_chat/phi3.5:3.8b-mini-instruct-q8_0",
    api_base="http://127.0.0.1:11434",
    api_key=None,
    max_tokens=2000,
    temperature=0.0,
    cache=False,
)
dspy.configure(lm=lm)
dspy.configure_cache(enable_disk_cache=False, enable_memory_cache=False)


MODEL_DIR = "models"
ROUTER_PATH = os.path.join(MODEL_DIR, "router_compiled.pkl")


def save_compiled_router(router):
    os.makedirs(MODEL_DIR, exist_ok=True)
    router.save(ROUTER_PATH)
    print(f"[Router] Saved compiled router to {ROUTER_PATH}")


def router_metric(example, pred, trace=None):
    predicted = pred if isinstance(pred, str) else (
        pred.query_type if hasattr(pred, "query_type") else str(pred)
    )
    return int(example.query_type == predicted.strip().lower())


def evaluate_router(router, dataset, name="Dataset", verbose=True):
    correct = 0
    total = len(dataset)
    errors = []

    if verbose:
        print(f"\n{'=' * 70}")
        print(f"Evaluating: {name}")
        print(f"{'=' * 70}")

    for example in dataset:
        pred = router(question=example.question)
        is_correct = router_metric(example, pred)
        correct += is_correct

        pred_str = pred if isinstance(pred, str) else str(pred)

        if not is_correct:
            errors.append(
                {
                    "question": example.question,
                    "expected": example.query_type,
                    "predicted": pred_str,
                }
            )

        if verbose:
            status = "✓" if is_correct else "✗"
            print(f"[{status}] {example.query_type:6s} | {example.question[:55]}")
            if not is_correct:
                print(f"      Expected: {example.query_type}, Got: {pred_str}")

    accuracy = (correct / total) * 100

    if verbose:
        print(f"\n{'=' * 70}")
        print(f"Results: {correct}/{total} correct ({accuracy:.1f}%)")
        print(f"{'=' * 70}\n")

    return accuracy, errors


def train_router():
    print("\n" + "=" * 70)
    print(" DSPy ROUTER OPTIMIZATION - Training Report")
    print("=" * 70)
    print(f"Training examples: {len(training_examples)}")
    print(f"Test examples:     {len(test_examples)}")
    print("=" * 70)

    print("\nPHASE 1: BASELINE EVALUATION (Untrained)")
    print("=" * 70)
    router_baseline = Router()
    baseline_acc, _ = evaluate_router(
        router_baseline, test_examples, "Test Set - BEFORE Training"
    )

    print("\nPHASE 2: TRAINING")
    print("=" * 70)
    optimizer = BootstrapFewShot(
        metric=router_metric,
        max_bootstrapped_demos=len(training_examples),
        max_labeled_demos=len(training_examples),
    )

    print("Optimizer: BootstrapFewShot")
    print(f"Training on {len(training_examples)} examples...")
    print("Please wait...\n")

    student = Router()
    compiled_router = optimizer.compile(student, trainset=training_examples)

    print("Training complete.\n")

    print("PHASE 3: POST-TRAINING EVALUATION")
    print("=" * 70)
    trained_acc, trained_errors = evaluate_router(
        compiled_router, test_examples, "Test Set - AFTER Training"
    )

    print("\n" + "=" * 70)
    print(" FINAL RESULTS - DSPy Optimization Impact")
    print("=" * 70)
    print("Module Optimized: Router (sql / rag / hybrid)")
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
            print(f"    Expected: {err['expected']}, Got: {err['predicted']}")
    else:
        print("\nPerfect classification on test set.")

    print("\n" + "=" * 70)

    save_compiled_router(compiled_router)

    return compiled_router, baseline_acc, trained_acc


if __name__ == "__main__":
    trained_router, before, after = train_router()
    print("\nRouter training complete.")
    print(f"Improvement: {before:.1f}% → {after:.1f}% ({after - before:+.1f}%)")
