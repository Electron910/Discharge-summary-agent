import json
import os
import sys
from typing import Optional
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.llm_client import LLMClient
from src.agent import AgentOrchestrator
from part2.reviewer import SimulatedReviewer
from part2.learner import CorrectionMemoryBuilder


def compute_ned(text_a: str, text_b: str) -> float:
    try:
        import Levenshtein
        distance = Levenshtein.distance(text_a, text_b)
        max_len = max(len(text_a), len(text_b))
        if max_len == 0:
            return 0.0
        return distance / max_len
    except ImportError:
        return _simple_ned(text_a, text_b)


def _simple_ned(text_a: str, text_b: str) -> float:
    tokens_a = text_a.split()
    tokens_b = text_b.split()
    max_len = max(len(tokens_a), len(tokens_b))
    if max_len == 0:
        return 0.0
    common = set(tokens_a) & set(tokens_b)
    return 1.0 - (len(common) / max_len)


def compute_sar(original: str, edited: str) -> float:
    sections = [
        "Patient Demographics", "Principal Diagnosis", "Secondary Diagnoses",
        "Hospital Course", "Procedures", "Allergies", "Discharge Medications",
        "Follow-Up Instructions", "Pending Results", "Discharge Condition",
    ]
    original_sections = _split_sections(original, sections)
    edited_sections = _split_sections(edited, sections)

    matching = 0
    total = 0
    for section_name in sections:
        orig = original_sections.get(section_name, "")
        edit = edited_sections.get(section_name, "")
        if not orig and not edit:
            continue
        total += 1
        if orig and edit:
            overlap = _token_overlap(orig, edit)
            if overlap >= 0.9:
                matching += 1

    if total == 0:
        return 1.0
    return matching / total


def _split_sections(text: str, section_names: list[str]) -> dict[str, str]:
    sections = {}
    lines = text.split("\n")
    current_section = None
    current_lines = []

    for line in lines:
        is_header = False
        for name in section_names:
            if name.lower() in line.lower() and (line.strip().startswith("#") or line.strip().startswith("**")):
                if current_section:
                    sections[current_section] = "\n".join(current_lines)
                current_section = name
                current_lines = []
                is_header = True
                break
        if not is_header and current_section:
            current_lines.append(line)

    if current_section:
        sections[current_section] = "\n".join(current_lines)
    return sections


def _token_overlap(text_a: str, text_b: str) -> float:
    tokens_a = set(text_a.lower().split())
    tokens_b = set(text_b.lower().split())
    if not tokens_a or not tokens_b:
        return 0.0
    intersection = tokens_a & tokens_b
    return len(intersection) / max(len(tokens_a), len(tokens_b))


def evaluate_pair(original_path: str, edited_path: str) -> dict:
    with open(original_path, "r", encoding="utf-8") as f:
        original = f.read()
    with open(edited_path, "r", encoding="utf-8") as f:
        edited = f.read()

    ned = compute_ned(original, edited)
    sar = compute_sar(original, edited)

    return {
        "original_path": original_path,
        "edited_path": edited_path,
        "ned": round(ned, 4),
        "sar": round(sar, 4),
        "original_length": len(original),
        "edited_length": len(edited),
        "length_ratio": round(len(edited) / max(len(original), 1), 4),
    }


def run_learning_loop(data_dir: str, output_dir: str = "outputs",
                      num_rounds: int = 3, max_steps: int = 30) -> dict:
    os.makedirs(output_dir, exist_ok=True)
    llm = LLMClient()
    reviewer = SimulatedReviewer(llm)
    learner = CorrectionMemoryBuilder(llm)

    patient_folders = sorted([
        d for d in os.listdir(data_dir)
        if os.path.isdir(os.path.join(data_dir, d))
    ])

    if not patient_folders:
        print("No patient folders found.")
        return {}

    split_idx = max(1, len(patient_folders) - 1)
    training_patients = patient_folders[:split_idx]
    holdout_patients = patient_folders[split_idx:]

    print(f"Training patients: {training_patients}")
    print(f"Holdout patients: {holdout_patients}")

    all_round_metrics = []
    correction_memory = ""

    for round_num in range(num_rounds):
        print(f"\n{'='*60}")
        print(f"LEARNING ROUND {round_num + 1} / {num_rounds}")
        print(f"{'='*60}\n")

        round_dir = os.path.join(output_dir, f"round_{round_num}")
        drafts_dir = os.path.join(round_dir, "drafts")
        edits_dir = os.path.join(round_dir, "edits")
        os.makedirs(drafts_dir, exist_ok=True)
        os.makedirs(edits_dir, exist_ok=True)

        agent = AgentOrchestrator(
            llm_client=llm,
            max_steps=max_steps,
            output_dir=drafts_dir,
            tool_failure_rate=0.05,
            correction_memory=correction_memory,
        )

        for patient in training_patients:
            patient_path = os.path.join(data_dir, patient)
            try:
                agent.run(patient_path, patient)
            except Exception as e:
                print(f"Round {round_num} — {patient} failed: {e}")

        pairs = []
        for patient in training_patients:
            md_path = os.path.join(drafts_dir, patient, f"discharge_summary_{patient}.md")
            if os.path.isfile(md_path):
                result = reviewer.review_patient_summary(md_path, edits_dir)
                pairs.append((md_path, result["edited_path"]))

        round_metrics = {"round": round_num, "training_ned": [], "training_sar": []}
        for orig, edit in pairs:
            metrics = evaluate_pair(orig, edit)
            round_metrics["training_ned"].append(metrics["ned"])
            round_metrics["training_sar"].append(metrics["sar"])

        if round_metrics["training_ned"]:
            round_metrics["avg_training_ned"] = round(
                sum(round_metrics["training_ned"]) / len(round_metrics["training_ned"]), 4
            )
            round_metrics["avg_training_sar"] = round(
                sum(round_metrics["training_sar"]) / len(round_metrics["training_sar"]), 4
            )
        else:
            round_metrics["avg_training_ned"] = 1.0
            round_metrics["avg_training_sar"] = 0.0

        learner.analyze_batch(pairs)
        correction_memory = learner.synthesize_memory()
        learner.record_round(round_num, round_metrics)

        print(f"\nRound {round_num} — Avg NED: {round_metrics['avg_training_ned']}, "
              f"Avg SAR: {round_metrics['avg_training_sar']}")
        print(f"Correction memory: {len(correction_memory)} chars")

        holdout_dir = os.path.join(round_dir, "holdout")
        holdout_edits_dir = os.path.join(round_dir, "holdout_edits")
        os.makedirs(holdout_dir, exist_ok=True)
        os.makedirs(holdout_edits_dir, exist_ok=True)

        holdout_agent = AgentOrchestrator(
            llm_client=llm,
            max_steps=max_steps,
            output_dir=holdout_dir,
            tool_failure_rate=0.05,
            correction_memory=correction_memory,
        )

        holdout_metrics = {"round": round_num, "holdout_ned": [], "holdout_sar": []}
        for patient in holdout_patients:
            patient_path = os.path.join(data_dir, patient)
            try:
                holdout_agent.run(patient_path, patient)
                md_path = os.path.join(holdout_dir, patient, f"discharge_summary_{patient}.md")
                if os.path.isfile(md_path):
                    edit_result = reviewer.review_patient_summary(md_path, holdout_edits_dir)
                    metrics = evaluate_pair(md_path, edit_result["edited_path"])
                    holdout_metrics["holdout_ned"].append(metrics["ned"])
                    holdout_metrics["holdout_sar"].append(metrics["sar"])
            except Exception as e:
                print(f"Holdout {patient} failed: {e}")

        if holdout_metrics["holdout_ned"]:
            holdout_metrics["avg_holdout_ned"] = round(
                sum(holdout_metrics["holdout_ned"]) / len(holdout_metrics["holdout_ned"]), 4
            )
            holdout_metrics["avg_holdout_sar"] = round(
                sum(holdout_metrics["holdout_sar"]) / len(holdout_metrics["holdout_sar"]), 4
            )
        else:
            holdout_metrics["avg_holdout_ned"] = 1.0
            holdout_metrics["avg_holdout_sar"] = 0.0

        combined = {**round_metrics, **holdout_metrics}
        all_round_metrics.append(combined)

    learner.save_memory(os.path.join(output_dir, "correction_memory.json"))

    memory_text_path = os.path.join(output_dir, "correction_memory.txt")
    with open(memory_text_path, "w", encoding="utf-8") as f:
        f.write(correction_memory)

    results = {
        "timestamp": datetime.now().isoformat(),
        "num_rounds": num_rounds,
        "training_patients": training_patients,
        "holdout_patients": holdout_patients,
        "round_metrics": all_round_metrics,
        "final_correction_memory_length": len(correction_memory),
    }

    results_path = os.path.join(output_dir, "learning_results.json")
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\n{'='*60}")
    print("LEARNING LOOP COMPLETE")
    print(f"{'='*60}")
    print(f"\nImprovement Curve (NED — lower is better):")
    print(f"{'Round':<8} {'Train NED':<12} {'Holdout NED':<12} {'Train SAR':<12} {'Holdout SAR':<12}")
    print("-" * 56)
    for m in all_round_metrics:
        print(f"{m['round']:<8} {m.get('avg_training_ned', 'N/A'):<12} "
              f"{m.get('avg_holdout_ned', 'N/A'):<12} "
              f"{m.get('avg_training_sar', 'N/A'):<12} "
              f"{m.get('avg_holdout_sar', 'N/A'):<12}")

    print(f"\nResults saved to: {results_path}")
    print(f"Correction memory saved to: {memory_text_path}")

    return results


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Part 2: Learning from Doctor Edits")
    parser.add_argument("--data-dir", type=str, required=True,
                        help="Path to patient data directory")
    parser.add_argument("--output-dir", type=str, default="outputs/learning",
                        help="Output directory for learning artifacts")
    parser.add_argument("--rounds", type=int, default=3,
                        help="Number of learning rounds")
    parser.add_argument("--max-steps", type=int, default=30,
                        help="Max agent steps per patient")
    args = parser.parse_args()

    run_learning_loop(args.data_dir, args.output_dir, args.rounds, args.max_steps)
