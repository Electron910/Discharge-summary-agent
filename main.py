import argparse
import os
import sys
import json
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()

from src.agent import AgentOrchestrator
from src.llm_client import LLMClient
from src.ingestor import PDFIngestor


def run_patient(patient_folder: str, output_dir: str = "outputs",
                max_steps: int = 30, patient_id: str = None,
                correction_memory: str = "") -> list[dict]:
    if not patient_id:
        patient_id = os.path.basename(patient_folder.rstrip("/\\"))
        
    llm = LLMClient()
    ingestor = PDFIngestor(llm_client=llm)
    
    # Ingest the folder and get a dictionary of sub_patients -> documents
    print(f"Ingesting folder: {patient_folder}")
    patient_documents = ingestor.ingest_patient_folder(patient_folder, patient_id)
    
    results = []
    
    if not patient_documents:
        print(f"No documents found or processed in {patient_folder}")
        return results
        
    for sub_id, docs in patient_documents.items():
        print(f"Running Orchestrator for patient split: {sub_id}")
        agent = AgentOrchestrator(
            llm_client=llm,
            max_steps=max_steps,
            output_dir=output_dir,
            tool_failure_rate=float(os.getenv("TOOL_FAILURE_RATE", "0.1")),
            correction_memory=correction_memory,
        )
        
        # Pass ingestor errors into agent memory indirectly by checking if ingestor has errors
        if ingestor.errors:
            # We'll inject these errors during init inside AgentOrchestrator, or just pass them here.
            # But AgentOrchestrator already expects self.ingestor to have errors.
            agent.ingestor = ingestor # Re-attach so AgentOrchestrator can log the errors
            
        res = agent.run(sub_id, docs)
        results.append(res)
        
    return results


def run_all(data_dir: str, output_dir: str = "outputs",
            max_steps: int = 30, correction_memory: str = "") -> list[dict]:
    results = []
    patient_folders = sorted([
        d for d in os.listdir(data_dir)
        if os.path.isdir(os.path.join(data_dir, d))
    ])

    if not patient_folders:
        print(f"No patient folders found in {data_dir}")
        return results

    print(f"\nFound {len(patient_folders)} patient(s) to process.\n")

    for folder_name in patient_folders:
        patient_path = os.path.join(data_dir, folder_name)
        print(f"\n{'='*60}")
        print(f"Processing: {folder_name}")
        print(f"{'='*60}")

        try:
            patient_results = run_patient(
                patient_path,
                output_dir=output_dir,
                max_steps=max_steps,
                patient_id=folder_name,
                correction_memory=correction_memory,
            )
            for res in patient_results:
                results.append(res)
                print(f"\n✓ Completed {res['patient_id']}: {res['steps_taken']} steps, "
                      f"{res['flags_count']} flags, {res['conflicts_count']} conflicts")
        except Exception as e:
            print(f"\n✗ Failed {folder_name}: {e}")
            results.append({
                "patient_id": folder_name,
                "error": str(e),
            })

    summary_path = os.path.join(output_dir, "run_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump({
            "run_timestamp": datetime.now().isoformat(),
            "patients_processed": len(results),
            "results": results,
        }, f, indent=2, default=str)

    print(f"\n{'='*60}")
    print(f"ALL PATIENTS PROCESSED")
    print(f"Summary: {summary_path}")
    print(f"{'='*60}\n")

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Clinical Discharge Summary Agent",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --patient data/patient_001
  python main.py --all data/
  python main.py --patient data/patient_001 --max-steps 50 --verbose
        """,
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--patient", type=str, help="Path to a single patient folder")
    group.add_argument("--all", type=str, help="Path to data directory containing patient folders")

    parser.add_argument("--output", type=str, default="outputs",
                        help="Output directory (default: outputs)")
    parser.add_argument("--max-steps", type=int, default=30,
                        help="Maximum agent steps per patient (default: 30)")
    parser.add_argument("--model", type=str, default=None,
                        help="LLM model to use (overrides env var)")
    parser.add_argument("--provider", type=str, default=None,
                        choices=["anthropic", "openai", "gemini"],
                        help="LLM provider (overrides env var)")
    parser.add_argument("--verbose", action="store_true",
                        help="Enable verbose output")
    parser.add_argument("--correction-memory", type=str, default="",
                        help="Path to correction memory file (Part 2)")

    args = parser.parse_args()

    if args.model:
        os.environ["LLM_MODEL"] = args.model
    if args.provider:
        os.environ["LLM_PROVIDER"] = args.provider

    correction_memory = ""
    if args.correction_memory and os.path.isfile(args.correction_memory):
        with open(args.correction_memory, "r", encoding="utf-8") as f:
            correction_memory = f.read()

    os.makedirs(args.output, exist_ok=True)

    if args.patient:
        if not os.path.isdir(args.patient):
            print(f"Error: Patient folder not found: {args.patient}")
            sys.exit(1)
        results = run_patient(
            args.patient,
            output_dir=args.output,
            max_steps=args.max_steps,
            correction_memory=correction_memory,
        )
        print("\nDone. Outputs:")
        for r in results:
            print(f" - {r.get('markdown_path', 'N/A')}")
    else:
        if not os.path.isdir(args.all):
            print(f"Error: Data directory not found: {args.all}")
            sys.exit(1)
        run_all(
            args.all,
            output_dir=args.output,
            max_steps=args.max_steps,
            correction_memory=correction_memory,
        )


if __name__ == "__main__":
    main()
