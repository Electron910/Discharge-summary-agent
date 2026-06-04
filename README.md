# Clinical Discharge Summary Agent

An agentic AI system that reads raw patient source-note PDFs and produces structured, clinically safe discharge summary drafts for clinician review.

## Architecture

### Agent Loop (ReAct-style)

The system uses a **Reason + Act** loop — not a fixed pipeline. At each step, the LLM planner evaluates the current state of extracted data and decides what to do next:

```
INIT → [PLAN → ACT → OBSERVE → UPDATE STATE → RE-PLAN] → RENDER
```

**Phases the agent can choose from:**
- `EXTRACT_FROM_DOC` — Extract specific data from a specific document
- `CROSS_CHECK` — Compare values across documents for consistency
- `RECONCILE_MEDS` — Diff admission vs. discharge medications
- `CALL_TOOL` — Invoke drug-interaction check, clinician flag, or pending lab lookup
- `GAP_CHECK` — Review all sections for completeness
- `RENDER_FINAL` — Assemble the final discharge summary

The orchestrator enforces a **hard step cap** (default: 30) that cannot be overridden by agent reasoning.

### No-Fabrication Guardrail (3 Layers)

This is the core safety guarantee. The system NEVER invents clinical facts:

1. **Prompt-level:** Every extraction prompt includes explicit anti-fabrication instructions
2. **Schema-level:** Every extracted field must carry `source_doc_id` and `source_quote`
3. **Validation-level:** Before rendering, any FOUND field without source attribution is reset to MISSING

### Conflict Detection

When the same field appears in multiple documents with different values:
- Both values are recorded with their source documents
- A CONFLICT flag is raised (never silently resolved)
- The clinician review section displays both values

### Medication Reconciliation

- Admission and discharge med lists are diffed (name-normalized matching)
- Every change (NEW / STOPPED / DOSE_CHANGE) is checked against progress notes for a documented reason
- Undocumented changes are flagged for clinician reconciliation

### Failure Handling

- Every tool call is wrapped in retry-with-backoff (2 attempts)
- Tool failures produce `TOOL_UNAVAILABLE` status (distinct from `MISSING`)
- The agent never crashes — all exceptions are caught, logged, and the loop continues

## Project Structure

```
main.py                  CLI entry point
src/
  agent.py               Core ReAct orchestrator loop
  memory.py              Data structures (enums, dataclasses)
  ingestor.py            PDF text extraction (pdfplumber + PyMuPDF fallback)
  extractor.py           LLM extraction calls with JSON parsing
  prompts.py             All prompt templates with anti-fabrication preamble
  llm_client.py          Multi-provider LLM client (Anthropic/OpenAI/Gemini)
  reconciler.py          Conflict detector + medication reconciler
  renderer.py            Markdown + JSON output renderer
  tools.py               Mocked clinical tools with failure simulation
  tracer.py              Step trace logger (JSONL + human-readable)
part2/
  reviewer.py            Simulated doctor ("Dr. Sigma") with hidden edit policy
  learner.py             Correction memory builder
  evaluate.py            NED/SAR metrics + learning loop runner
data/                    Patient source-note PDFs
outputs/                 Generated summaries, traces, learning artifacts
```

## Setup

```bash
pip install -r requirements.txt
```

Create a `.env` file (see `.env.example`):
```
LLM_PROVIDER=gemini       # or openai, anthropic
LLM_API_KEY=your-key-here
LLM_MODEL=gemini-1.5-pro
```

## Usage

### Part 1: Run on a single patient
```bash
python main.py --patient data/patient_001
```

### Part 1: Run on all patients
```bash
python main.py --all data/
```

### Part 1: With options
```bash
python main.py --patient data/patient_001 --max-steps 50 --output results/ --verbose
```

### Part 2: Run learning loop
```bash
python part2/evaluate.py --data-dir data/ --output-dir outputs/learning --rounds 3
```

### Part 2: Run with learned corrections
```bash
python main.py --all data/ --correction-memory outputs/learning/correction_memory.txt
```

## Output

For each patient, the agent produces:
- `discharge_summary_{patient_id}.md` — Human-readable Markdown with flags and conflict annotations
- `discharge_summary_{patient_id}.json` — Machine-readable JSON with full provenance metadata
- `trace_{patient_id}.jsonl` — Step-by-step JSONL trace
- `trace_{patient_id}_summary.md` — Human-readable trace summary

## Part 2: Learning from Doctor Edits

### Reward Signal
- **NED (Normalized Edit Distance):** Primary metric. `Levenshtein(draft, edited) / max(len(draft), len(edited))`. Lower = better.
- **SAR (Section Accuracy Rate):** Per-section token overlap >= 90% threshold. Higher = better.

### Learning Mechanism
**Correction Memory with Prompt Adaptation:** After each round, doctor edit patterns are extracted, clustered by category (terminology, completeness, formatting, precision), and synthesized into a correction memory block injected into future extraction prompts.

### Anti-Gaming Safeguard
- Dr. Sigma's policy ADDS content when sections are sparse — so becoming vaguer increases edit distance
- Section length is tracked as a sanity metric
- The correction memory never overrides the no-fabrication guardrail

### Results
Run the learning loop to see the improvement curve:
```
Round   Train NED   Holdout NED   Train SAR   Holdout SAR
0       0.xxxx      0.xxxx        0.xxxx      0.xxxx
1       0.xxxx      0.xxxx        0.xxxx      0.xxxx
2       0.xxxx      0.xxxx        0.xxxx      0.xxxx
```

## Limitations

1. **Synthetic PDFs only** — Untested on real clinical handwriting, scans, or legacy EMR exports
2. **Mocked tools** — Drug-interaction and pending-lab tools return synthetic data; production would need real clinical APIs (RxNorm, FHIR)
3. **Single LLM extraction** — A production system would use specialized NLP models for medication/diagnosis extraction
4. **Part 2 cold-start** — With only a handful of synthetic patients, correction memory generalization is limited
5. **No clinical validation** — The no-fabrication guardrail is a technical control, not a clinical safety validation

## What I Would Do With More Time

- Real PDF stress testing (scanned, handwritten, multi-column)
- Fine-tuned extraction model on MIMIC-III for better recall
- Replace mocked tools with FHIR API integration
- DPO/preference fine-tuning with 100+ edit pairs for Part 2
- Confidence calibration for extracted fields
- Clinician-in-the-loop evaluation

## Core Principle

> This system is always a clinical draft assistant, never an autonomous decision maker.
> Every output is explicitly labelled **DRAFT — FOR CLINICIAN REVIEW ONLY**.
> The system fails safe: when in doubt, it marks the field as missing and escalates.
> It never guesses.
