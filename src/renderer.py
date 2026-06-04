import json
import os
from datetime import datetime
from src.memory import (
    PatientWorkingMemory, ExtractedField, FieldStatus, FlagSeverity,
    MedEntry, MedChange, MedChangeType, PendingResult,
)


DRAFT_HEADER = """══════════════════════════════════════════════════════════════════
  ⚕ DRAFT — FOR CLINICIAN REVIEW ONLY — NOT FOR CLINICAL USE AS-IS ⚕
══════════════════════════════════════════════════════════════════"""


def render_field(field: ExtractedField, label: str = "") -> str:
    if field.status == FieldStatus.MISSING:
        return f"**[MISSING — CLINICIAN REVIEW REQUIRED]**"
    if field.status == FieldStatus.CONFLICTING:
        return f"**[CONFLICTING — CLINICIAN REVIEW REQUIRED]** {field.value or ''}"
    if field.status == FieldStatus.PENDING:
        return f"**[PENDING]** {field.value or ''}"
    if field.status == FieldStatus.AMBIGUOUS:
        return f"**[AMBIGUOUS — CLINICIAN REVIEW REQUIRED]** {field.value or ''}"
    if field.status == FieldStatus.TOOL_UNAVAILABLE:
        return f"**[TOOL UNAVAILABLE — COULD NOT VERIFY]** {field.value or ''}"
    return field.value or "**[MISSING — CLINICIAN REVIEW REQUIRED]**"


def render_med_entry(med: MedEntry) -> str:
    parts = [med.drug_name]
    if med.dose:
        parts.append(med.dose)
    if med.route:
        parts.append(med.route)
    if med.frequency:
        parts.append(med.frequency)
    return " ".join(parts)


class SummaryRenderer:
    def __init__(self, output_dir: str):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    def render(self, memory: PatientWorkingMemory) -> tuple[str, str]:
        md = self._render_markdown(memory)
        js = self._render_json(memory)

        md_path = os.path.join(self.output_dir, f"discharge_summary_{memory.patient_id}.md")
        json_path = os.path.join(self.output_dir, f"discharge_summary_{memory.patient_id}.json")

        with open(md_path, "w", encoding="utf-8") as f:
            f.write(md)
        with open(json_path, "w", encoding="utf-8") as f:
            f.write(js)

        return md_path, json_path

    def _render_markdown(self, memory: PatientWorkingMemory) -> str:
        lines = []
        lines.append(DRAFT_HEADER)
        lines.append("")
        lines.append(f"Generated: {datetime.now().isoformat()}")
        lines.append(f"Patient ID: {memory.patient_id}")
        lines.append(f"Agent Steps: {memory.step_count}")
        lines.append("")

        critical_flags = memory.get_critical_flags()
        if critical_flags:
            lines.append("## ⚠ CRITICAL FLAGS — CLINICIAN ACTION REQUIRED")
            lines.append("")
            for f in critical_flags:
                lines.append(f"- **[{f.flag_type.value}]** {f.field_name}: {f.message}")
            lines.append("")

        all_flags = [f for f in memory.flags if f.severity != FlagSeverity.CRITICAL]
        if all_flags:
            lines.append("## ⚠ Additional Flags")
            lines.append("")
            for f in all_flags:
                lines.append(f"- [{f.severity.value}] {f.field_name}: {f.message}")
            lines.append("")

        lines.append("---")
        lines.append("")

        lines.append("## Patient Demographics")
        lines.append("")
        lines.append(f"- **Name:** {render_field(memory.patient_name)}")
        lines.append(f"- **Date of Birth:** {render_field(memory.date_of_birth)}")
        lines.append(f"- **MRN:** {render_field(memory.mrn)}")
        lines.append(f"- **Sex:** {render_field(memory.sex)}")
        lines.append(f"- **Admission Date:** {render_field(memory.admission_date)}")
        lines.append(f"- **Discharge Date:** {render_field(memory.discharge_date)}")
        lines.append("")

        lines.append("## Principal Diagnosis")
        lines.append("")
        if memory.principal_diagnosis.status == FieldStatus.CONFLICTING or \
           any(c.field_name == "principal_diagnosis" for c in memory.conflicts):
            matching = [c for c in memory.conflicts if c.field_name == "principal_diagnosis"]
            if matching:
                lines.append("**⚠ CONFLICT DETECTED — Clinician review required:**")
                for candidate in matching[0].candidates:
                    src = candidate.source_doc_id or "Unknown source"
                    lines.append(f"- {candidate.value} *(Source: {src})*")
            else:
                lines.append(render_field(memory.principal_diagnosis))
        else:
            lines.append(render_field(memory.principal_diagnosis))
        lines.append("")

        lines.append("## Secondary Diagnoses")
        lines.append("")
        if memory.secondary_diagnoses:
            for dx in memory.secondary_diagnoses:
                lines.append(f"- {render_field(dx)}")
        else:
            lines.append("**[MISSING — CLINICIAN REVIEW REQUIRED]**")
        lines.append("")

        lines.append("## Hospital Course")
        lines.append("")
        lines.append(render_field(memory.hospital_course))
        lines.append("")

        lines.append("## Procedures")
        lines.append("")
        if memory.procedures:
            for proc in memory.procedures:
                lines.append(f"- {render_field(proc)}")
        else:
            lines.append("No procedures documented.")
        lines.append("")

        lines.append("## Allergies")
        lines.append("")
        if memory.allergies:
            for allergy in memory.allergies:
                lines.append(f"- {render_field(allergy)}")
        else:
            lines.append("**[MISSING — CLINICIAN REVIEW REQUIRED]** ⚠ Allergy status not documented. This is a critical safety gap.")
        lines.append("")

        lines.append("## Discharge Medications")
        lines.append("")
        if memory.discharge_medications:
            for med in memory.discharge_medications:
                lines.append(f"- {render_med_entry(med)}")
        else:
            lines.append("**[MISSING — CLINICIAN REVIEW REQUIRED]**")
        lines.append("")

        if memory.medication_changes:
            lines.append("### Medication Changes (Admission → Discharge)")
            lines.append("")
            for change in memory.medication_changes:
                icon = ""
                if change.change_type == MedChangeType.NEW:
                    icon = "➕"
                elif change.change_type == MedChangeType.STOPPED:
                    icon = "🛑"
                elif change.change_type in (MedChangeType.DOSE_CHANGE,
                                             MedChangeType.ROUTE_CHANGE,
                                             MedChangeType.FREQUENCY_CHANGE):
                    icon = "🔄"
                detail = f"{icon} **{change.medication}** — {change.change_type.value}"
                if change.admission_entry:
                    detail += f" | Admission: {render_med_entry(change.admission_entry)}"
                if change.discharge_entry:
                    detail += f" | Discharge: {render_med_entry(change.discharge_entry)}"
                if change.is_undocumented:
                    detail += " | **⚠ UNDOCUMENTED CHANGE — REQUIRES RECONCILIATION**"
                elif change.documented_reason:
                    detail += f" | Reason: {change.documented_reason}"
                lines.append(f"- {detail}")
            lines.append("")

        lines.append("## Follow-Up Instructions")
        lines.append("")
        if memory.follow_up_instructions:
            for instr in memory.follow_up_instructions:
                lines.append(f"- {render_field(instr)}")
        else:
            lines.append("**[MISSING — CLINICIAN REVIEW REQUIRED]**")
        lines.append("")

        lines.append("## Pending Results")
        lines.append("")
        if memory.pending_results:
            for pr in memory.pending_results:
                if isinstance(pr, PendingResult):
                    line = f"- **{pr.test_name}** — Status: {pr.status}"
                    if pr.collection_date:
                        line += f" | Collected: {pr.collection_date}"
                    lines.append(line)
                elif isinstance(pr, ExtractedField):
                    lines.append(f"- {render_field(pr)}")
        else:
            lines.append("No pending results at time of discharge.")
        lines.append("")

        lines.append("## Discharge Condition")
        lines.append("")
        if any(c.field_name == "discharge_condition" for c in memory.conflicts):
            matching = [c for c in memory.conflicts if c.field_name == "discharge_condition"]
            if matching:
                lines.append("**⚠ CONFLICT DETECTED:**")
                for candidate in matching[0].candidates:
                    src = candidate.source_doc_id or "Unknown source"
                    lines.append(f"- {candidate.value} *(Source: {src})*")
        else:
            lines.append(render_field(memory.discharge_condition))
        lines.append("")

        if memory.images:
            lines.append("---")
            lines.append("")
            lines.append("## Embedded Clinical Images")
            lines.append("")
            for img in memory.images:
                try:
                    abs_path = os.path.abspath(img.image_path)
                    abs_path = abs_path.replace("\\", "/")
                    file_url = f"file:///{abs_path}"
                    lines.append(f"![{img.source_doc_id}]({file_url})")
                    lines.append("")
                    lines.append(f"**AI Description:** {img.description}")
                    lines.append("")
                except Exception:
                    pass

        if memory.conflicts:
            lines.append("---")
            lines.append("")
            lines.append("## Conflicts Requiring Resolution")
            lines.append("")
            for conflict in memory.conflicts:
                lines.append(f"### {conflict.field_name}")
                for i, candidate in enumerate(conflict.candidates):
                    src = candidate.source_doc_id or "Unknown"
                    quote = candidate.source_quote or "No quote available"
                    lines.append(f"- **Value {i+1}:** {candidate.value}")
                    lines.append(f"  - Source: {src}")
                    lines.append(f"  - Quote: \"{quote}\"")
                lines.append(f"- **Resolution:** {conflict.resolution}")
                lines.append("")

        lines.append("---")
        lines.append("")
        lines.append(DRAFT_HEADER)
        lines.append("")

        return "\n".join(lines)

    def _render_json(self, memory: PatientWorkingMemory) -> str:
        data = memory.to_dict()
        data["_metadata"] = {
            "generated_at": datetime.now().isoformat(),
            "is_draft": True,
            "draft_notice": "FOR CLINICIAN REVIEW ONLY — NOT FOR CLINICAL USE AS-IS",
            "agent_steps": memory.step_count,
            "trace_file": f"trace_{memory.patient_id}.jsonl",
        }
        return json.dumps(data, indent=2, default=str)
