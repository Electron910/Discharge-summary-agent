import json
import os
from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import Optional, Any


@dataclass
class TraceEvent:
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    step_n: int = 0
    phase: str = ""
    reasoning: str = ""
    action_taken: str = ""
    tool_called: Optional[str] = None
    tool_inputs: Optional[dict] = None
    tool_result: Optional[Any] = None
    flags_raised: list = field(default_factory=list)
    next_action_decision: str = ""
    error: Optional[str] = None
    duration_ms: Optional[float] = None

    def to_dict(self) -> dict:
        d = {
            "timestamp": self.timestamp,
            "step": self.step_n,
            "phase": self.phase,
            "reasoning": self.reasoning,
            "action": self.action_taken,
        }
        if self.tool_called:
            d["tool_called"] = self.tool_called
        if self.tool_inputs:
            d["tool_inputs"] = self.tool_inputs
        if self.tool_result is not None:
            d["tool_result"] = self.tool_result
        if self.flags_raised:
            d["flags_raised"] = self.flags_raised
        if self.next_action_decision:
            d["next_decision"] = self.next_action_decision
        if self.error:
            d["error"] = self.error
        if self.duration_ms is not None:
            d["duration_ms"] = self.duration_ms
        return d


class TraceLogger:
    def __init__(self, patient_id: str, output_dir: str):
        self.patient_id = patient_id
        self.output_dir = output_dir
        self.events: list[TraceEvent] = []
        os.makedirs(output_dir, exist_ok=True)
        self.jsonl_path = os.path.join(output_dir, f"trace_{patient_id}.jsonl")
        self.summary_path = os.path.join(output_dir, f"trace_{patient_id}_summary.md")

    def log_event(self, event: TraceEvent):
        self.events.append(event)
        self._append_jsonl(event)
        self._print_event(event)

    def _append_jsonl(self, event: TraceEvent):
        with open(self.jsonl_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(event.to_dict(), default=str) + "\n")

    def _print_event(self, event: TraceEvent):
        print(f"\n{'='*60}")
        print(f"STEP {event.step_n} | {event.phase} | {event.timestamp}")
        print(f"{'='*60}")
        if event.reasoning:
            print(f"  Reasoning: {event.reasoning[:200]}")
        print(f"  Action: {event.action_taken}")
        if event.tool_called:
            print(f"  Tool: {event.tool_called}")
        if event.flags_raised:
            print(f"  Flags: {event.flags_raised}")
        if event.error:
            print(f"  ERROR: {event.error}")
        if event.next_action_decision:
            print(f"  Next: {event.next_action_decision}")

    def flush(self):
        self.generate_human_summary()

    def generate_human_summary(self) -> str:
        lines = []
        lines.append(f"# Agent Trace Summary — Patient {self.patient_id}")
        lines.append(f"")
        lines.append(f"**Total Steps:** {len(self.events)}")
        lines.append(f"**Generated:** {datetime.now().isoformat()}")
        lines.append("")

        tool_calls = [e for e in self.events if e.tool_called]
        flags = []
        for e in self.events:
            flags.extend(e.flags_raised)
        errors = [e for e in self.events if e.error]

        lines.append(f"## Overview")
        lines.append(f"- Tool calls made: {len(tool_calls)}")
        lines.append(f"- Flags raised: {len(flags)}")
        lines.append(f"- Errors encountered: {len(errors)}")
        lines.append("")

        lines.append(f"## Step-by-Step Trace")
        lines.append("")

        for event in self.events:
            lines.append(f"### Step {event.step_n}: {event.phase}")
            lines.append(f"**Time:** {event.timestamp}")
            if event.reasoning:
                lines.append(f"")
                lines.append(f"**Reasoning:** {event.reasoning}")
            lines.append(f"")
            lines.append(f"**Action:** {event.action_taken}")
            if event.tool_called:
                lines.append(f"")
                lines.append(f"**Tool Called:** `{event.tool_called}`")
                if event.tool_inputs:
                    inputs_str = json.dumps(event.tool_inputs, default=str, indent=2)
                    if len(inputs_str) > 500:
                        inputs_str = inputs_str[:500] + "..."
                    lines.append(f"```json")
                    lines.append(inputs_str)
                    lines.append(f"```")
                if event.tool_result is not None:
                    result_str = json.dumps(event.tool_result, default=str, indent=2)
                    if len(result_str) > 500:
                        result_str = result_str[:500] + "..."
                    lines.append(f"**Result:**")
                    lines.append(f"```json")
                    lines.append(result_str)
                    lines.append(f"```")
            if event.flags_raised:
                lines.append(f"")
                lines.append(f"**⚠ Flags Raised:**")
                for flag in event.flags_raised:
                    lines.append(f"- {flag}")
            if event.error:
                lines.append(f"")
                lines.append(f"**❌ Error:** {event.error}")
            if event.next_action_decision:
                lines.append(f"")
                lines.append(f"**Next Decision:** {event.next_action_decision}")
            lines.append("")
            lines.append("---")
            lines.append("")

        if flags:
            lines.append(f"## All Flags Raised")
            lines.append("")
            for i, flag in enumerate(flags, 1):
                lines.append(f"{i}. {flag}")
            lines.append("")

        if errors:
            lines.append(f"## Errors Encountered")
            lines.append("")
            for e in errors:
                lines.append(f"- Step {e.step_n}: {e.error}")
            lines.append("")

        summary_text = "\n".join(lines)
        with open(self.summary_path, "w", encoding="utf-8") as f:
            f.write(summary_text)
        return summary_text
