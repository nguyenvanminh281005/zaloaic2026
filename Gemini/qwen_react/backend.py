"""Real source-backed tools reused from the existing project; never read labels."""
import json
import uuid
from pathlib import Path


class BusinessBackend:
    def __init__(self, record, data_root, output_dir):
        from src.ingest import ingest_business
        from src.react_sql import SQLWorkspace
        from src.business_analysis_tool import BusinessAnalysisTool
        from src.temporal import SolarLunarCalendar
        user = next(m for m in reversed(record["messages"]) if m["role"] == "user")
        payload = json.loads(user["content"])
        self.context = payload["business_context"]
        question = {k: payload[k] for k in ("id", "question", "as_of_date")}
        question["business_id"] = self.context["business_id"]
        self.db = ingest_business(Path(data_root) / "data" / question["business_id"])
        self.directory = Path(output_dir) / uuid.uuid4().hex
        self.workspace = SQLWorkspace(self.db, self.directory)
        self.rulebook = (Path(data_root) / "rulebook.md").read_text(encoding="utf-8")
        self.analysis = BusinessAnalysisTool(self.db, question, self.rulebook,
                                             self.directory, SolarLunarCalendar(Path(data_root)/"calendar.csv"))

    def call(self, name, arguments):
        if name == "execute_sql":
            return self.workspace.execute(**arguments)
        if name == "analyze_business":
            return self.analysis.analyze_business(**arguments)
        if name == "lookup_rule":
            return lookup_rule(self.rulebook, arguments["rule_id"])
        raise ValueError(f"No implementation for tool {name}")

    def close(self):
        self.db.close()


def lookup_rule(rulebook, rule_id):
    from src.rulebook_index import RulebookIndex
    rules = {f"rule_{unit.uid:03d}": unit for unit in RulebookIndex(rulebook).units}
    unit = rules.get(rule_id)
    if unit is None:
        return {"ok": False, "error": "Unknown rule_id; use exact rule_XXX ID"}
    return {"ok": True, "rule_id": rule_id, "section": unit.section,
            "subsection": unit.subsection, "text": "\n".join(filter(None, [unit.header, unit.text]))}
