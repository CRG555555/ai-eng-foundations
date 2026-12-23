import json
from datetime import datetime, timezone
from typing import Annotated, Literal

import duckdb
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError
from pydantic.json_schema import SkipJsonSchema

# --- Incoming simulated LLM payloads ---
RAW_AGENT_BATCH_JSON = """
[
  {
    "tool": "query_kb",
    "query": "  duckdb cosine similarity index  ",
    "topK": 4,
    "internal_thought": "User is asking about vector retrieval performance."
  },
  {
    "tool": "create_escalation",
    "ticketCode": "  TKT-8842  ",
    "team": "security",
    "severity": 5,
    "internal_thought": "Possible unauthorized token reuse detected."
  }
]
"""

BAD_TOOL_JSON = (
    '{"tool": "create_escalation", "ticketCode": "BAD-1", '
    '"team": "security", "severity": 5, "internal_thought": "oops"}'
)
TRUNCATED_JSON = '[{"tool": "query_kb", "query": "broken stream'


# --- Shared Base Config for Both Agent Tools ---
TOOL_CONFIG = ConfigDict(
    extra="forbid",  # Reject hallucinated keys
    str_strip_whitespace=True,  # Trim sloppy LLM spaces before regex/length checks
    hide_input_in_errors=True,  # Keep raw bad inputs out of str(e) logs
    populate_by_name=True,  # Accept BOTH camelCase alias AND snake_case Python name
)


class QueryKBTool(BaseModel):
    model_config = TOOL_CONFIG

    tool: Literal["query_kb"]
    query: str = Field(
        min_length=3, description="Search query for DuckDB knowledge base."
    )
    top_k: int = Field(default=5, ge=1, le=20, alias="topK")
    # exclude=True -> stays in Python memory for debugging, auto-stripped on model_dump*()
    internal_thought: str = Field(exclude=True)
    # SkipJsonSchema -> hidden from LLM JSON Schema, auto-filled by Python backend
    ingested_at: SkipJsonSchema[datetime] = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )


class CreateEscalationTool(BaseModel):
    model_config = TOOL_CONFIG

    tool: Literal["create_escalation"]
    ticket_code: str = Field(pattern=r"^TKT-\d{4}$", alias="ticketCode")
    team: Literal["security", "billing", "sre"]
    severity: int = Field(ge=1, le=5)
    internal_thought: str = Field(exclude=True)
    ingested_at: SkipJsonSchema[datetime] = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )


# --- Discriminated Union + Reusable Module-Level TypeAdapters ---
# discriminator="tool" -> O(1) routing + clean errors tied ONLY to the matched tool
AgentAction = Annotated[
    QueryKBTool | CreateEscalationTool,
    Field(discriminator="tool"),
]

# Build TypeAdapters ONCE at module level (fast Rust schema compiled once)
action_adapter = TypeAdapter(AgentAction)
batch_adapter = TypeAdapter(list[AgentAction])


if __name__ == "__main__":
    # 1️⃣ SCHEMA CHECK: Verify SkipJsonSchema hid 'ingested_at' from the LLM blueprint
    schema_str = json.dumps(batch_adapter.json_schema(), indent=2)
    assert "ingested_at" not in schema_str, "LLM should NOT see internal ingested_at!"
    print("✅ 1. JSON Schema verified ('ingested_at' hidden from LLM)")

    # 2️⃣ HAPPY PATH: Raw JSON -> Rust Validation -> JSONL + DuckDB
    # Notice: NO json.loads() — Rust parses & validates the whole mixed array in one pass
    actions = batch_adapter.validate_json(RAW_AGENT_BATCH_JSON)

    assert isinstance(actions[0], QueryKBTool)
    assert isinstance(actions[1], CreateEscalationTool)
    assert actions[0].query == "duckdb cosine similarity index"
    assert actions[1].ticket_code == "TKT-8842"
    print(
        f"✅ 2. Parsed {len(actions)} typed actions in Rust:",
        [type(a).__name__ for a in actions],
    )

    # Export JSONL lines (by_alias=True keeps topK/ticketCode; internal_thought auto-excluded)
    jsonl_lines = [a.model_dump_json(by_alias=True) for a in actions]
    for line in jsonl_lines:
        assert "internal_thought" not in line
        print("   JSONL:", line)

    # Export JSON-safe dicts (mode="json" converts datetime -> ISO string cleanly) & load into DuckDB
    dumped_dicts = batch_adapter.dump_python(actions, mode="json")
    con = duckdb.connect(":memory:")
    con.execute("""
        CREATE TABLE agent_audit_log (
            tool VARCHAR,
            payload_json VARCHAR,
            ingested_at TIMESTAMPTZ
        )
    """)
    rows = [
        (d["tool"], line, d["ingested_at"])
        for d, line in zip(dumped_dicts, jsonl_lines)
    ]
    con.executemany("INSERT INTO agent_audit_log VALUES (?, ?, ?)", rows)
    print("   DuckDB rows:", con.execute("SELECT * FROM agent_audit_log").fetchall())

    # 3️⃣ TARGETED UNION ERROR: Fails ONLY on CreateEscalationTool, zero noise from QueryKBTool
    print("\n--- 3. Targeted Union Error ---")
    try:
        action_adapter.validate_json(BAD_TOOL_JSON)
    except ValidationError as e:
        print(e.errors(include_input=False, include_url=False))

    # 4️⃣ TRUNCATED STREAM SAFETY: Broken LLM JSON caught as a normal ValidationError
    print("\n--- 4. Truncated Stream Error ---")
    try:
        batch_adapter.validate_json(TRUNCATED_JSON)
    except ValidationError as e:
        print(e.errors(include_input=False, include_url=False))
