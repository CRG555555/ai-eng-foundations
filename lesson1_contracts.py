# Lesson-1: Contracts.py
from typing import Literal
from pydantic import ConfigDict, BaseModel, Field, SecretStr, ValidationError


class AffectedComponent(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    service_name: str = Field(
        min_length=2,
        max_length=50,
        description="abcd",
    )
    layer: Literal["frontend", "api", "database", "llm_pipeline"] = Field(
        description="Name of the impacted microservice or pipeline"
    )


class IncidentReport(BaseModel):
    model_config = ConfigDict(
        extra="forbid", str_strip_whitespace=True, hide_input_in_errors=True
    )
    incident_code: str = Field(
        pattern=r"^INC-\d{4}$",
        examples=["INC-2048"],
        description="incident code start with INC- then 4 digits ",
    )
    severity: int = Field(ge=1, le=5)
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="Model confidence score for this triage between 0.0 and 1.0",
    )
    category: Literal["outage", "latency", "data_bug", "security"]
    components: list[AffectedComponent] = Field(min_length=1)
    root_cause_hypothesis: str | None
    tags: list[str] = Field(default_factory=list)
    chain_of_thought: str = Field(exclude=True)
    reporter_api_token: SecretStr = Field(repr=False)


if __name__ == "__main__":
    base_valid = {
        "incident_code": "  INC-7777 ",
        "severity": 1,
        "category": "data_bug",
        "components": [{"service_name": "Data pipeline", "layer": "llm_pipeline"}],
        "root_cause_hypothesis": "There is some leakage in the data flow",
        "tags": ["Working on.."],
        "chain_of_thought": "Maybe this is the misatake ingestion",
        "reporter_api_token": "Re-1112-pr",
    }

    tests = {
        # Test 1: Valid Report
        "valid_test": {**base_valid},
        # Test 2: Hallucination Key
        "test_2": {
            **base_valid,
            "ai_guess": "maybe",
        },
        # Test 3: Broken Regex + Out-of Range
        "test_3": {**base_valid, "incident_code": "BUG-99", "confidence": 6},
        # Test 4: Empty Nested List + Missing Nullable Key
        "test_4": {
            k: v
            for k, v in base_valid.items()
            if k != "root_cause_hypothesis"  # Omit required-nullable key completely
        }
        | {"components": []},
        # Test 5: Privacy check (bad secret/sensitive input shouldn't leak in str(e))
        "test_5": {
            **base_valid,
            "incident_code": "SENSITIVE-PII-LEAK-9999",
        },
    }

    # Here is the test you want to write
    active_test = input("Enter the test you want to run:").strip()
    if active_test != "all" and active_test not in tests:
        raise SystemExit(
            f"Unknown test '{active_test}'. Choose from: all {','.join(tests)}"
        )
    to_run = (
        tests.items() if active_test == "all" else [(active_test, tests[active_test])]
    )
    for name, payload in to_run:
        print(f"\n --- Running :{name}---")
        try:
            report = IncidentReport(**payload)
            print("Passed:", report.model_dump())
        except ValidationError as e:
            print("Failed:", e.errors())
            if name == "test5":
                print("str(e) privacy check:\n", str(e))
