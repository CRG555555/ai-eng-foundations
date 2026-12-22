from typing import Annotated, Any, Literal, Self
from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    ValidationError,
    ValidationInfo,
    field_validator,
    model_validator,
)

# Live chunk IDs returned by DuckDB for the current user question
LIVE_CHUNKS = {"doc_101", "doc_205", "doc_309"}

# Example messy payload coming straight from the LLM
raw_llm_payload = {
    "response": {
        "answer": "Your invoice failed because the billing card expired last week.",
        "confidence": 0.72,
        "evidence_quote": "   N/A   ",
        "cited_chunks": ["doc_101", "doc_101"],
        "tags": " Billing, API, billing,  ",
        "escalate": False,
        "assigned_team": None,
    }
}


def _split_csv(v: Any) -> Any:
    return v.split(",") if isinstance(v, str) else v


def _clean_null(v: Any) -> Any:
    if isinstance(v, str) and v.strip().lower() in {
        "",
        "n/a",
        "none",
        "null",
        "unknown",
    }:
        return None
    return v


def _dedupe_lower(items: list[str]) -> list[str]:
    cleaned = list(dict.fromkeys(x.strip().lower() for x in items if x.strip()))
    if not cleaned:
        raise ValueError("Must contain at least one non-empty item")
    return cleaned


CategoryTags = Annotated[
    list[str], BeforeValidator(_split_csv), AfterValidator(_dedupe_lower)
]
NullableQuote = Annotated[str | None, BeforeValidator(_clean_null)]


class ValidateLLMResponse(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        hide_input_in_errors=True,
    )
    answer: str = Field(min_length=15)
    confidence: float = Field(ge=0.0, le=1.0)
    evidence_quote: NullableQuote = None
    cited_chunks: list[str] = Field(min_length=1)
    tags: CategoryTags
    escalate: bool = False
    assigned_team: Literal["billing", "security", "backend", "support"] | None = None

    # 1. Unwrap accidental single "response" envelope before field validation
    @model_validator(mode="before")
    @classmethod
    def unwrap_response_envelope(cls, data: Any) -> Any:
        if (
            isinstance(data, dict)
            and set(data.keys()) == {"response"}
            and isinstance(data["response"], dict)
        ):
            return data["response"]
        return data

    # 2. Deduplicate cited_chunks + verify against live runtime DuckDB chunks
    @field_validator("cited_chunks", mode="after")
    @classmethod
    def validate_and_dedupe_chunks(
        cls, chunks: list[str], info: ValidationInfo
    ) -> list[str]:
        unique_chunks = list(dict.fromkeys(c.strip() for c in chunks if c.strip()))
        if not unique_chunks:
            raise ValueError("cited_chunks must contain at least one valid chunk ID")

        if info.context and "valid_chunk_ids" in info.context:
            allowed = set(info.context["valid_chunk_ids"])
            hallucinated = [c for c in unique_chunks if c not in allowed]
            if hallucinated:
                raise ValueError(
                    f"Hallucinated chunk IDs not in context: {hallucinated}"
                )

        return unique_chunks

    # 3. Cross-field business rules
    @model_validator(mode="after")
    def check_cross_field_rules(self) -> Self:
        if self.confidence >= 0.85 and not self.evidence_quote:
            raise ValueError("evidence_quote is required when confidence >= 0.85")
        if self.escalate and not self.assigned_team:
            raise ValueError("assigned_team must be set when escalate=True")
        return self


if __name__ == "__main__":
    base_clean = raw_llm_payload["response"]

    tests = {
        # 1. Messy raw_llm_payload (wrapped in "response", "N/A" quote, dupe chunks, CSV tags) -> PASSES
        "test1_self_heal": raw_llm_payload,
        # 2. Hallucinated chunk ID against LIVE_CHUNKS -> FAILS
        "test2_fake_chunk": {
            **base_clean,
            "cited_chunks": ["doc_101", "doc_999"],
        },
        # 3. High confidence (0.94) + "N/A" evidence_quote -> FAILS
        "test3_high_conf_no_quote": {
            **base_clean,
            "confidence": 0.94,
            "evidence_quote": "N/A",
        },
        # 4. escalate=True with no assigned_team -> FAILS
        "test4_escalate_no_team": {
            **base_clean,
            "escalate": True,
            "assigned_team": None,
        },
        # 5. Blank/comma-only tags -> FAILS
        "test5_blank_tags": {
            **base_clean,
            "tags": " , , ",
        },
    }

    active_test = input(f"Enter test {list(tests.keys())} or 'all': ").strip()

    if active_test != "all" and active_test not in tests:
        print(f"Unknown test '{active_test}'.")
    else:
        to_run = (
            tests.items()
            if active_test == "all"
            else [(active_test, tests[active_test])]
        )
        for name, payload in to_run:
            print(f"\n--- Running: {name} ---")
            try:
                result = ValidateLLMResponse.model_validate(
                    payload,
                    context={"valid_chunk_ids": LIVE_CHUNKS},
                )
                print("PASSED (Self-Healed):", result.model_dump())
            except ValidationError as e:
                print(f"FAILED ({e.error_count()} error):")
                for err in e.errors(include_input=False):
                    print(f"  loc={err['loc']} | type={err['type']} | msg={err['msg']}")
