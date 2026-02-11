from collections.abc import Iterable

import pytest
from fastapi.testclient import TestClient

from app.core.database import DBSession
from app.main import app
from app.models.document import Document


TEST_CASES = [
    {
        "query": "What are the load rating requirements for ladder-type cable trays used in electrical installations?",
        "expected_answers": ["class 20c", "200-pound"],
    },
    {
        "query": "What is the Material and Finish for ladder-type cable trays ?",
        "expected_answers": [
            "Electrical Installations: Copper free aluminum; b. Communications Installations: Aluminum."
        ],
    },
    {
        "query": "What is the maximum support spacing for cable tray installation?",
        "expected_answers": ["8 feet"],
    },
    {
        "query": "How often should cable tray systems be bonded to the power system ground?",
        "expected_answers": ["every 50 feet"],
    },
    {
        "query": "Which NEMA standards are referenced for cable trays?",
        "expected_answers": ["NEMA VE1 and NEMA VE2"],
    },
    {
        "query": "What section governs if there is a conflict for electrical cable tray requirements?",
        "expected_answers": ["Section 26 05 26 Grounding and Bonding for Electrical Systems"],
    },
    {
        "query": "What is the rung spacing for ladder-type electrical installations?",
        "expected_answers": ["9 inches on center"],
    },
    {
        "query": "What is the required access space above tray for ?",
        "expected_answers": ["812 inches"],
    },
    {
        "query": "Which manufacturers are acceptable for cable trays?",
        "expected_answers": [
            "mp husky",
            "cooper technologies",
            "cope",
            "b-line systems",
        ],
    },
]


def _normalize(value: str) -> str:
    return " ".join(value.lower().split())


def _missing_expected(expected: Iterable[str], corpus: str) -> list[str]:
    normalized_corpus = _normalize(corpus)
    return [item for item in expected if _normalize(item) not in normalized_corpus]


@pytest.fixture(scope="module")
def client() -> TestClient:
    return TestClient(app)


@pytest.fixture(scope="module", autouse=True)
def ensure_spec_is_ingested() -> None:
    db = DBSession()
    try:
        spec_document = (
            db.query(Document)
            .filter(Document.source_path.ilike("%26 05 36%"))
            .first()
        )
        if not spec_document:
            pytest.skip(
                "Specification 26 05 36 is not ingested yet. "
                "Run the ingestion pipeline before running this suite."
            )
    finally:
        db.close()


@pytest.mark.parametrize("case", TEST_CASES, ids=[f"user_qa_{i+1}" for i in range(len(TEST_CASES))])
def test_semantic_search_user_queries(client: TestClient, case: dict) -> None:
    response = client.post(
        "/semantic-search/",
        json={
            "query": case["query"],
            "top_k": 5,
        },
    )
    assert response.status_code == 200

    payload = response.json()
    assert payload["query"] == case["query"]
    assert payload["answer"], "Expected a synthesized top-level answer."
    assert payload["references"], "Expected reference evidence entries."

    answer_blob = payload["answer"] + " " + " ".join(
        reference["excerpt"] for reference in payload["references"]
    )
    missing = _missing_expected(case["expected_answers"], answer_blob)
    assert not missing, (
        f"Expected answers missing for query: {case['query']}. "
        f"Missing: {missing}. Payload: {payload}"
    )
