from collections.abc import Iterable

import pytest
from fastapi.testclient import TestClient

from app.core.database import DBSession
from app.main import app
from app.models.document import Document


TEST_CASES = [
    {
        "query": "What are the material and load rating requirements for ladder-type cable trays used in electrical installations?",
        "expected_terms": ["class 20c", "200-pound", "copper free aluminum"],
        "min_hits": 2,
    },
    {
        "query": "What is the maximum support spacing for cable tray installation?",
        "expected_terms": ["feet maximum", "support cable tray at each connection point"],
        "min_hits": 1,
    },
    {
        "query": "How often should cable tray systems be bonded to the power system ground?",
        "expected_terms": ["every 50 feet"],
        "min_hits": 1,
    },
    {
        "query": "Which NEMA standards are referenced for cable trays?",
        "expected_terms": ["nema ve 1", "nema ve 2"],
        "min_hits": 2,
    },
    {
        "query": "What section governs if there is a conflict for electrical cable tray requirements?",
        "expected_terms": ["this section govern"],
        "min_hits": 1,
    },
    {
        "query": "What is the rung spacing for ladder-type electrical installations?",
        "expected_terms": ["9 inches on center"],
        "min_hits": 1,
    },
    {
        "query": "What is the required access space above tray?",
        "expected_terms": ["inches above tray"],
        "min_hits": 1,
    },
    {
        "query": "Which manufacturers are acceptable for cable trays?",
        "expected_terms": ["mp husky", "cooper", "cope", "b-line"],
        "min_hits": 4,
    },
]


DRAWING_TEST_CASES = [
    {
        "query": "What standards or approvals are listed for the ISAT seismic cable assembly?",
        "expected_terms": ["fm1950", "asce-7", "oshpd", "hcai"],
        "min_hits": 2,
    },
    {
        "query": "State the bracket material and finish exactly as listed: Brackets Constructed of A36 Low Carbon Steel; Finish ASTMB633 SC3-Type II Zinc Coating.",
        "expected_terms": ["brackets constructed", "a36 low carbon steel"],
        "min_hits": 2,
    },
    {
        "query": "How many seismic brace arms are included per ISAT kit?",
        "expected_terms": ["each kit", "4 seismic brace arms"],
        "min_hits": 1,
    },
    {
        "query": "What rod diameters are shown for the ISAT rod capture brackets?",
        "expected_terms": ["rod capture bracket", "rod dia", "3/8", "5/8"],
        "min_hits": 3,
    },
    {
        "query": "What seismic support spacings are used for cable tray design?",
        "expected_terms": ["transverse seismic support spacing", "12 ft", "longitudinal seismic support spacing"],
        "min_hits": 2,
    },
    {
        "query": "What hanger spacing is used in the cable tray seismic design?",
        "expected_terms": ["hanger spacing", "6 ft"],
        "min_hits": 2,
    },
    {
        "query": "For the single tier cable tray seismic brace Hilti pages, what design package is identified?",
        "expected_terms": ["single tier cable tray seismic brace", "hilti", "design"],
        "min_hits": 2,
    },
    {
        "query": "What conclusion does the Hilti report give about fastening adequacy?",
        "expected_terms": ["fastening meets the design criteria"],
        "min_hits": 1,
    },
]


DRAWING_DETAIL_TEST_CASES = [
    {
        "query": "What are the transverse and longitudinal seismic support spacings in the cable tray design sheet?",
        "expected_terms": [
            "transverse seismic support spacing",
            "longitudinal seismic support spacing",
            "12 ft",
        ],
        "min_hits": 2,
    },
    {
        "query": "What hanger spacing is specified in the design calculations for cable tray?",
        "expected_terms": ["hanger spacing", "6 ft"],
        "min_hits": 2,
    },
    {
        "query": "What brace angle is used for rod demand and seismic brace calculations?",
        "expected_terms": ["brace angle", "45"],
        "min_hits": 2,
    },
    {
        "query": "For the single tier cable tray seismic brace Hilti report, what are the governing tension and shear anchor loads and max utilization?",
        "expected_terms": ["single tier cable tray seismic brace", "1,873", "55", "ok"],
        "min_hits": 3,
    },
    {
        "query": "For single tier cable tray seismic vertical support, what tension load and max utilization are reported?",
        "expected_terms": ["single tier cable tray seismic vertical support", "1907", "51", "ok"],
        "min_hits": 3,
    },
    {
        "query": "For double tier cable tray seismic vertical support, what tension load and max utilization are reported?",
        "expected_terms": ["double tier cable tray seismic vertical support", "3814", "75", "ok"],
        "min_hits": 3,
    },
    {
        "query": "Which anchor product and evaluation report are used in the Hilti seismic checks?",
        "expected_terms": ["kwik bolt tz2", "esr-4266"],
        "min_hits": 2,
    },
]


def _normalize(value: str) -> str:
    return " ".join(value.lower().split())


def _hits(expected_terms: Iterable[str], corpus: str) -> list[str]:
    normalized_corpus = _normalize(corpus)
    return [term for term in expected_terms if _normalize(term) in normalized_corpus]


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


@pytest.fixture(scope="module", autouse=True)
def ensure_drawing_is_ingested() -> None:
    db = DBSession()
    try:
        drawing_document = (
            db.query(Document)
            .filter(Document.source_path.ilike("%RD-03b%"))
            .first()
        )
        if not drawing_document:
            pytest.skip(
                "05 43 00 - LAB - RD-03b - Cable Tray Support Detail is not ingested yet. "
                "Run the ingestion pipeline before running this suite."
            )
    finally:
        db.close()


@pytest.mark.parametrize("case", TEST_CASES, ids=[f"qa_{i+1}" for i in range(len(TEST_CASES))])
def test_semantic_search_answers_from_specification(client: TestClient, case: dict) -> None:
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
    matched_terms = _hits(case["expected_terms"], answer_blob)
    assert len(matched_terms) >= case["min_hits"], (
        f"Expected >= {case['min_hits']} hits for query: {case['query']}. "
        f"Matched terms: {matched_terms}. References: {payload['references']}"
    )


@pytest.mark.parametrize(
    "case",
    DRAWING_TEST_CASES,
    ids=[f"drawing_qa_{i+1}" for i in range(len(DRAWING_TEST_CASES))],
)
def test_semantic_search_answers_from_cable_tray_support_drawing(
    client: TestClient,
    case: dict,
) -> None:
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
    matched_terms = _hits(case["expected_terms"], answer_blob)
    assert len(matched_terms) >= case["min_hits"], (
        f"Expected >= {case['min_hits']} hits for query: {case['query']}. "
        f"Matched terms: {matched_terms}. References: {payload['references']}"
    )


@pytest.mark.parametrize(
    "case",
    DRAWING_DETAIL_TEST_CASES,
    ids=[f"drawing_detail_qa_{i+1}" for i in range(len(DRAWING_DETAIL_TEST_CASES))],
)
def test_semantic_search_answers_from_drawing_detail_design_checks(
    client: TestClient,
    case: dict,
) -> None:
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
    matched_terms = _hits(case["expected_terms"], answer_blob)
    assert len(matched_terms) >= case["min_hits"], (
        f"Expected >= {case['min_hits']} hits for query: {case['query']}. "
        f"Matched terms: {matched_terms}. References: {payload['references']}"
    )


def test_manufacturer_query_returns_grounded_answer_and_references(client: TestClient) -> None:
    response = client.post(
        "/semantic-search/",
        json={
            "query": "Which manufacturers are acceptable for cable trays?",
            "top_k": 5,
        },
    )
    assert response.status_code == 200
    payload = response.json()

    assert payload["answer"]
    assert payload["references"]
    assert len(payload["references"]) >= 1

    normalized_answer = " ".join(payload["answer"].lower().split())
    for expected in ["mp husky", "cooper", "cope", "b-line"]:
        assert expected in normalized_answer


def test_anchor_product_query_returns_consolidated_answer(client: TestClient) -> None:
    response = client.post(
        "/semantic-search/",
        json={
            "query": "Which anchor product and evaluation report are used in the Hilti seismic checks?",
            "top_k": 5,
        },
    )
    assert response.status_code == 200
    payload = response.json()

    assert payload["answer"]
    assert payload["references"]
    assert len(payload["references"]) >= 1

    normalized_answer = " ".join(payload["answer"].lower().split())
    assert "kwik bolt tz2" in normalized_answer
    assert "esr-4266" in normalized_answer
    # Guard against prior noisy concatenation behavior.
    assert normalized_answer.count("anchor type and diameter") <= 2
