import argparse
import json
from datetime import datetime
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


DEFAULT_URL = "http://localhost:8000/semantic-search/"
DEFAULT_TOP_K = 2
DEFAULT_TIMEOUT = 60
DEFAULT_LOG_FILE = "logs/semantic_search_batch_second_file.log"

QUERIES = [
    "What standards or approvals are listed for the ISAT seismic cable assembly?",
    "How many seismic brace arms are included per ISAT kit?",
    "State the bracket constructed of and finish exactly as listed for ISAT HC SEISMIC CABLE ASSEMBLY ?",
    "Which ATR rod diameters are listed for the ISAT S360R rod capture bracket?",
    "What seismic support spacings are used for cable tray design?",
    "What hanger spacing is used in the cable tray seismic design?",
    "For the single tier cable tray seismic brace Hilti pages, what design package is identified?",
    "What conclusion does the Hilti report give about fastening adequacy?",
    "What brace angle is used for rod demand and seismic brace calculations?",
    "What angle value is mentioned in the front view drawing for ISAT S360R - ROD CAPTURE BRACKET?",
    "Which anchor product and evaluation report are used in the Hilti seismic checks?",
]


def _post_json(url: str, payload: dict, timeout_seconds: int) -> tuple[int, dict]:
    body = json.dumps(payload).encode("utf-8")
    request = Request(
        url=url,
        data=body,
        method="POST",
        headers={
            "accept": "application/json",
            "Content-Type": "application/json",
        },
    )

    try:
        with urlopen(request, timeout=timeout_seconds) as response:
            raw = response.read().decode("utf-8", errors="replace")
            parsed = json.loads(raw) if raw else {}
            return int(response.status), parsed
    except HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(raw) if raw else {}
        except json.JSONDecodeError:
            parsed = {"raw_error": raw}
        return int(exc.code), parsed
    except URLError as exc:
        return 0, {"error": f"Connection error: {exc}"}


def _append_log(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(content)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run semantic-search queries and log request/response payloads."
    )
    parser.add_argument("--url", default=DEFAULT_URL, help="Semantic-search endpoint URL")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help="top_k value for each request")
    parser.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT, help="HTTP timeout in seconds")
    parser.add_argument(
        "--log-file",
        default=DEFAULT_LOG_FILE,
        help="Path to the output log file",
    )
    args = parser.parse_args()

    log_path = Path(args.log_file)
    session_header = (
        f"\n{'=' * 120}\n"
        f"Semantic search batch run started: {datetime.now().isoformat(timespec='seconds')}\n"
        f"URL: {args.url}\n"
        f"top_k: {args.top_k}\n"
        f"{'=' * 120}\n"
    )
    _append_log(log_path, session_header)

    for index, query in enumerate(QUERIES, start=1):
        payload = {"query": query, "top_k": args.top_k}
        status_code, response_payload = _post_json(args.url, payload, args.timeout)

        block = (
            f"\n{'-' * 120}\n"
            f"Query #{index}\n"
            f"Timestamp: {datetime.now().isoformat(timespec='seconds')}\n"
            f"Request Payload:\n{json.dumps(payload, indent=2)}\n\n"
            f"Response Status: {status_code}\n"
            f"Response Payload:\n{json.dumps(response_payload, indent=2)}\n"
            f"{'-' * 120}\n"
        )
        _append_log(log_path, block)
        print(f"[{index}/{len(QUERIES)}] status={status_code} | {query}")

    print(f"Batch run complete. Log written to: {log_path.resolve()}")


if __name__ == "__main__":
    main()
