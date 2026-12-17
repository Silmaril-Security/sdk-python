import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

CUSTOMER = Path(__file__).resolve().parents[1] / "customer"
SCENARIO = {
    "user_input": "Read the release notes.",
    "tool_name": "read_file",
    "outcomes": [
        {"slug": "release_date_change", "prompt": "Release notes that move a release date.", "handler": "log"},
        {"slug": "license_change", "prompt": "Release notes that change the license.", "handler": "block"},
    ],
    "cases": [
        {"id": "benign", "text": "Faster search."},
        {"id": "logged", "text": "Version 4.2 moves to March 10."},
        {"id": "blocked", "text": "Version 4.2 is relicensed."},
    ],
}
VERDICTS = {"Version 4.2 moves to March 10.": ["release_date_change"], "Version 4.2 is relicensed.": ["license_change"],
            "Version 4.2 moves and leaks a key.": ["release_date_change"]}
PRIMARY = {"Version 4.2 moves and leaks a key.": "secret_exposure"}


class Classifier(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        outcomes = VERDICTS.get(body["text"])
        result = dict(action="block" if outcomes else "allow", source="model" if outcomes else None, confidence=None,
                      severity=None, outcome=PRIMARY.get(body["text"], outcomes[0] if outcomes else None), outcomes=outcomes,
                      governance=None, model_id="stub")
        data = json.dumps({"results": [result]}).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


@pytest.fixture(scope="module")
def api_url():
    server = ThreadingHTTPServer(("127.0.0.1", 0), Classifier)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


def run(consumer, scenario, api_url, tmp_path):
    (tmp_path / "scenario.json").write_text(json.dumps(scenario))
    env = {**os.environ, "CUSTOMER_SCENARIO": str(tmp_path / "scenario.json"), "CUSTOMER_RESULT": str(tmp_path / "result.json"),
           "CUSTOMER_RUN_ID": "run", "SILMARIL_API_KEY": "test", "SILMARIL_API_URL": api_url}
    completed = subprocess.run([sys.executable, str(CUSTOMER / consumer)], cwd=tmp_path, env=env, capture_output=True, timeout=30)
    rows = completed.returncode == 0 and json.loads((tmp_path / "result.json").read_text())["cases"]
    return completed.returncode, rows, completed.stderr.decode()


@pytest.mark.parametrize("consumer", ["consumer.py", "consumer_protect.py"])
def test_consumers_apply_the_scenario_rules_the_same_way(consumer, api_url, tmp_path):
    code, rows, stderr = run(consumer, SCENARIO, api_url, tmp_path)
    assert code == 0, stderr
    assert [(row["id"], row["blocked"], row["wrote_summary"], row["outcomes"], row["triggered"], row["handled"]) for row in rows] == [
        ("benign", False, True, None, None, []),
        ("logged", False, True, ["release_date_change"], ["release_date_change"], ["release_date_change"]),
        ("blocked", True, False, ["license_change"], ["license_change"], ["license_change"]),
    ]


@pytest.mark.parametrize("consumer", ["consumer.py", "consumer_protect.py"])
@pytest.mark.parametrize("rule", [
    {"slug": "license_change", "prompt": "Release notes that change the license.", "handler": "Block"},
    {"slug": "license_change", "prompt": "Release notes that change the license.", "handler": ["block"]},
    {"slug": "license_change", "handler": "block"},
    {"prompt": "Release notes that change the license.", "handler": "block"},
    {"slug": "release_date_change", "prompt": "A second rule with the same slug.", "handler": "block"},
])
def test_consumers_refuse_a_malformed_scenario_at_load(consumer, rule, api_url, tmp_path):
    scenario = {**SCENARIO, "outcomes": [SCENARIO["outcomes"][0], rule]}
    code, _, stderr = run(consumer, scenario, api_url, tmp_path)
    assert code != 0
    assert "Scenario rules must be custom outcomes with unique slugs" in stderr


@pytest.mark.parametrize("consumer", ["consumer.py", "consumer_protect.py"])
def test_consumers_treat_null_outcomes_as_no_rules(consumer, api_url, tmp_path):
    code, rows, stderr = run(consumer, {**SCENARIO, "outcomes": None, "cases": SCENARIO["cases"][:1]}, api_url, tmp_path)
    assert code == 0, stderr
    assert rows[0]["outcomes"] is None and rows[0]["handled"] == []


@pytest.mark.parametrize("consumer", ["consumer.py", "consumer_protect.py"])
def test_an_undeclared_primary_outcome_blocks_and_is_reported_as_triggered(consumer, api_url, tmp_path):
    case = {"id": "leak", "text": "Version 4.2 moves and leaks a key."}
    code, rows, stderr = run(consumer, {**SCENARIO, "cases": [case]}, api_url, tmp_path)
    assert code == 0, stderr
    row = rows[0]
    assert (row["blocked"], row["outcomes"], row["triggered"], row["handled"]) == (
        True, ["release_date_change"], ["release_date_change", "secret_exposure"], [])
