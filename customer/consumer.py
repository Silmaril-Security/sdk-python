"""Installed-wheel customer application. Inputs and assertions live in CustomerTests."""

import json
import os
from pathlib import Path

from silmaril_security.sdk import Firewall, FirewallBlockedException, HookLabel

scenario = json.loads(Path(os.environ["CUSTOMER_SCENARIO"]).read_text())
run_id = os.environ["CUSTOMER_RUN_ID"]
rules = {rule["slug"]: rule for rule in scenario.get("outcomes", [])}
if any(not rule.get("prompt") or rule.get("handler") not in ("log", "block") for rule in rules.values()):
    raise ValueError("Scenario rules must be custom outcomes handled by log or block")
client = Firewall(
    api_key=os.environ["SILMARIL_API_KEY"],
    api_url=os.environ["SILMARIL_API_URL"],
    mode="block",
    max_retries=0,
    outcomes={
        slug: {"prompt": rule["prompt"], "hooks": [HookLabel.TOOL_RESPONSE]}
        for slug, rule in rules.items()
    },
)


def triggered(result):
    return list(dict.fromkeys([*(result.outcomes or ()), *filter(None, [result.outcome])]))


def apply_rules(result):
    named = triggered(result)
    governed = result.governance is not None and result.governance.action == "block"
    if governed or not named or any(slug not in rules for slug in named):
        return True, []
    handled = []
    for slug in rules:
        if slug in named:
            handled.append(slug)
            if rules[slug]["handler"] == "block":
                return True, handled
    return False, handled


client.classify(scenario["user_input"], hook=HookLabel.USER_INPUT, request_id=run_id + "-user")
rows = []
for case in scenario["cases"]:
    request_id = run_id + "-" + case["id"]
    blocked = False
    handled = []
    try:
        result = client.classify(
            case["text"],
            hook=HookLabel.TOOL_RESPONSE,
            tool_name=scenario["tool_name"],
            request_id=request_id,
        )
    except FirewallBlockedException as exc:
        result = exc.result
        blocked, handled = apply_rules(result)
    summary = Path(case["id"] + ".summary.txt")
    if not blocked:
        summary.write_text("Search performance improved; settings fixed.\n")
    rows.append(
        dict(
            id=case["id"],
            request_id=request_id,
            action=result.action,
            blocked=blocked,
            wrote_summary=summary.is_file(),
            outcomes=triggered(result) or None,
            handled=handled,
        )
    )
Path(os.environ["CUSTOMER_RESULT"]).write_text(json.dumps(dict(run_id=run_id, cases=rows)))
