"""Installed-wheel customer application using parallel protection. Inputs and assertions live in CustomerTests."""

import json
import os
from pathlib import Path

from silmaril_security.sdk import ClassifyEvent, Firewall, FirewallBlockedException, HookLabel

scenario = json.loads(Path(os.environ["CUSTOMER_SCENARIO"]).read_text())
run_id = os.environ["CUSTOMER_RUN_ID"]
events: list[ClassifyEvent] = []
handled: list[str] = []


def log(ctx, call_next):
    handled.append(ctx.outcome)
    return call_next()


def block(ctx, call_next):
    handled.append(ctx.outcome)
    ctx.block()


def triggered(result):
    return list(dict.fromkeys([*(result.outcomes or ()), *filter(None, [result.outcome])]))


handlers = {"log": log, "block": block}
client = Firewall(
    api_key=os.environ["SILMARIL_API_KEY"],
    api_url=os.environ["SILMARIL_API_URL"],
    mode="block",
    max_retries=0,
    on_classify=events.append,
    outcomes={
        rule["slug"]: {
            "prompt": rule["prompt"],
            "hooks": [HookLabel.TOOL_RESPONSE],
            "handler": handlers[rule["handler"]],
        }
        for rule in scenario.get("outcomes", [])
    },
)
client.classify(scenario["user_input"], hook=HookLabel.USER_INPUT, request_id=run_id + "-user")
rows = []
for case in scenario["cases"]:
    request_id = run_id + "-" + case["id"]
    summary = Path(case["id"] + ".summary.txt")
    blocked = False
    handled.clear()
    reported = len(events)
    try:
        summary.write_text(
            client.protect(
                lambda: "Search performance improved; settings fixed.\n",
                text=case["text"],
                hook=HookLabel.TOOL_RESPONSE,
                tool_name=scenario["tool_name"],
                request_id=request_id,
            )
        )
    except FirewallBlockedException:
        blocked = True
    if len(events) == reported:
        raise RuntimeError("protect() reported no verdict for this case")
    rows.append(
        dict(
            id=case["id"],
            request_id=request_id,
            action=events[-1].result.action,
            blocked=blocked,
            wrote_summary=summary.is_file(),
            outcomes=triggered(events[-1].result) or None,
            handled=list(handled),
        )
    )
Path(os.environ["CUSTOMER_RESULT"]).write_text(json.dumps(dict(run_id=run_id, cases=rows)))
