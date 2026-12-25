# Extending Relay

Use Python 3.12. For a lightweight first run, follow the CSV instructions in docs/GUIDE.md. For development, install the locked dependencies and pytest, ruff and playwright. The suite is offline by default. STACK_URL activates the five database tests. Only use an isolated rules-mode deployment for those tests.

## Add an evidence source

The release comparison in [app/cohorts.py](app/cohorts.py) is a complete example.

1. Add the smallest possible validated input to Incident in [app/domain.py](app/domain.py). Define behavior for missing and contradictory fields. Keep existing snapshots valid.
2. Create a read-only function that returns a stable evidence ID, a short explanation and machine-readable observations. Test it against deterministic fixtures. Do not return credentials or full request logs.
3. Add the role to Role and JOBS. Register the tool in the specialist node and add a routing predicate in the supervisor. Update plan and citation bounds, the finding vocabulary and the deterministic observation mapping. Required safety checks must run even when the planner omits them.
4. Update the gate separately. Define what is known, what requires a human, and whether the new source can ever change the decision. Cover missing facts, wrong citations and contradictory model output.
5. Add a case to the offline replay or a focused unit test. Run `python -m app.replay` after changing a recorded scenario. The suite verifies the checked-in HTML against the graph. Regenerate synthetic evidence only when the change is intentional.

## Pull requests

Include one reproducible input, expected output and test command. Identify any new provider calls, migrations or stored data. Report unfavorable results alongside improvements. Use synthetic fixtures without customer data. Keep live calls opt-in.

## Verification

~~~sh
ruff check app tests scripts *.py
ruff format --check app tests scripts *.py
mypy app --ignore-missing-imports
python -m pytest -q --cov=app
python scripts/evaluate_agents.py
python evaluate.py
python study.py
python tests/replay_browser.py
python tests/lab_browser.py
~~~

The first four steps of the full-stack walkthrough in the README exercise delivery, human intervention and retrieval. For UI changes, run tests/browser.py against that stack with fresh credentials and record the viewport tested.

## Routing experiments

Keep the rules-mode default reproducible. Add a paired baseline for each routing change and test the budget boundary with unavailable mandatory evidence. Document any data seen before choosing a threshold. Never commit real incident text, private reviewer notes or credentials. Regenerate both policy tables and verify the scalar runtime agrees with batch evaluation before changing a table. Keep failed experiments visible in the research report. Review the upstream terms before adding datasets.
