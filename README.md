# fde-03-2: When Not to Use Open-Ended Agents

Reference implementation for **FDE Module 03.2 (When Not to Use Open-Ended Agents)**.

## ADR Summary: Deterministic Workflow vs. Agent Loop

- **Context:** Operational workflows (such as Northwind Freight status lookups, standard notifications, and constrained routing) have clear latency, cost, and safety requirements.
- **Decision:** Prefer `deterministic_pipeline`, `classifier_plus_template`, or `bounded_graph` whenever steps are predictable, categories are fixed, external side effects exist, or per-run budgets are tight. Reserve `open_ended_agent` for exploratory tasks where steps cannot be predetermined and explicit guardrails are in place.
- **Consequences:** Lower variance, predictable cost and P95 latency, easier unit testing, and fewer unintended tool calls on routine tasks, at the cost of defining explicit steps or graph transitions up front.

## Setup & Running Tests

```bash
mkdir -p fde-03-2/src/fde_03_2 fde-03-2/tests fde-03-2/.github/workflows
cd fde-03-2
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
cp .env.example .env
python -m pytest -v
