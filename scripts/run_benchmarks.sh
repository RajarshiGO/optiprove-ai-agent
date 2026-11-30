#!/usr/bin/env bash
# Full evaluation: two baselines + the agent, then the HTML report.
# Uses the LLM cache, so re-running is free. Extra args go to every `optiprove eval`.
set -euo pipefail
OPT=.venv/bin/optiprove
$OPT eval --mode oneshot --label oneshot "$@"
$OPT eval --mode bestofk --k 4 --label bestofk "$@"
$OPT eval --mode agent --label agent "$@"
latest() { ls -dt runs/*-"$1"-* | head -1; }
$OPT report "$(latest oneshot)" "$(latest bestofk)" "$(latest agent)" --out docs/report.html
