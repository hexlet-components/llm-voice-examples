#!/usr/bin/env bash
# В каждой заготовке должны остаться места для студента. Если маркеров нет,
# в заготовку, скорее всего, скопировали решение.
set -euo pipefail
stubs=(
  llm-voice-cascade/template
  llm-voice-realtime/template
)
status=0
for d in "${stubs[@]}"; do
  n=$(grep -rE --include='*.py' --exclude-dir=.venv -c 'TODO|NotImplementedError' "$d" | awk -F: '{s+=$2} END {print s+0}')
  printf '%-30s %s\n' "$d" "$n"
  if [ "$n" -eq 0 ]; then
    echo "  в заготовке нет TODO" >&2
    status=1
  fi
done
exit $status
