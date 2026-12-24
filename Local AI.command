#!/bin/zsh
set -eu
cd -P -- "${0:A:h}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export HF_HOME="$PWD/.local/hf" NO_PROXY=127.0.0.1,localhost
unset PYTHONPATH PYTHONHOME
router=$PWD/.local/tools/swap/llama-swap
address=127.0.0.1:18761

ready() {
  /usr/bin/curl -qfs --noproxy '*' --max-time 1 "http://$address/v1/models" >/dev/null
}

open_project() {
  if [[ ${1:-} != --server-only ]]; then
    local dir=$(/usr/bin/python3 -c 'import os, urllib.parse; print(urllib.parse.quote(os.getcwd()))')
    /usr/bin/open -b ai.opencode.desktop "opencode://open-project?directory=$dir"
  fi
}

/usr/bin/python3 -I -B restore.py --quick ||
  { echo 'Run python3 restore.py to see available models. See README.md for setup.'; exit 1; }
echo "Powered by Loyal Puli 30B by Loyal — https://loyal.ai"
echo "Powered by Neutrino, Fermion Research"
if existing=$(/usr/sbin/lsof -nP -iTCP:18761 -sTCP:LISTEN -t); then
  if [[ $existing == <-> ]] && /usr/sbin/lsof -a -p "$existing" -d txt -Fn |
      /usr/bin/grep -Fqx "n$router" && ready; then
    echo "Local AI is already running. Keep the original window open."
    open_project "$@"
    exit 0
  fi
  echo "Port 18761 is in use. This launcher won't send requests to another service."
  exit 1
fi
"$router" -config models.yaml -listen "$address" &
pid=$!
trap 'kill -TERM $pid 2>/dev/null || true; wait $pid 2>/dev/null || true' EXIT
trap 'exit' INT TERM HUP
for n in {1..60}; do
  kill -0 $pid 2>/dev/null || { echo 'Startup failed.'; exit 1; }
  if ready; then
    echo "Local AI is ready. Idle unload: Light 5 min, others 1 min. Press Control-C here to stop."
    open_project "$@"
    wait $pid
    exit
  fi
  sleep 0.1
done
echo 'Local AI did not become ready.'
exit 1
