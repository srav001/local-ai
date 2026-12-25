#!/bin/zsh
set -eu
cd -P -- "${0:A:h}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export HF_HOME="$PWD/.local/hf" NO_PROXY=127.0.0.1,localhost
unset PYTHONPATH PYTHONHOME
router=$PWD/.local/tools/swap/llama-swap
address=127.0.0.1:18761

ready() {
  if /usr/bin/grep -Fq 'http://127.0.0.1:18760/v1' opencode.json; then
    local adapter=$(/usr/sbin/lsof -nP -iTCP:18760 -sTCP:LISTEN -t)
    local parent=$(/bin/ps -p "$existing" -o ppid= | /usr/bin/tr -d ' ')
    [[ $adapter == <-> && $adapter == "$parent" ]] || return 1
    address=127.0.0.1:18760
  fi
  /usr/bin/curl -qfs --noproxy '*' --max-time 1 "http://$address/v1/models" >/dev/null
}

open_project() {
  if [[ ${1:-} != --server-only ]]; then
    local dir=$(/usr/bin/python3 -IB -c 'import os, urllib.parse; print(urllib.parse.quote(os.getcwd()))')
    /usr/bin/open -b ai.opencode.desktop "opencode://open-project?directory=$dir"
  fi
}

/usr/bin/python3 -I -B restore.py --quick ||
  { echo 'Run python3 restore.py to see available models. See README.md for setup.'; exit 1; }
echo "Powered by Loyal Puli 1.5 30B by Loyal — https://loyal.ai"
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
exec .local/mlx-runtime/bin/python -I -B bench/serve.py "$@"
