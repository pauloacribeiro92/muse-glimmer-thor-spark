#!/bin/bash
# Run every end-to-end harness session for each Thor serving configuration.
# Resumable: finished (session.json) or failed (failed marker) sessions are skipped.
set -uo pipefail
cd "$(dirname "$0")"
: "${CHROME:?set CHROME to a Chromium binary}"
: "${THOR:?set THOR to user@host of the GPU machine}"
remote() { ssh -o BatchMode=yes -o ConnectTimeout=15 "$THOR" "$@"; }
say() { echo "[$(date -u +%H:%M:%S)] $*"; }

tunnel() {
  curl -s -o /dev/null --max-time 5 127.0.0.1:19203/ 2>/dev/null || curl -s -o /dev/null --max-time 5 127.0.0.1:19202/ 2>/dev/null
  if ! pgrep -f "L 127.0.0.1:19202:127.0.0.1:18002" >/dev/null; then
    ssh -f -N -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 \
      -L 127.0.0.1:19202:127.0.0.1:18002 -L 127.0.0.1:19203:127.0.0.1:18003 "$THOR"
  fi
}

restore() { say "restore default"; remote 'cd /opt/muse15 && lab/restore.sh' || say "RESTORE FAILED"; }

release_gpu() {
  remote 'curl -fsS -X POST localhost:8099/mode/comfy; echo; sudo systemctl stop thor-muse15; systemctl is-active thor-muse15 || true'
}

wait_port() {  # $1 = local port
  for _ in $(seq 1 160); do
    curl -fsS --max-time 5 "127.0.0.1:$1/v1/models" >/dev/null 2>&1 && return 0
    sleep 5
  done
  return 1
}

up() {  # config
  tunnel
  case $1 in
    qwen)
      release_gpu
      remote 'sudo systemctl start qwen4-35b'
      wait_port 19202 || { say "qwen did not start"; return 1; }
      remote 'sudo docker inspect qwen4-35b-a3b-huihui-nvfp4 --format "{{json .Args}}"' >"results/servers/$1.json" ;;
    *)
      local model=${1%%-*} kernel=marlin extra=""
      [[ $1 == *dual* || $1 == *nocache* ]] && kernel=dual
      [[ $1 == *nocache* ]] && extra=--no-enable-prefix-caching
      release_gpu
      remote "cd /opt/muse15 && MODEL=$model MLP=$kernel PROFILE=long ./launch.sh 15 $extra >/dev/null && ./wait.sh" || { say "muse $1 did not start"; return 1; }
      wait_port 19203 || return 1
      remote 'sudo docker inspect muse15 --format "{{json .Args}} {{json .HostConfig.Binds}}"' >"results/servers/$1.json" ;;
  esac
  say "up $1: $(curl -s 127.0.0.1:$([[ $1 == qwen ]] && echo 19202 || echo 19203)/v1/models | python3 -c 'import sys,json;print(json.load(sys.stdin)["data"][0]["id"])')"
}

down() {
  case $1 in
    qwen) remote 'sudo systemctl stop qwen4-35b' ;;
    *) remote 'cd /opt/muse15 && ./stop.sh' ;;
  esac
}

sess() {  # label suite tag turn_timeout agent
  local label=$1 suite=$2 tag=$3 limit=$4 agent=$5 dir="results/$3"
  [[ -e $dir/session.json || -e $dir/failed ]] && return 0
  if [[ -d $dir ]]; then mv "$dir" "$dir.partial-$(date +%s)"; fi
  tunnel
  mkdir -p "$(dirname "logs/$tag")"
  local t0=$SECONDS
  BENCH_SUITE=$suite BENCH_TAG=$tag BENCH_TURN_TIMEOUT=$limit venv/bin/python src/run.py "$label" "$agent" >"logs/$tag.log" 2>&1
  local rc=$?
  if ((rc)); then
    mkdir -p "$dir"
    printf 'rc=%s wall=%s\n%s\n' "$rc" $((SECONDS - t0)) "$(tail -3 "logs/$tag.log")" >"$dir/failed"
    say "FAIL $tag rc=$rc $((SECONDS - t0))s"
    # A stuck request would contaminate the next session: wait for the server to drain.
    sleep 20
  else
    say "ok $tag $((SECONDS - t0))s"
  fi
}

run_config() {  # config label agents(comma) suites(comma)
  local c=$1 l=$2 a
  for a in ${3//,/ }; do
    local k="$c-$a"
    if [[ ,$4, == *,polyglot,* ]]; then
      for ex in $(ls suites/polyglot); do sess "$l" "suites/polyglot/$ex" "polyglot/$k/$ex" 600 "$a"; done
    fi
    [[ ,$4, == *,three,* ]] && sess "$l" suites/visual-three "visual-three/$k" 900 "$a"
    [[ ,$4, == *,ui,* ]] && sess "$l" suites/visual-ui "visual-ui/$k" 900 "$a"
    [[ ,$4, == *,boxoffice,* ]] && sess "$l" src "boxoffice/$k" 420 "$a"
  done
}

mkdir -p results/servers logs
trap restore EXIT
# config:label:agents:suites
ALL=polyglot,three,ui
for spec in ${PHASES:-qwen:qwen:pi,freehand:$ALL stock-dual:stock:claude,pi,freehand:$ALL,boxoffice stock-marlin:marlin:claude:$ALL,boxoffice abl-dual:abl:claude:$ALL,boxoffice abl-nocache:abl:claude:three,boxoffice}; do
  IFS=: read -r c l agents suites <<<"$spec"
  say "=== $c ($agents)"
  up "$c" || { say "skip $c"; down "$c"; continue; }
  run_config "$c" "$l" "$agents" "$suites"
  down "$c"
done
say "all phases done"
