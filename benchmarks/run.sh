#!/usr/bin/env bash
# Runs the three README benchmark modes against docker compose and writes benchmarks/results.md.
# Requires: docker compose, and `locust` on the host (pip install -r requirements-dev.txt).
set -euo pipefail
cd "$(dirname "$0")/.."

HOST=http://localhost:8000
USERS=${USERS:-100}
SPAWN_RATE=${SPAWN_RATE:-20}
RUN_TIME=${RUN_TIME:-60s}
LOCUST=${LOCUST:-locust}
mkdir -p benchmarks/results

docker compose build app

run_mode() { # name max_batch_size bench_mode redis_url
  local name=$1 batch=$2 bench_mode=$3 redis=$4
  echo "=== $name (MAX_BATCH_SIZE=$batch, BENCH_MODE=$bench_mode, REDIS_URL='$redis') ==="
  MAX_BATCH_SIZE=$batch REDIS_URL=$redis RATE_LIMIT=off docker compose up -d --force-recreate app
  until curl -sf $HOST/health | grep -q '"model_loaded":true'; do sleep 2; done
  [ -n "$redis" ] && docker compose exec redis redis-cli FLUSHALL >/dev/null
  BENCH_MODE=$bench_mode $LOCUST -f tests/locustfile.py --headless -u "$USERS" -r "$SPAWN_RATE" -t "$RUN_TIME" \
    --host $HOST --csv "benchmarks/results/$name" --only-summary || true
}

run_mode naive    1  miss ""
run_mode batching 32 miss ""
run_mode cache    32 hit  redis://redis:6379

docker compose stop app
python benchmarks/summarize.py
