#!/usr/bin/env bash
# Disposable loopback integration suite. Run from repository root in a venv.
set -eu
p=$(python -c 'import pgserver,pathlib; print(pathlib.Path(pgserver.__file__).parent/"pginstall/bin")')
d=$(mktemp -d)
export XDG_RUNTIME_DIR="$d"
export DATABASE_URL="postgresql://localhost:15432/postgres" REDIS_URL=redis://127.0.0.1:16379/0 STACK_URL=http://127.0.0.1:18080 CHROMA_PORT=18081 MODE=rules
export RELAY_TOKEN=$(openssl rand -hex 24) REVIEW_TOKEN=$(openssl rand -hex 24)
export NO_PROXY=localhost,127.0.0.1 no_proxy=localhost,127.0.0.1 ANONYMIZED_TELEMETRY=False
"$p/initdb" -D "$d/db" -A trust --no-locale -E UTF8 >"$d/init"
"$p/pg_ctl" -D "$d/db" -o "-p 15432 -c unix_socket_directories='' -h 127.0.0.1" -l "$d/pg" start
cleanup(){
 jobs -p | xargs -r kill || true
 "$p/pg_ctl" -D "$d/db" stop -m fast
 wait || true
 rm -rf "$d"
}
trap cleanup EXIT
redis-server --bind 127.0.0.1 --port 16379 --dir "$d" >"$d/redis" &
chroma run --host 127.0.0.1 --port 18081 --path "$d/index" >"$d/chroma" 2>&1 &
python -m uvicorn app.api:app --port 18080 >"$d/api" 2>&1 &
python -m app.worker >"$d/dispatch" 2>&1 &
celery -A app.worker:queue worker --concurrency=2 >"$d/worker" 2>&1 &
for url in "$STACK_URL/" http://127.0.0.1:18081/api/v2/heartbeat;do
 curl --noproxy '*' -fs --retry 12 --retry-delay 2 --retry-connrefused "$url" >/dev/null || { tail "$d/chroma" "$d/api"; exit 1; }
done
python -m pytest -q tests/test_stack.py || { tail "$d/worker" "$d/dispatch"; exit 1; }
"${BROWSER_PYTHON:-python}" tests/browser.py
