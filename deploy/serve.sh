#!/usr/bin/env bash
# Run the model_factory API server under supervisord.
#   deploy/serve.sh start|stop|restart|status|logs
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONF="$HERE/supervisord.conf"
STATE_DIR="${FM_SERVE_STATE_DIR:-/root/.local/share/fm_serve}"
SUPERVISORD="${SUPERVISORD:-$(command -v supervisord || echo /opt/conda/bin/supervisord)}"
SUPERVISORCTL="${SUPERVISORCTL:-$(command -v supervisorctl || echo /opt/conda/bin/supervisorctl)}"

mkdir -p "$STATE_DIR/run" "$STATE_DIR/logs"

daemon_running() {
    [ -S "$STATE_DIR/run/supervisor.sock" ] && "$SUPERVISORCTL" -c "$CONF" pid >/dev/null 2>&1
}

case "${1:-status}" in
    start)
        if daemon_running; then
            "$SUPERVISORCTL" -c "$CONF" start api
        else
            "$SUPERVISORD" -c "$CONF"
            sleep 1
        fi
        "$SUPERVISORCTL" -c "$CONF" status api
        ;;
    stop)
        daemon_running && "$SUPERVISORCTL" -c "$CONF" stop api || echo "supervisord not running"
        ;;
    restart)
        daemon_running && "$SUPERVISORCTL" -c "$CONF" restart api || exec "$0" start
        ;;
    status)
        daemon_running && "$SUPERVISORCTL" -c "$CONF" status api || echo "supervisord not running"
        ;;
    logs)
        exec tail -n "${2:-100}" -f "$STATE_DIR/logs/api.log" "$STATE_DIR/logs/api.err.log"
        ;;
    shutdown)   # stop the api and supervisord itself
        daemon_running && "$SUPERVISORCTL" -c "$CONF" shutdown || echo "supervisord not running"
        ;;
    *)
        echo "usage: $0 start|stop|restart|status|logs [n]|shutdown" >&2
        exit 2
        ;;
esac
