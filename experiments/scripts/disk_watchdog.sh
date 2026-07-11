#!/usr/bin/env bash
# Monitora disco em /home a cada 5 min. Alerta no terminal se < 10 GB livres.
# Uso: bash scripts/disk_watchdog.sh  (rodar em pane separado do tmux)
set -uo pipefail
THRESHOLD_GB=10

while true; do
    free_kb=$(df --output=avail /home | tail -1)
    free_gb=$(( free_kb / 1024 / 1024 ))
    ts=$(date +"%H:%M:%S")
    if [ "$free_gb" -lt "$THRESHOLD_GB" ]; then
        printf "\033[1;31m[%s] ALERTA: %d GB livres em /home\033[0m\n" "$ts" "$free_gb"
        # Beep audível se terminal suportar
        printf '\a'
    else
        printf "[%s] OK: %d GB livres em /home\n" "$ts" "$free_gb"
    fi
    sleep 300
done
