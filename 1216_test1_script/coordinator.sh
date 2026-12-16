#!/usr/bin/env bash
set -eo pipefail
exec /usr/local/python3.12.13/bin/python3 -m coord \
    --host "${HY4_COORD_HOST:-127.0.0.1}" \
    --port 8000 \
    --prefill "127.0.0.1:8100,8101,8102,8103" \
    --decode "127.0.0.1:8200,8201,8202,8203"
