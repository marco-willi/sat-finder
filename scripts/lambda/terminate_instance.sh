#!/bin/bash
# Terminate a Lambda Labs instance
#
# Usage: ./scripts/lambda/terminate_instance.sh [instance_id]

set -e

LAMBDA_API_KEY="${LAMBDA_API_KEY:?ERROR: LAMBDA_API_KEY not set}"
INSTANCE_ID="${1:-${LAMBDA_INSTANCE_ID:-}}"

API_BASE="https://cloud.lambdalabs.com/api/v1"

if [[ -z "$INSTANCE_ID" && -f /tmp/lambda_instance_id ]]; then
    INSTANCE_ID=$(cat /tmp/lambda_instance_id)
fi

if [[ -z "$INSTANCE_ID" ]]; then
    echo "Listing running instances..."
    curl -s -H "Authorization: Bearer $LAMBDA_API_KEY" \
        "$API_BASE/instances" | python3 -c "
import sys, json
instances = json.load(sys.stdin).get('data', [])
if not instances:
    print('No running instances found')
else:
    for inst in instances:
        print(f\"{inst['id']} - {inst['instance_type']['name']} - {inst['status']} - {inst.get('ip', 'no-ip')}\")
"
    echo ""
    read -rp "Enter instance ID to terminate: " INSTANCE_ID
fi

if [[ -z "$INSTANCE_ID" ]]; then
    echo "No instance ID provided"
    exit 1
fi

echo "Terminating instance: $INSTANCE_ID"
echo "Anything not synced back (logs/, checkpoints/) will be lost."

# Confirm only when there is a terminal to confirm at. Without this guard the
# `read` fails under `set -e` in any non-interactive context (CI, a wrapper
# script, an agent), the script exits non-zero, and the box keeps billing -
# which is the exact opposite of what this script is for. FORCE=1 skips the
# prompt even on a TTY.
if [[ -t 0 && "${FORCE:-}" != "1" ]]; then
    read -rp "Are you sure? (y/N): " confirm
    if [[ ! "$confirm" =~ ^[Yy]$ ]]; then
        echo "Cancelled"
        exit 0
    fi
else
    echo "Non-interactive (or FORCE=1): terminating without prompting."
fi

RESPONSE=$(curl -s -H "Authorization: Bearer $LAMBDA_API_KEY" \
    -H "Content-Type: application/json" \
    -X POST "$API_BASE/instance-operations/terminate" \
    -d "{\"instance_ids\": [\"$INSTANCE_ID\"]}")

echo "Response: $RESPONSE"

rm -f /tmp/lambda_instance_id /tmp/lambda_instance_ip

echo "Instance terminated"
