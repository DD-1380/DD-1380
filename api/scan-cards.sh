#!/usr/bin/env bash
# Send one card to the queue and print each poll as pretty JSON.
#
#   ./scan-cards.sh https://host:8443 front.jpg back.jpg
#   ./scan-cards.sh https://host:8443 front.jpg back.jpg card.json
#
# The finished body is printed on the last poll. When a fourth argument is
# given, that same body is written there.

set -euo pipefail

if [[ $# -lt 3 || $# -gt 4 ]]; then
  echo "usage: $0 BASE_URL FRONT BACK [OUT]" >&2
  exit 2
fi

BASE_URL=${1%/}
FRONT=$2
BACK=$3
OUT=${4:-}
CURL=(curl -sS --fail-with-body)
if [[ ${TCCC_INSECURE:-} == 1 ]]; then
  CURL+=(-k)
fi

if [[ ! -f $FRONT ]]; then
  echo "front image not found: $FRONT" >&2
  exit 2
fi
if [[ ! -f $BACK ]]; then
  echo "back image not found: $BACK" >&2
  exit 2
fi

_type() {
  case ${1##*.} in
    jpg|jpeg|JPG|JPEG) echo image/jpeg ;;
    png|PNG) echo image/png ;;
    heic|HEIC) echo image/heic ;;
    webp|WEBP) echo image/webp ;;
    *) echo application/octet-stream ;;
  esac
}

_packet() {
  python3 -c 'import json, pathlib, sys
raw = pathlib.Path(sys.argv[1]).read_text()
try:
    text = json.dumps(json.loads(raw), indent=2) + "\n"
except json.JSONDecodeError:
    text = raw if raw.endswith("\n") else raw + "\n"
sys.stdout.write(text)
sys.stdout.flush()' "$1"
}

job_id=$(python3 -c 'import uuid; print(uuid.uuid4())')
post=$(mktemp)
code=$("${CURL[@]}" -o "$post" -w '%{http_code}' -X POST "$BASE_URL/jobs" \
  -F "jobId=$job_id" \
  -F "front=@${FRONT};type=$(_type "$FRONT")" \
  -F "back=@${BACK};type=$(_type "$BACK")" || true)
printf 'POST %s\n' "$code"
_packet "$post"
if [[ $code != 202 ]]; then
  rm -f "$post"
  exit 1
fi
rm -f "$post"

body=$(mktemp)
trap 'rm -f "$body"' EXIT
state=""
for ((attempt = 1; attempt <= 90; attempt++)); do
  code=$("${CURL[@]}" -o "$body" -w '%{http_code}' --max-time 15 \
    "$BASE_URL/jobs/${job_id}?wait=2" || true)
  printf 'poll %s HTTP %s\n' "$attempt" "$code"
  _packet "$body"
  if [[ $code == 200 ]]; then
    state=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("status",""))' "$body")
    if [[ $state == done || $state == failed ]]; then
      break
    fi
  fi
done

if [[ -n $OUT ]]; then
  python3 -m json.tool "$body" > "$OUT"
fi
if [[ $state != done ]]; then
  echo "status ${state:-$code}" >&2
  exit 1
fi
