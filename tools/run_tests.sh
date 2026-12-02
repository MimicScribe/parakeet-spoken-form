#!/bin/sh
# All tool tests with plain `python3 -I` (stdlib only, no pytest); exit 1 if any file fails.
cd "$(dirname "$0")" || exit 1
rc=0
run() {  # directory, test file
  printf "%s/%s: " "$1" "$2"
  out=$(cd "$1" && python3 -I "$2" 2>&1); code=$?
  if [ -n "$out" ]; then
    echo "$out" | tail -1
  else
    [ "$code" -eq 0 ] && echo "OK" || echo "FAILED (exit $code)"
  fi
  [ "$code" -eq 0 ] || rc=1
}
run numbers numvocab.py
run numbers marker.py
run numbers/scorer test_numscore.py
run numbers/scorer test_repeatcount.py
exit $rc
