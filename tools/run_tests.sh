#!/bin/sh
# All tool and eval checks with plain `python3 -I` (stdlib only, no pytest); exit 1 if any file fails.
cd "$(dirname "$0")" || exit 1
rc=0
run() {  # directory, test file, optional args...
  dir=$1; script=$2; shift 2
  printf "%s/%s: " "$dir" "$script"
  out=$(cd "$dir" && python3 -I "$script" "$@" 2>&1); code=$?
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
run ../eval check_probes.py --selftest
run ../eval verify_bundle.py --selftest
exit $rc
