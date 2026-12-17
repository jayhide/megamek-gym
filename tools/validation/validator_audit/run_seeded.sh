#!/bin/bash
# run_seeded.sh <worktree> <results dir> <name>... (T-933): for each seeded error of
# seeded_errors.py (applied to <worktree> first), the stored-record unit files listed in
# $UNIT_FILES (one path per line; default: every tests/*.py that imports tests.sim_validation),
# --maxfail=1; if nothing fails, the validation and stochastic suites on cached Java traces
# ($VAUDIT_TRACE_CACHE / $VAUDIT_TRACE_CACHE_STO, made by count_plugin.py; files that start
# their own JVM are left out). Results: <results dir>/<name>.{unit,val,sto}.log and done.txt.
# Runs as workstation jobs (MEGAMEK_WS_LABEL); a validation leg needs ~6 GB with 2 workers.
set -u
W=$(cd "$1" && pwd); R=$2; shift 2; mkdir -p "$R"
PY=${PY:-python}
HERE=$(cd "$(dirname "$0")" && pwd)
cd "$W"
UNIT=${UNIT_FILES:-}
if [ -z "$UNIT" ]; then UNIT=$R/unit_files.txt; grep -l "tests.sim_validation" tests/test_*.py > "$UNIT"; fi
JVMFILES="test_val_basement test_val_bridge_fields test_val_building_cover test_val_crippled test_val_deployment test_val_get_up_immobile test_val_jump_water_psr test_val_melee_rules test_val_sprint"
export PYTHONPATH=$W:$HERE
for m in "$@"; do
  export VAUDIT_MUT=$m
  t0=$(date +%s)
  MEGAMEK_WS_MEM=${UNIT_MEM:-4G} $PY -m pytest $(cat "$UNIT") -n 2 -q -rfE -p no:cacheprovider --megamek-dir=../megamek --maxfail=1 > "$R/$m.unit.log" 2>&1
  rc=$?; echo "$m unit exit $rc $(( $(date +%s)-t0 ))s" >> "$R/done.txt"
  [ $rc -eq 0 ] || continue
  IGN=""; for f in $JVMFILES; do
    case "$m:$f" in deploy_*:test_val_deployment|phys_*:test_val_melee_rules|move_*:test_val_sprint) continue;; esac
    IGN="$IGN --ignore=tests/$f.py"; done
  t0=$(date +%s)
  MEGAMEK_WS_MEM=${VAL_MEM:-6600M} VAUDIT_TRACE_CACHE=$VAUDIT_TRACE_CACHE $PY -m pytest -p count_plugin tests -m validation --megamek-dir=../megamek --trace-workers 2 -q -rfE -p no:cacheprovider --maxfail=1 $IGN > "$R/$m.val.log" 2>&1
  echo "$m val exit $? $(( $(date +%s)-t0 ))s" >> "$R/done.txt"
  t0=$(date +%s)
  MEGAMEK_WS_MEM=${STO_MEM:-3G} VAUDIT_TRACE_CACHE=$VAUDIT_TRACE_CACHE_STO $PY -m pytest -p count_plugin tests -m stochastic --megamek-dir=../megamek --trace-workers 2 --rng-seed 1 -q -rfE -p no:cacheprovider --maxfail=1 > "$R/$m.sto.log" 2>&1
  echo "$m sto exit $? $(( $(date +%s)-t0 ))s" >> "$R/done.txt"
done
echo "QUEUE DONE" >> "$R/done.txt"
