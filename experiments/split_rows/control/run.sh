#!/usr/bin/env bash
# Run from control/. First argument names a fresh directory.
set -euo pipefail
test "$#" = 1 || { echo 'usage: bash run.sh NEW_BUILD_DIRECTORY'; exit 2; }
mkdir -- "$1"
work=$(cd -- "$1" && pwd -P)
src=$(cd -- "$(dirname -- "$0")" && pwd -P)
cd "$src"
for panels in 14 15; do
    python3 image.py --panels "$panels" --emit > "$work/program$panels"
    python3 image.py --panels "$panels" --frequent --emit > "$work/fast$panels"
done
cp ../screen/observe.v ../screen/return_check.v ../screen/return_window.v stream_issue.v row_group.v redirect.v quadrant_test.v stream_test.cpp issue.tcl ../dot/match.py "$work/"
cd "$work"
run_test() {
    local build="$1"
    shift
    verilator --cc --exe --build -j 2 --top-module quadrant_test --Mdir "$build" --sv "$@" \
        "$work/stream_test.cpp" > "$build.log" 2>&1 || { tail -16 "$build.log"; exit 1; }
    for panels in 14 15; do
        "$build/Vquadrant_test" "$panels" 37 < "program$panels"
        "$build/Vquadrant_test" "$panels" 49 < "fast$panels"
    done
}
run_test rtl quadrant_test.v stream_issue.v row_group.v redirect.v
if [[ -z "${PDK7:-}" ]]; then exit 0; fi

# PDK7 is a local ASAP7 platform as supplied by OpenROAD-flow-scripts.
# Collect only the required input files. Yosys always receives relative paths.
test -d "$PDK7"
mkdir pdk lib
for path in lef/{asap7_tech_1x_201209,asap7sc7p5t_28_R_1x_220121a}.lef \
            openRoad/{make_tracks,tapcell,pdn/grid_strategy-M1-M2-M5-M6}.tcl \
            setRC.tcl rcx_patterns.rules; do
    cp "$PDK7/$path" pdk/
done
for corner in TT SS FF; do
    rev=211120
    if [[ "$corner" == FF ]]; then rev=250407; fi
    for family in SEQ INVBUF SIMPLE; do
        date=$rev
        case "$family" in
            SEQ) date=220123 ;;
            INVBUF) date=220122 ;;
        esac
        name="asap7sc7p5t_${family}_RVT_${corner}_nldm_${date}.lib"
        lib="$PDK7/lib/NLDM/$name"
        if [[ -r "$lib" ]]; then cp "$lib" lib/
        else gzip -dc "$lib.gz" > "lib/$name"
        fi
    done
done
export LIB7="$work/lib" PDK7="$work/pdk"
seq=asap7sc7p5t_SEQ_RVT_TT_nldm_220123.lib
simple=asap7sc7p5t_SIMPLE_RVT_TT_nldm_211120.lib
buf=asap7sc7p5t_INVBUF_RVT_TT_nldm_220122.lib
for name in "$buf" "$seq" "$simple"; do
    echo "read_liberty -ignore_miss_func -ignore_miss_dir -ignore_miss_data_latch -ignore_buses lib/$name"
done > model.ys
echo 'write_verilog -noattr cells.v' >> model.ys
yosys -Q -T -s model.ys > model.log
echo 'module TAPCELL_ASAP7_75t_R(); endmodule' >> cells.v

for BLOCK in stream_issue row_group redirect observe return_check return_window; do (
mkdir "$BLOCK"
cd "$BLOCK"
period=500
registers=450
if [[ "$BLOCK" == row_group ]]; then registers=54; fi
if [[ "$BLOCK" == redirect ]]; then registers=302; fi
if [[ "$BLOCK" == observe ]]; then registers=42; fi
if [[ "$BLOCK" == return_check ]]; then registers=9; fi
if [[ "$BLOCK" == return_window ]]; then registers=14; fi
cp "../$BLOCK.v" lane.v
printf '%s\n' 'set_driving_cell BUFx4_ASAP7_75t_R' 'set_load 2' > constraint
cat > lane.ys <<EOF
read_verilog -sv lane.v
hierarchy -check -top $BLOCK
synth -top $BLOCK -flatten -noabc
check -assert
dfflibmap -liberty ../lib/$seq
abc -D $period -constr constraint -exe yosys-abc -liberty ../lib/$simple -liberty ../lib/$buf
flatten -noscopeinfo
clean
hilomap -hicell TIEHIx1_ASAP7_75t_R H -locell TIELOx1_ASAP7_75t_R L
clean
stat -liberty ../lib/$seq -liberty ../lib/$simple -liberty ../lib/$buf
write_verilog -noattr -noexpr -nodec -simple-lhs net.v
EOF
yosys -Q -T -s lane.ys >map.log 2>&1 || { tail -15 map.log; exit 1; }
BLOCK="$BLOCK" openroad -no_splash -no_init -threads 2 -exit ../issue.tcl \
    > layout.log 2>&1 || { tail -20 layout.log; exit 1; }
test -f lane.drc && test ! -s lane.drc && test -s lane.spef
grep -E 'Chip area|DFFHQ' map.log | tail -4
grep 'slack (' layout.log | tail -6
grep 'Design area' layout.log | tail -1
grep '^Total ' layout.log|tail -3
# Check local extraction and all state transitions after routing.
test "$(grep 'slack (' layout.log | tail -6 | grep -Fc '(MET)')" = 6
python3 -c 'import sys; sys.path.insert(0, ".."); import match; match.prove(sys.argv[1], int(sys.argv[2]))' \
    "$BLOCK" "$registers"
); done
cat > join.ys <<'EOF'
read_verilog -sv cells.v stream_issue/routed.v row_group/routed.v redirect/routed.v quadrant_test.v
hierarchy -check -top quadrant_test
proc
flatten
opt_clean
splitnets
check -assert
scc -expect 0
write_verilog -noattr -simple-lhs gates.v
EOF
yosys -Q -T -s join.ys > join.log || { tail -10 join.log; exit 1; }
run_test gates gates.v
