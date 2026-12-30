#!/usr/bin/env bash
set -euo pipefail
test "$#" = 1
mkdir -- "$1"
work=$(cd -- "$1" && pwd -P)
src=$(cd -- "$(dirname -- "$0")" && pwd -P)
cd "$src"
cp memory_io.v io_test.cpp protect.v page_key.v page_test.cpp port_test.cpp port.tcl switch.v ../dot/match.py "$work/"
cd "$work"
run_check() {
  local name="$1" module="$2" cpp="$3"
  shift 3
  verilator --cc --exe --build -j 2 --top-module "$module" --Mdir "$name" --sv "$@" \
      "$work/$cpp" > "$name.log" 2>&1 || { tail -10 "$name.log"; exit 1; }
  "$name/V$module"
}
run_check rtl_key page_key page_test.cpp page_key.v
run_check rtl_port protect port_test.cpp protect.v
run_check io_rtl memory_io io_test.cpp memory_io.v page_key.v protect.v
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

for BLOCK in page_key protect; do (
export BLOCK
mkdir "$BLOCK"
cd "$BLOCK"
period=500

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
clean -purge
hilomap -hicell TIEHIx1_ASAP7_75t_R H -locell TIELOx1_ASAP7_75t_R L
clean -purge
stat -liberty ../lib/$seq -liberty ../lib/$simple -liberty ../lib/$buf
write_verilog -noattr -noexpr -nodec -simple-lhs net.v
EOF
yosys -Q -T -s lane.ys >map.log 2>&1 || { tail -15 map.log; exit 1; }
BLOCK="$BLOCK" openroad -no_splash -no_init -threads 3 -exit ../port.tcl \
    > layout.log 2>&1 || { tail -20 layout.log; exit 1; }
registers=$(grep -c 'DFFHQNx1_ASAP7_75t_R ' net.v)
test -f lane.drc && test ! -s lane.drc && test -s lane.spef
grep -E 'Chip area|DFFHQ' map.log | tail -4
grep 'slack (' layout.log | tail -6
grep 'Design area' layout.log | tail -1
grep '^Total ' layout.log|tail -3
# Check local extraction and all state transitions after routing.
test "$(grep 'slack (' layout.log | tail -6 | grep -Fc '(MET)')" = 6
python3 -c 'import sys; sys.path.insert(0, ".."); import match; match.prove(sys.argv[1], int(sys.argv[2]))' \
    "$BLOCK" "$registers"
stimulus=toggle
if [[ "$BLOCK" == page_key ]]; then stimulus=toggle_address; fi
iverilog -g2012 -s "$stimulus" -o stimulate ../cells.v routed.v ../switch.v
vvp stimulate
POWER_ONLY=1 openroad -no_splash -no_init -threads 2 -exit ../port.tcl > power.log 2>&1 || { tail -12 power.log; exit 1; }
grep -iE 'unannotated|activity|^Total ' power.log |tail -7
); done
for mod in page_key protect; do
cat > join.ys <<EOF
read_verilog -sv cells.v $mod/routed.v
hierarchy -check -top $mod
proc
flatten
opt_clean
splitnets
check -assert
scc -expect 0
write_verilog -noattr -simple-lhs $mod-gates.v
EOF
yosys -Q -T -s join.ys > "$mod-join.log" || { tail -10 "$mod-join.log"; exit 1; }
done
run_check key_gates page_key page_test.cpp page_key-gates.v
run_check port_gates protect port_test.cpp protect-gates.v
run_check io_gates memory_io io_test.cpp memory_io.v page_key-gates.v protect-gates.v
