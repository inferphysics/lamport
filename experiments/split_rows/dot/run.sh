#!/usr/bin/env bash
# Run from dot/. Dependencies and versions are in README.md.
# Writes only to a fresh directory supplied as $1. No network access.
set -euo pipefail
test "$#" = 1 || { echo 'usage: bash run.sh NEW_BUILD_DIRECTORY'; exit 2; }
mkdir -- "$1"
work=$(cd -- "$1" && pwd -P)
src=$(cd -- "$(dirname -- "$0")" && pwd -P)
cp "$src"/*.v "$src"/*.cpp "$src"/physical.tcl "$src"/boundaries.py "$src"/match.py "$work"
cd "$work"
build() {
    local top=$1
    shift
    verilator --cc --exe --build -j 2 --top-module "$top" --Mdir "obj_$top" "$@" \
        >"$top.build" 2>&1 || { tail -16 "$top.build"; exit 1; }
    "obj_$top/V$top"
}
build dot_check lane.v patch.v finish.v dot_check.v dot_test.cpp
# Use separate simulator models so each strip need only run once
# per column pair while the byte interconnect is folded in time.
panel() {
    local folder=$1 turn=$2 align=$3
    local u
    for u in rotate_ports stagger; do
        local srcfile=$turn
        if [[ $u == stagger ]]; then srcfile=$align; fi
        verilator --cc --build -j 2 --top-module "$u" --Mdir "${folder}_$u" "$srcfile" \
            >"${folder}_$u.build" 2>&1 || { tail -16 "${folder}_$u.build"; exit 1; }
    done
    verilator --cc --exe --build -j 2 --top-module strip --Mdir "${folder}_strip" \
        -CFLAGS "-I../${folder}_rotate_ports -I../${folder}_stagger" \
        -LDFLAGS "../${folder}_rotate_ports/Vrotate_ports__ALL.a ../${folder}_stagger/Vstagger__ALL.a" \
        pair.v lane.v patch.v finish.v strip.v strip_test.cpp \
        >"${folder}_strip.build" 2>&1 || { tail -16 "${folder}_strip.build"; exit 1; }
    "${folder}_strip/Vstrip"
}
panel plain rotate_ports.v stagger.v
if command -v iverilog >/dev/null && command -v vvp >/dev/null; then
    iverilog -g2012 -s boot -o boot pair.v lane.v patch.v finish.v strip.v boot.v
    vvp boot
    vvp boot +short
fi
if [[ -z "${PDK7:-}" ]]; then exit 0; fi

# Check unconstrained one-edge updates, prefix clearing and both input delays.
cat > carry.ys <<'EOF'
read_verilog -formal -sv -D CHECK_STEP lane.v
prep -top dot_lane -flatten
chformal -lower
sat -seq 2 -prove-asserts -verify
sat -seq 8 -prove-asserts -prove-skip 7 -verify
EOF
yosys -Q -T -s carry.ys >carry.log
grep 'SAT proof finished' carry.log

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

run_ord() {
    MODE="$1" openroad -no_splash -no_init -threads "$threads" -exit ../physical.tcl \
        > "$1.log" 2>&1 || { tail -20 "$1.log"; exit 1; }
}
for BLOCK in patch feed finish_dot rotate_ports stagger; do (
    export BLOCK
    mkdir "$BLOCK"
    cd "$BLOCK"
    period=300
    top=switching
    threads=3
    flatten=()
    extra=()
    case "$BLOCK" in
        rotate_ports|stagger)
            cp "../$BLOCK.v" lane.v
            top=moving
            threads=2
            flatten=(-flatten)
            if [[ $BLOCK == stagger ]]; then extra=(-DALIGN); else period=500; fi
            ;;
        patch) cat ../lane.v ../patch.v > lane.v ;;
        feed) cp ../pair.v lane.v; top=move_bits ;;
        finish_dot) cp ../finish.v lane.v; period=620; extra=(-DROUND) ;;
    esac
    printf '%s\n' 'set_driving_cell BUFx4_ASAP7_75t_R' 'set_load 2' > constraint
    cat > lane.ys <<EOF
read_verilog -sv lane.v
hierarchy -check -top $BLOCK
synth -top $BLOCK ${flatten[*]} -noabc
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
    run_ord layout
    test -f lane.drc && test ! -s lane.drc && test -s lane.spef
    python3 ../match.py
    run_ord boundary
    iverilog -g2012 "${extra[@]}" -s "$top" -o toggle ../cells.v routed.v \
        ../switch.v ../feed_check.v ../moving.v
    vvp toggle
    run_ord power
    echo "$BLOCK"
    grep 'slack (' layout.log | tail -6
    grep '^Total ' power.log
); done
python3 boundaries.py
# Reuse the same numeric workload with the routed steering gates.
for unit in rotate_ports stagger; do
    cat > steer.ys <<EOF
read_verilog -sv cells.v $unit/routed.v
hierarchy -check -top $unit
proc
flatten
opt_clean
splitnets
check -assert
scc -expect 0
write_verilog -noattr -simple-lhs $unit-gates.v
EOF
    yosys -Q -T -s steer.ys > "$unit.join" 2>&1 || { tail -12 "$unit.join"; exit 1; }
done
panel routed rotate_ports-gates.v stagger-gates.v
# Convert library functions to logic. Reject connectivity errors and combinational cycles.
cat > join.ys <<'EOF'
read_verilog -sv cells.v lane.v finish_dot/routed.v patch/routed.v dot_check.v
hierarchy -check -top dot_check
proc
flatten
opt_clean
splitnets
check -assert
scc -expect 0
write_verilog -noattr -simple-lhs gates.v
EOF
yosys -Q -T -s join.ys >join.log 2>&1 || { tail -12 join.log; exit 1; }
build dot_check gates.v dot_test.cpp
