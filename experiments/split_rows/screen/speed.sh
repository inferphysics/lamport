#!/usr/bin/env bash
# Compare the normal data path and on-chip checks against a behavioral RAM.
set -euo pipefail
test "$#" = 3 || { echo 'usage: bash speed.sh CONTROL_BUILD ECC_BUILD NEW_BUILD'; exit 2; }
ctrl=$(cd -- "$1" && pwd -P)
ecc=$(cd -- "$2" && pwd -P)
mkdir -- "$3"
work=$(cd -- "$3" && pwd -P)
src=$(cd -- "$(dirname -- "$0")" && pwd -P)
for name in quadrant_test.v stream_issue.v row_group.v redirect.v; do
    cmp "$src/../control/$name" "$ctrl/$name"
done
for name in memory_io.v page_key.v protect.v; do
    cmp "$src/../ecc/$name" "$ecc/$name"
done
cp "$src/speed.cpp" "$work/"
cd "$work"
include=$(verilator --getenv VERILATOR_ROOT)/include
run() {
    local mode="$1" mod file path
    local q="$ctrl/$mode" io="$ecc/io_$mode"
    local -a models=() dirs=()
    for mod in observe return_check return_window; do
        cmp "$ctrl/$mod.v" "$src/$mod.v"
        file="$mod.v"
        path="$mode-$mod"
        if [[ "$mode" == rtl ]]; then
            cp "$src/$file" .
        else
            cp "$ctrl/$mod/routed.v" "$mod-routed.v"
            file="$mod-gates.v"
            cat > "$mod.ys" <<EOF
read_verilog -sv cells.v $mod-routed.v
hierarchy -check -top $mod
proc
flatten
opt_clean
splitnets
check -assert
scc -expect 0
write_verilog -noattr -simple-lhs $file
EOF
            yosys -Q -T -s "$mod.ys" > "$mod.log"
        fi
        verilator --cc --build -j 2 --top-module "$mod" --Mdir "$path" --sv "$file" \
            > "$path.log" 2>&1 || { tail -12 "$path.log"; exit 1; }
        dirs+=("-I$path")
        models+=("$path/V${mod}__ALL.a")
    done
    "${CXX:-c++}" -std=c++17 -O3 -Wall -Wextra "${dirs[@]}" -I"$q" -I"$io" \
        -isystem "$include" -isystem "$include/vltstd" speed.cpp "${models[@]}" \
        "$q/Vquadrant_test__ALL.a" "$io/Vmemory_io__ALL.a" \
        "$q/verilated.o" "$q/verilated_threads.o" -pthread -latomic -o "speed-$mode"
    "./speed-$mode" | tee "report-$mode"
}
run rtl
if [[ -r "$ctrl/gates.v" && -r "$ecc/protect-gates.v" ]]; then
    cp "$ctrl/cells.v" .
    run gates
    cmp report-rtl report-gates
fi
