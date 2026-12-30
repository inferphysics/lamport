#!/usr/bin/env bash
# Run after the control and ECC checks. No installation or network access.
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
cp "$src/speed.cpp" "$src/observe.v" "$work/"
cd "$work"
include=$(verilator --getenv VERILATOR_ROOT)/include
run() {
    local mode="$1" rtl="$2"
    local q="$ctrl/$mode" io="$ecc/io_$mode"
    verilator --cc --build -j 2 --top-module observe --Mdir "$mode" --sv "$rtl" \
        > "$mode.log" 2>&1 || { tail -12 "$mode.log"; exit 1; }
    "${CXX:-c++}" -std=c++17 -O3 -Wall -Wextra -I"$mode" -I"$q" -I"$io" \
        -isystem "$include" -isystem "$include/vltstd" speed.cpp "$mode/Vobserve__ALL.a" \
        "$q/Vquadrant_test__ALL.a" "$io/Vmemory_io__ALL.a" \
        "$q/verilated.o" "$q/verilated_threads.o" -pthread -latomic -o "speed-$mode"
    "./speed-$mode" | tee "report-$mode"
}
run rtl observe.v
if [[ -r "$ctrl/gates.v" && -r "$ecc/protect-gates.v" ]]; then
    cmp "$ctrl/observe.v" observe.v
    cp "$ctrl/observe/routed.v" "$ctrl/cells.v" .
    cat > join.ys <<'EOF'
read_verilog -sv cells.v routed.v
hierarchy -check -top observe
proc
flatten
opt_clean
splitnets
check -assert
scc -expect 0
write_verilog -noattr -simple-lhs gates.v
EOF
    yosys -Q -T -s join.ys > join.log
    run gates gates.v
    cmp report-rtl report-gates
fi
