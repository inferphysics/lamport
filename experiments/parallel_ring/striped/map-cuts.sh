#!/bin/sh
# Run in a fresh copy of this directory with three local files in lib/.
# No downloads. Choose either the pinned YoWASP build or native Yosys.
set -eu
tool=${1:-yowasp-yosys}
case "$tool" in
  yowasp-yosys) export YOWASP_MOUNT="/work=$PWD"; path=/work/ ;;
  yosys) path= ;;
  *) echo "Usage: sh map.sh [yowasp-yosys|yosys]" >&2; exit 2 ;;
esac
for file in cuts.json raw_port.json mapped-cuts.v mapped-raw_port.v; do
    if [ -e "$file" ]; then
        echo "Use an empty build directory without $file" >&2
        exit 1
    fi
done
python3 -c 'from area import areas; areas()'
simple=${path}lib/SIMPLE.lib
inv=${path}lib/INVBUF.lib
seq=${path}lib/SEQ.lib
models="read_liberty -ignore_miss_func $simple; read_liberty -ignore_miss_func $inv; read_liberty -ignore_miss_func $seq"
for top in cuts raw_port; do
    # Keep named state bits for matching even if ABC can use inverted Q.
    case $top in
        cuts) state="w:pass_no w:count w:resume_at w:group_no w:compare w:walking w:mode" ;;
        raw_port) state="w:bad w:fault" ;;
    esac
    rtl="read_verilog -sv ${path}duplex.v"
    synth="synth -top $top -flatten -noabc"
    "$tool" -Q -p "
        $rtl
        hierarchy -check -top $top
        $synth
        setattr -set keep 1 $state
        dfflibmap -liberty $seq
        abc -script ${path}gates.abc -dont_use FA* -dont_use HA* -liberty $simple -liberty $inv
        clean
        stat -liberty $simple -liberty $inv -liberty $seq
        write_json ${path}$top.json
    "
    "$tool" -Q -p "
        $rtl
        $synth
        rename $top gold
        design -stash original
        $models
        read_json ${path}$top.json
        hierarchy -top $top -check
        flatten
        proc
        opt
        rename $top gate
        design -copy-from original -as gold gold
        equiv_make gold gate equiv
        hierarchy -top equiv
        equiv_induct -seq 2
        equiv_simple -short -seq 2
        equiv_status -assert
    "
"$tool" -Q -p "
    $models
    read_json ${path}$top.json
    hierarchy -top $top -check
    flatten
    proc
    opt
    check -assert
    write_verilog -noattr ${path}mapped-$top.v
"
done
python3 -B - <<'PY'
from area import areas, count
from decimal import Decimal
lib = areas()
gross = (count("cuts", lib) + 16 * count("raw_port", lib)) * Decimal("2.75")
print(f"Total after reserve and utilization: {gross:.6f} um^2")
if gross > 60000:
    raise ValueError("Does not fit the BIST allowance")
PY
