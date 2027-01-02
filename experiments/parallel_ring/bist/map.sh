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
for file in ring_timer.json ring_lane.json mapped.v; do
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
for top in ring_timer ring_lane; do
    # Keep named state bits for matching even if ABC can use inverted Q.
    case $top in
        ring_timer) state="w:tick w:order.run w:order.cursor w:order.element w:order.turn w:order.second w:used w:sweeping" ;;
        ring_lane) state="w:first w:ready w:mismatch" ;;
    esac
    rtl="read_verilog -sv ${path}bist.v"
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
done
python3 area.py
"$tool" -Q -p "
    $models
    read_json ${path}ring_lane.json
    hierarchy -top ring_lane -check
    flatten
    proc
    opt
    check -assert
    write_verilog -noattr ${path}mapped.v
"
