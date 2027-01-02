#!/bin/sh
# Run in a fresh directory with stripes.v, area.py, gates.abc and lib/.
set -eu
tool=${1:-yowasp-yosys}
case "$tool" in
  yowasp-yosys) export YOWASP_MOUNT="/work=$PWD"; p=/work/ ;;
  yosys) p= ;;
  *) echo "Usage: sh map.sh [yowasp-yosys|yosys]" >&2; exit 2 ;;
esac
for name in stripe_port.json cells.v; do
    if [ -e "$name" ]; then
        echo "Refusing to overwrite $name" >&2
        exit 1
    fi
done
python3 -B -c 'from area import areas; areas()'
a=${p}lib/SIMPLE.lib
b=${p}lib/INVBUF.lib
c=${p}lib/SEQ.lib
rtl="read_verilog -sv ${p}stripes.v"
build="synth -top stripe_port -flatten -noabc"
libs="read_liberty -ignore_miss_func $a; read_liberty -ignore_miss_func $b; read_liberty -ignore_miss_func $c"
"$tool" -Q -p "
    $rtl
    hierarchy -check -top stripe_port
    $build
    dfflibmap -liberty $c
    abc -script ${p}gates.abc -dont_use FA* -dont_use HA* -liberty $a -liberty $b
    clean
    stat -liberty $a -liberty $b -liberty $c
    write_json ${p}stripe_port.json
"
python3 -B -c 'from area import areas, count; count("stripe_port", areas())'
"$tool" -Q -p "
    $rtl
    $build
    rename stripe_port gold
    design -stash original
    $libs
    read_json ${p}stripe_port.json
    hierarchy -top stripe_port -check
    flatten
    proc
    opt
    rename stripe_port gate
    design -copy-from original -as gold gold
    equiv_make gold gate equiv
    hierarchy -top equiv
    equiv_induct -seq 2
    equiv_simple -short -seq 2
    equiv_status -assert
"
"$tool" -Q -p "
    $libs
    read_json ${p}stripe_port.json
    hierarchy -top stripe_port -check
    flatten
    proc
    opt
    check -assert
    write_verilog -noattr ${p}cells.v
"
