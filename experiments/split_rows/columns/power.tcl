set P $::env(PDK7)
read_lef $P/lef/asap7_tech_1x_201209.lef
read_lef $P/lef/asap7sc7p5t_28_R_1x_220121a.lef
foreach c {SS FF TT} {
    foreach lib [lsort [glob "*_$c.lib"]] { read_liberty $lib }
}
read_verilog post.v
link_design burst4
foreach c {SS FF TT} { define_scene [string tolower $c] -liberty [lsort [glob "*_$c.lib"]] }
report_units
create_clock -period 1000 [get_ports clk]
set_input_transition 25 [get_ports {fetch commit from_logic from_array*}]
set_load 4 [all_outputs]
read_vcd -scope check_burst/uut switch.vcd
report_activity_annotation -report_unannotated
foreach c {ss ff tt} {report_power -scene $c -digits 6}
exit
