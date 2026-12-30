# Local clock tree, placement, detailed routing and SPEF. SRAM is outside this block.
set top $::env(BLOCK)
set P $::env(PDK7)
set L $::env(LIB7)
read_lef $P/asap7_tech_1x_201209.lef
read_lef $P/asap7sc7p5t_28_R_1x_220121a.lef
foreach c {SS FF TT} {
  foreach lib [lsort [glob "$L/*_RVT_${c}_*lib"]] { read_liberty $lib }
}
if {[info exists ::env(POWER_ONLY)]} {
  read_verilog routed.v
} else {
  read_verilog net.v
}
link_design $top
foreach c {SS FF TT} { define_scene [string tolower $c] -liberty [lsort [glob "$L/*_RVT_${c}_*lib"]] }
report_units


create_clock -period 1000 [get_ports clk]
set_clock_uncertainty -setup 50 [get_clocks clk]
set_clock_uncertainty -hold 25 [get_clocks clk]
if {$top eq "protect"} {
  set inputs [get_ports {read payload* check_in* location*}]
} else {
  set inputs [get_ports {page* beat*}]
}
set_input_transition -max 100 $inputs
set_input_transition -min 5 $inputs
set_input_delay -clock clk -max 400 $inputs
set_input_delay -clock clk -min 140 $inputs
set_output_delay -clock clk -max 400 [all_outputs]
set_output_delay -clock clk -min -75 [all_outputs]
set_load -max 5 [all_outputs]
set_load -min 0.1 [all_outputs]
if {[info exists ::env(POWER_ONLY)]} {
  set_propagated_clock [all_clocks]
  foreach c {ss ff tt} { read_spef -scene $c lane.spef }
  if {$top eq "protect"} {
    read_vcd -scope toggle/uut switch.vcd
  } else {
    read_vcd -scope toggle_address/uut switch.vcd
  }
  report_activity_annotation -report_unannotated
  foreach c {ss ff tt} { report_power -scene $c -digits 5 }
  exit
}
if {$top eq "protect"} {
  initialize_floorplan -die_area {0 0 114.048 113.940} -core_area {0.216 0.270 113.832 113.670} -site asap7sc7p5t
} else {
  initialize_floorplan -die_area {0 0 35.424 35.64} -core_area {0.216 0.270 35.208 35.37} -site asap7sc7p5t
}
source "$P/make_tracks.tcl"
source "$P/setRC.tcl"
set ::env(TAP_CELL_NAME) TAPCELL_ASAP7_75t_R
set ::env(MACRO_ROWS_HALO_X) 0
set ::env(MACRO_ROWS_HALO_Y) 0
source "$P/tapcell.tcl"
source "$P/grid_strategy-M1-M2-M5-M6.tcl"
pdngen
set_routing_layers -clock M4-M7 -signal M2-M7
set_global_routing_layer_adjustment M2-M7 0.25
place_pins -hor_layers M4 -ver_layers M5
set density 0.58
global_placement -density $density
estimate_parasitics -placement
remove_buffers
repair_design -slew_margin 20 -cap_margin 20
detailed_placement
check_placement -verbose
estimate_parasitics -placement
report_checks -digits 2
report_design_area
clock_tree_synthesis -root_buf BUFx4_ASAP7_75t_R -buf_list {BUFx4_ASAP7_75t_R BUFx8_ASAP7_75t_R} -sink_clustering_enable -sink_clustering_size 20 -sink_clustering_max_diameter 8
set_propagated_clock [all_clocks]
detailed_placement
estimate_parasitics -placement
repair_timing -setup -setup_margin 25
repair_timing -hold -hold_margin 38 -max_buffer_percent 80
repair_timing -setup -setup_margin 36
detailed_placement
check_placement -verbose
global_route -congestion_iterations 40
estimate_parasitics -global_routing
report_design_area
report_checks -digits 2
report_checks -digits 2 -path_delay min
write_db global.odb
detailed_route -output_drc lane.drc -droute_end_iter 40 -via_in_pin_bottom_layer M1 -via_in_pin_top_layer M1
write_db routed.odb
write_def lane.def
write_verilog routed.v
define_process_corner -ext_model_index 0 X
set_extraction_rules_file "$P/rcx_patterns.rules"
extract_parasitics
write_spef lane.spef
foreach c {ss ff tt} { read_spef -scene $c lane.spef }
check_power_grid -net VDD -dont_require_terminals
check_power_grid -net VSS -dont_require_terminals
report_checks -digits 3 -path_delay max
report_checks -digits 3 -path_delay min
report_design_area
foreach c {ss ff tt} {
 puts "Timing $c"
 report_checks -digits 3 -scene $c -path_delay max
 report_checks -digits 3 -scene $c -path_delay min
 report_power -scene $c -digits 5

}
exit
