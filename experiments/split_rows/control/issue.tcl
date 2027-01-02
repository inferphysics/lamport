# Local clock tree, placement, detailed routing and SPEF. SRAM is outside this block.
set top $::env(BLOCK)
set P $::env(PDK7)
set L $::env(LIB7)
read_lef $P/asap7_tech_1x_201209.lef
read_lef $P/asap7sc7p5t_28_R_1x_220121a.lef
foreach c {SS FF TT} {
  foreach lib [lsort [glob "$L/*_RVT_${c}_*lib"]] { read_liberty $lib }
}
read_verilog net.v
link_design $top
foreach c {SS FF TT} { define_scene [string tolower $c] -liberty [lsort [glob "$L/*_RVT_${c}_*lib"]] }
report_units


create_clock -period 1000 [get_ports clk]
set_clock_uncertainty -setup 50 [get_clocks clk]
set_clock_uncertainty -hold 25 [get_clocks clk]
if {$top eq {return_window}} {
 set inputs [get_ports {clear opened valid* inverse select_page}]
} elseif {$top eq {return_check}} {
 set inputs [get_ports {phase left right payload* clear valid}]
} elseif {$top eq {observe}} {
 set inputs [get_ports {clear receive_data* corrected* poison*}]
} elseif {$top eq {stream_issue}} {
 set inputs [get_ports {reset prepare start epoch_reset phase* row_base* writer_pc* reader_pc* writer_word* reader_word*}]
} elseif {$top eq {redirect}} {
 set inputs [get_ports {reset load lock entry* op* plane* half row*}]
} else {
 set inputs [get_ports {reset op* plane* row* pair_no* destination* enable*}]
}
set_input_transition -max 100 $inputs
set_input_transition -min 5 $inputs
set_input_delay -clock clk -max 400 $inputs
set_input_delay -clock clk -min 140 $inputs
set_output_delay -clock clk -max 400 [all_outputs]
set_output_delay -clock clk -min -75 [all_outputs]
set_load -max 5 [all_outputs]
set_load -min 0.1 [all_outputs]
if {$top eq {return_window}} {
 initialize_floorplan -die_area {0 0 8.640 8.640} -core_area {0.216 0.270 8.424 8.370} -site asap7sc7p5t
} elseif {$top eq {return_check}} {
 initialize_floorplan -die_area {0 0 6.912 8.640} -core_area {0.216 0.270 6.696 8.370} -site asap7sc7p5t
} elseif {$top eq {observe}} {
 initialize_floorplan -die_area {0 0 9.936 9.990} -core_area {0.216 0.270 9.720 9.720} -site asap7sc7p5t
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
repair_timing -hold -hold_margin 30 -max_buffer_percent 80
repair_timing -setup -setup_margin 22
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
