# ASAP7 prediction. Set BLOCK, MODE, PDK7, LIB7. Run in a separate build directory.
set top $::env(BLOCK)
set mode $::env(MODE)
set P $::env(PDK7)
set L $::env(LIB7)
read_lef $P/asap7_tech_1x_201209.lef
read_lef $P/asap7sc7p5t_28_R_1x_220121a.lef
foreach c {SS FF TT} {
  foreach lib [lsort [glob "$L/*_RVT_${c}_*lib"]] { read_liberty $lib }
}
if {$mode eq "layout"} {
  read_verilog net.v
} else {
  read_verilog routed.v
}
link_design $top
foreach c {SS FF TT} { define_scene [string tolower $c] -liberty [lsort [glob "$L/*_RVT_${c}_*lib"]] }
report_units

if {$mode eq "boundary"} {
  set load 3.50
  if {$top eq "finish_dot"} {
    create_clock -period 1000 [get_ports clk]
    set inputs [get_ports {a* b* scale*}]
    set load 5
  } elseif {$top eq "rotate_ports"} {
    create_clock -period 1000 [get_ports clk]
    set inputs [get_ports {data* start*}]
    set load 5
  } elseif {$top eq "stagger"} {
    create_clock -period 500 [get_ports clk]
    set inputs [get_ports {both* odd used}]
  } else {
    create_clock -period 500 [get_ports clk]
    if {$top eq "feed"} {
      set_input_delay -clock clk -max 220 [get_ports paths]
      set_input_delay -clock clk -min 98 [get_ports paths]
      set_input_transition 40 [get_ports paths]
      set inputs [get_ports {x* y*}]
    } else {
      set inputs [get_ports {left* up* drain* first* shift*}]
    }
  }
  # With zero external delays, max slack at a receiver is latest arrival.
  # Negative min slack is the earliest allowable arrival, with sign reversed.
  set_input_transition -max 150 $inputs
  set_input_transition -min 0.1 $inputs
  set_input_delay -clock clk 0 $inputs
  set_output_delay -clock clk 0 [all_outputs]
  set_load -max $load [all_outputs]
  set_load -min 0.01 [all_outputs]
  set_propagated_clock [all_clocks]
  foreach c {ss ff tt} { read_spef -scene $c lane.spef }
  check_setup -verbose
  report_check_types -max_slew -max_capacitance -violators -digits 4
  foreach c {ss ff tt} {
    foreach path {max min} {
      puts "Xfer $c $path"
      report_checks -fields {slew capacitance} -digits 4 -format full \
        -group_path_count 2000 -endpoint_path_count 2 -unique_edges_to_endpoint \
        -scene $c -to [all_outputs] -path_delay $path > out-$c-$path.txt
      report_checks -fields {slew capacitance input_pin} -digits 3 -scene $c \
        -to [all_outputs] -path_delay $path
      report_checks -fields {slew capacitance input_pin} -digits 3 -scene $c \
        -from $inputs -path_delay $path
    }
  }
  exit
}
switch $top {
  patch {
    create_clock -period 500 [get_ports clk]
    set_clock_uncertainty -setup 25 [get_clocks clk]
    set_clock_uncertainty -hold 12.5 [get_clocks clk]
    set inputs [get_ports {left* up* drain* first* shift*}]
    set_input_transition -max 125 $inputs
    set_input_transition -min 3 $inputs
    set_input_delay -clock clk -max 375 $inputs
    set_input_delay -clock clk -min 185 $inputs
    set_output_delay -clock clk -max 110 [all_outputs]
    set_output_delay -clock clk -min -90 [all_outputs]
    set_load -max 3.5 [all_outputs]
    set_load -min 0.01 [all_outputs]
    set_max_transition 125 [all_outputs]
  }
  feed {
    create_clock -period 500 [get_ports clk]
    set_clock_uncertainty -setup 25 [get_clocks clk]
    set_clock_uncertainty -hold 18 [get_clocks clk]
    set inputs [get_ports {x* y* paths}]
    set_input_transition -max 125 $inputs
    set_input_transition -min 3 $inputs
    set_input_delay -clock clk -max 362 $inputs
    set_input_delay -clock clk -max 220 [get_ports paths]
    set_input_delay -clock clk -min 98 $inputs
    set_output_delay -clock clk -max 125 [all_outputs]
    set_output_delay -clock clk -min -105 [all_outputs]
    set_load -max 5.0 [all_outputs]
    set_load -min 0.01 [all_outputs]
    set_max_transition 125 [all_outputs]
  }
  finish_dot {
    create_clock -period 1000 [get_ports clk]
    set_clock_uncertainty -setup 50 [get_clocks clk]
    set_clock_uncertainty -hold 25 [get_clocks clk]
    set inputs [get_ports {a* b* scale*}]
    set_input_transition -max 155 $inputs
    set_input_transition -min 8 $inputs
    set_input_delay -clock clk -max 875 $inputs
    set_input_delay -clock clk -min 116 $inputs
    set_output_delay -clock clk -max 250 [all_outputs]
    set_output_delay -clock clk -min -60 [all_outputs]
    set_load 5 [all_outputs]
  }
  rotate_ports {
    create_clock -period 1000 [get_ports clk]
    set_clock_uncertainty -setup 50 [get_clocks clk]
    set_clock_uncertainty -hold 25 [get_clocks clk]
    set inputs [get_ports {data* start*}]
    set_input_transition -max 100 $inputs
    set_input_transition -min 5 $inputs
    set_input_delay -clock clk -max 350 $inputs
    set_input_delay -clock clk -min 140 $inputs
    set_output_delay -clock clk -max 400 [all_outputs]
    set_output_delay -clock clk -min -75 [all_outputs]
    set_load -max 5 [all_outputs]
    set_load -min 0.1 [all_outputs]
    set_max_transition 100 [all_outputs]
  }
  stagger {
    create_clock -period 500 [get_ports clk]
    set_clock_uncertainty -setup 25 [get_clocks clk]
    set_clock_uncertainty -hold 15 [get_clocks clk]
    set inputs [get_ports {odd used both*}]
    set_input_transition -max 100 $inputs
    set_input_transition -min 1 $inputs
    set_input_delay -clock clk -max 212 $inputs
    set_input_delay -clock clk -min 135 $inputs
    set_output_delay -clock clk -max 90 [all_outputs]
    set_output_delay -clock clk -min -73 [all_outputs]
    set_load -max 3.5 [all_outputs]
    set_load -min 0.01 [all_outputs]
    set_max_transition 100 [all_outputs]
  }
  default {error "unknown block"}
}

if {$mode eq "power"} {
  set_propagated_clock [all_clocks]
  foreach c {ss ff tt} { read_spef -scene $c lane.spef }
  if {$top eq "feed"} {
    read_vcd -scope move_bits/uut switch.vcd
  } elseif {$top in {rotate_ports stagger}} {
    read_vcd -scope moving/uut switch.vcd
  } else {
    read_vcd -scope switching/uut switch.vcd
  }
  report_activity_annotation -report_unannotated
  foreach c {ss ff tt} { report_power -scene $c -digits 5 }
  exit
}
if {$mode ne "layout"} {error "unknown mode"}
switch $top {
  patch {
    initialize_floorplan -die_area {0 0 32.832 25.380} -core_area {0.216 0.270 32.616 25.110} -site asap7sc7p5t
  }
  feed {
    initialize_floorplan -die_area {0 0 32.832 2.70} -core_area {0.216 0.270 32.616 2.43} -site asap7sc7p5t
  }
  finish_dot {
    initialize_floorplan -die_area {0 0 16.416 51.840} -core_area {0.216 0.270 16.200 51.570} -site asap7sc7p5t
  }
  rotate_ports {
    initialize_floorplan -die_area {0 0 24.192 25.920} -core_area {0.216 0.270 23.976 25.650} -site asap7sc7p5t
  }
  stagger {
    initialize_floorplan -die_area {0 0 131.328 2.970} -core_area {0.216 0.270 131.112 2.700} -site asap7sc7p5t
  }
  default {error "unknown block"}
}
source "$P/make_tracks.tcl"
source "$P/setRC.tcl"
set ::env(TAP_CELL_NAME) TAPCELL_ASAP7_75t_R
set ::env(MACRO_ROWS_HALO_X) 0
set ::env(MACRO_ROWS_HALO_Y) 0
source "$P/tapcell.tcl"
if {$top in {feed stagger}} {
  # Leave the vertical M5 windows clear of power for the panel wires.
  add_global_connection -net VDD -inst_pattern {.*} -pin_pattern {^VDD$} -power
  add_global_connection -net VSS -inst_pattern {.*} -pin_pattern {^VSS$} -ground
  global_connect
  set_voltage_domain -name CORE -power VDD -ground VSS
  define_pdn_grid -name top -voltage_domains CORE -pins M6
  foreach m {M1 M2} {
    add_pdn_stripe -grid top -layer $m -width 0.018 -pitch 0.54 -offset 0 -followpins
  }
  add_pdn_stripe -grid top -layer M5 -width 0.12 -spacing 0.072 -pitch 16.416 -offset 1.260
  add_pdn_stripe -grid top -layer M6 -width 0.288 -spacing 0.096 -pitch 5.4 -offset 0.513
  foreach pair {{M1 M2} {M2 M5} {M5 M6}} { add_pdn_connect -grid top -layers $pair }
} else {
  source "$P/grid_strategy-M1-M2-M5-M6.tcl"
}
pdngen
set_routing_layers -clock M4-M7 -signal M2-M7
set_global_routing_layer_adjustment M2-M7 0.25
proc put_io {name x y metal} {
  set size [expr {$metal == "M5" ? "0.024 0.084" : "0.084 0.024"}]
  place_pin -pin_name $name -location [list $x $y] -layer $metal -pin_size $size -force_to_die_boundary
}
proc top_x {col bit} { return [expr {(3036+16416*$col+96*$bit)*0.001}] }
proc pin {a n} { return [format {%s[%d]} $a $n] }
switch $top {
  patch {
    for {set col 0} {$col < 2} {incr col} {
      foreach {a b n s} {drain_a row_a 50 0 drain_b row_b 12 50 up down 8 99} {
        for {set i 0} {$i < $n} {incr i} {
          set k [expr {$n*$col+$i}]
          set x [top_x $col [expr {$s == 50 ? 4*($i+1)+49 : $i+$s}]]
          put_io [pin $a $k] $x 25.338 M5
          put_io [pin $b $k] $x 0.042 M5
        }
      }
      foreach {a b n s} {left right 8 0 first next_first 1 8 shift next_shift 1 9} {
        for {set i 0} {$i < $n} {incr i} {
          set k [expr {$n*$col+$i}]
          set y [expr {(5700+12672*$col+144*($i+$s))*0.001}]
          put_io [pin $a $k] 0.042 $y M4
          put_io [pin $b $k] 32.790 $y M4
        }
      }
    }
    put_io clk 0.042 12.690 M4
  }
  feed {
    for {set col 0} {$col<2} {incr col} {
      for {set i 0} {$i<8} {incr i} {
        set ix [expr {$i+8*$col}]
        set x [top_x $col [expr {99+$i}]]
        put_io [pin x $ix] $x 2.658 M5
        put_io [pin z $ix] $x 0.042 M5
        put_io [pin y $ix] [expr {$x+1.44}] 2.658 M5
      }
    }
    create_obstruction -layer M5 -region {3.024 0 12.456 2.700}
    create_obstruction -layer M5 -region {19.440 0 28.872 2.700}
    put_io clk 0.042 1.260 M4
    put_io paths 32.790 1.644 M4
  }
  finish_dot {
    foreach {a n s lo} {a 50 0 0 b 49 50 1 scale 8 99 0} {
      for {set i 0} {$i < $n} {incr i} {
        set x [top_x 0 [expr {$i+$s}]]
        if {$a eq "scale"} {set x [expr {$x+1.44}]}
        put_io [pin $a [expr {$i+$lo}]] $x 51.798 M5
      }
    }
    for {set i 0} {$i < 32} {incr i} {
      put_io [pin value $i] [top_x 0 [expr {23+2*$i}]] 0.042 M5
    }
    put_io clk 0.042 25.884 M4
  }
  rotate_ports {
    place_pins -hor_layers M4 -ver_layers M5
  }
  stagger {
    # Leave 99 drain and eight operand tracks clear in each column.
    for {set c 0} {$c<8} {incr c} {
      set low [expr {16.416*$c+3.024}]
      set high [expr {16.416*$c+13.224}]
      create_obstruction -layer M5 -region [list $low 0 $high 2.970]
      for {set j 0} {$j<8} {incr j} {
          set k [expr {$c*8+$j}]
          put_io [pin aligned $k] [top_x $c [expr {114+$j}]] 0.042 M5
          put_io [pin both $k] [top_x $c [expr {122+$j}]] 2.928 M5
          put_io [pin both [expr {64+$k}]] [top_x $c [expr {130+$j}]] 2.928 M5
      }
    }
    put_io clk 65.676 2.928 M5
    put_io odd 65.868 2.928 M5
    put_io used 66.060 2.928 M5
  }
  default {error "unknown block"}
}
set density [expr {$top eq "finish_dot" ? 0.75 : ($top eq "patch" ? 0.77 : 0.60)}]
if {$top in {rotate_ports stagger}} { set density 0.58 }
global_placement -density $density
estimate_parasitics -placement
remove_buffers
if {$top eq "stagger"} { buffer_ports -inputs }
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
switch $top {
  patch {
    repair_timing -hold -hold_margin 16 -max_buffer_percent 45
  }
  feed {
    repair_timing -hold -hold_margin 26 -max_buffer_percent 80
  }
  finish_dot {
    repair_timing -hold -allow_setup_violations -hold_margin 22 -max_buffer_percent 55
  }
  rotate_ports - stagger {
    repair_timing -hold -hold_margin 30 -max_buffer_percent 80
  }
  default {error "unknown block"}
}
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
 write_timing_model -scene $c -library_name tiled_$c -cell_name $top $c.lib
}
exit
