module raw_test (
    input wire clk, input wire reset, input wire start, input wire swap,
    input wire links_only, input wire short_chain, input wire force_cold, input wire full_open,
    output wire run, output wire refresh, output wire done,
    output wire complete, output wire [2:0] tier,
    output wire [10:0] line, output wire [5:0] bank, output wire [3:0] col,
    output wire [3:0] code, output wire [15:0] enabled,
    output wire [15:0] activate, output wire restore,
    output wire [15:0] reads, output wire [15:0] writes, output wire [15:0] close_after,
    output wire [1:0] pattern, output wire inverse, output wire [10:0] walking,
    output wire [10:0] row,
    output wire write_page, output wire [15:0] mask,
    output wire [2:0] plane, output wire [4:0] pair_id, output wire reuse_row,
    output wire hold_next, output wire last_in_group, output wire [3:0] bank_group
);
    screen_order order_unit (.*);
    test_timing root_unit (.*);
    test_decode sample (.*);
endmodule
