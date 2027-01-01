// Compose one 32-row strip. The panel has 32 such strips.
// 'new_paths' selects four 8-row chains or a single chain.
// Extra B registers on rows 0/8/16/24 are included in the issue offsets.
module strip (
    input wire clk, even_clk, odd_clk,
    input wire new_paths,
    input wire [255:0] left,
    input wire [63:0] top,
    input wire [31:0] first,
    input wire shift,
    input wire [7:0] scale_even,scale_odd,
    output wire [255:0] east,
    output wire [31:0] next_first, next_shift,
    output wire [31:0] even_value,odd_value
);
    wire [15:0] carry_down [0:16];
    wire [99:0] da [0:16];
    function [48:0] expand;
        input [11:0] compact;
        integer i;
        begin
            expand = 49'b0;
            for (i=0; i<12; i=i+1)
                expand[4*(i+1)-1] = compact[i];
        end
    endfunction
    wire [23:0] db [0:16];
    assign da[0]=0;
    assign db[0]=0;
    assign carry_down[0]=0;
    for (genvar i=0; i<16; i=i+1) begin : pairs
        wire [15:0] vertical;
        if (i%4==0) begin : relay
            wire control;
            assign control = (i==0) || new_paths;
            feed bridge(.clk(clk),.paths(control),.x(carry_down[i]),
                        .y(top[(i/4)*16+:16]),.z(vertical));
        end else begin : pass
            assign vertical=carry_down[i];
        end
        patch group4(.clk(clk),.left(left[i*16+:16]),.up(vertical),
            .drain_a(da[i]),.drain_b(db[i]),.first(first[2*i+:2]),.shift({2{shift}}),
            .right(east[i*16+:16]),.down(carry_down[i+1]),
            .next_first(next_first[2*i+:2]),.next_shift(next_shift[2*i+:2]),
            .row_a(da[i+1]),.row_b(db[i+1]));
    end
    finish_dot even(.clk(even_clk),.a(da[16][49:0]),.b(expand(db[16][11:0])),
                    .scale(scale_even),.value(even_value));
    finish_dot odd(.clk(odd_clk),.a(da[16][99:50]),.b(expand(db[16][23:12])),
                    .scale(scale_odd),.value(odd_value));
endmodule
