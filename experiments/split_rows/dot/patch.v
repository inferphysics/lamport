// 2 rows, 2 columns of independent arithmetic lanes, with systolic inputs and vertical drain.
module patch (
    input wire clk,
    input wire [15:0] left, up,
    input wire [99:0] drain_a,
    input wire [97:0] drain_b,
    input wire [1:0] first, shift,
    output wire [15:0] right, down,
    output wire [1:0] next_first, next_shift,
    output wire [99:0] row_a,
    output wire [97:0] row_b
);
    wire [15:0] hor, ver;
    wire [1:0] start0, shift0;
    wire [99:0] partial_a;
    wire [97:0] partial_b;
    dot_lane a(clk,left[7:0],up[7:0],drain_a[49:0],drain_b[48:0],first[0],shift[0],hor[7:0],ver[7:0],start0[0],shift0[0],partial_a[49:0],partial_b[48:0]);
    dot_lane b(clk,hor[7:0],up[15:8],drain_a[99:50],drain_b[97:49],start0[0],shift0[0],right[7:0],ver[15:8],next_first[0],next_shift[0],partial_a[99:50],partial_b[97:49]);
    dot_lane c(clk,left[15:8],ver[7:0],partial_a[49:0],partial_b[48:0],first[1],shift[1],hor[15:8],down[7:0],start0[1],shift0[1],row_a[49:0],row_b[48:0]);
    dot_lane d(clk,hor[15:8],ver[15:8],partial_a[99:50],partial_b[97:49],start0[1],shift0[1],right[15:8],down[15:8],next_first[1],next_shift[1],row_a[99:50],row_b[97:49]);
endmodule
