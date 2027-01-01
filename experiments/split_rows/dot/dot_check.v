module dot_check(
    input wire clk,
    input wire [7:0] l,u,
    input wire start,take,
    input wire [49:0] dra,fa,
    input wire [48:0] drb,fb,
    input wire [7:0] scale,
    output wire [49:0] aout,xa0,xa1,
    output wire [48:0] bout,xb0,xb1,
    output wire [7:0] r,d,
    output wire new_start,new_take,
    output wire [31:0] fout,
    input wire [15:0] p,q,
    input wire [1:0] init,move,
    output wire [15:0] east,south
);
    function [48:0] expand;
        input [11:0] compact;
        integer i;
        begin
            expand = 49'b0;
            for (i=0; i<12; i=i+1)
                expand[4*(i+1)-1] = compact[i];
        end
    endfunction
    wire [11:0] carry, incoming;
    wire [23:0] partial;
    genvar j;
    for (j=0; j<12; j=j+1) begin : inputs
        assign incoming[j] = drb[4*(j+1)-1];
    end
    assign bout = expand(carry);
    assign xb0 = expand(partial[11:0]);
    assign xb1 = expand(partial[23:12]);
    wire [1:0] more,go;
    dot_lane standalone(clk,l,u,dra,incoming,start,take,r,d,new_start,new_take,aout,carry);
    finish_dot rounder(.clk(clk),.a(fa),.b(fb),.scale(scale),.value(fout));
    patch group4(.clk(clk),.left(p),.up(q),.drain_a(100'b0),.drain_b(24'b0),
                 .first(init),.shift(move),.right(east),.down(south),
                 .next_first(more),.next_shift(go),.row_a({xa1,xa0}),.row_b(partial));
endmodule
