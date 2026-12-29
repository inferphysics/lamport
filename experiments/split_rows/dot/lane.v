// Signed E4M3FN inputs. One sum bit at position 0 represents 2^-18.
// A single cell in a vertical drain chain, with sign-extended exact products.
// Empty slots shift redundant sums from the preceding row.
module dot_lane (
    input wire clk,
    input wire [7:0] left, up,
    input wire [49:0] drain_a,
    input wire [49:1] drain_b,
    input wire first, shift,
    output reg [7:0] right, down,
    output reg next_first, next_shift,
    output reg [49:0] row_a,
    output reg [49:1] row_b
);
    function [3:0] scale;
       input [3:0] e;
       begin scale = (|e) ? (e - 4'd1) : 4'd0; end
    endfunction
    wire [3:0] ma = {|right[6:3],right[2:0]};
    wire [3:0] mb = {|down[6:3],down[2:0]};
    reg [3:0] low0, low1, high0, high1;
    reg [7:0] mag1;
    reg [3:0] ex, ey;
    reg [4:0] shift1;
    reg sign0, sign1;
    reg [8:0] product2;
    reg [4:0] shift2;
    reg [11:0] shifted3;
    reg [2:0] shift3;
    reg [23:0] shifted4;
    reg shift4;
    reg [36:0] offset5;
    reg [5:0] starts, shifts;
    wire [49:0] term = {{13{offset5[36]}},offset5};
    wire [49:0] total = starts[5] ? 50'b0 : row_a;
    wire [49:0] carry = starts[5] ? 50'b0 : {row_b,1'b0};
    wire [48:0] mix = (total[48:0] & carry[48:0]) |
                      ((total[48:0] ^ carry[48:0]) & term[48:0]);
    always @(posedge clk) begin
        right <= left;
        down <= up;
        next_first <= first;
        next_shift <= shift;
        low0 <= ma[1:0] * mb[1:0];
        low1 <= ma[1:0] * mb[3:2];
        high0 <= ma[3:2] * mb[1:0];
        high1 <= ma[3:2] * mb[3:2];
        ex <= scale(right[6:3]);
        ey <= scale(down[6:3]);
        sign0 <= right[7] ^ down[7];
        mag1 <= {high1,low0} + {2'b00,low1,2'b00} + {2'b00,high0,2'b00};
        shift1 <= {1'b0,ex} + {1'b0,ey};
        sign1 <= sign0;
        product2 <= sign1 ? (9'd0 - {1'b0,mag1}) : {1'b0,mag1};
        shift2 <= shift1;
        shifted3 <= {{3{product2[8]}},product2} << shift2[1:0];
        shift3 <= shift2[4:2];
        shifted4 <= {{12{shifted3[11]}},shifted3} << {shift3[1:0],2'd0};
        shift4 <= shift3[2];
        offset5 <= {{13{shifted4[23]}},shifted4} << {shift4,4'd0};
        starts <= {starts[4:0],next_first};
        shifts <= {shifts[4:0],next_shift};
        row_a <= shifts[5] ? drain_a : (total ^ carry ^ term);
        row_b <= shifts[5] ? drain_b : mix;
    end
endmodule
