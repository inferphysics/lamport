// Signed E4M3FN inputs. One sum bit at position 0 represents 2^-18.
// A single cell in a vertical drain chain, with sign-extended exact products.
// Drain selects the preceding row. The top row receives zero.
// Shift 32 times before use and once for each result in every column.
module dot_lane (
    input wire clk,
    input wire [7:0] left, up,
    input wire [49:0] drain_a,
    input wire [11:0] drain_b,
    input wire shift,
    output reg [7:0] right, down,
    output reg next_shift,
    output reg [49:0] row_a,
    output reg [11:0] row_b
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
    reg [5:0] shifts;
    wire [49:0] term = {{13{offset5[36]}},offset5};
    // Each nibble with an outgoing carry stores just one extra bit.
    // carry j has value 2^(4*j + 4). The top two bits wrap at 50.
    wire [49:0] next_a;
    wire [11:0] next_b;
    genvar j;
    generate
        for (j = 0; j < 12; j = j+1) begin : chunk
            wire c;
            if (j == 0) assign c = 1'b0;
            else assign c = row_b[j-1];
            assign {next_b[j], next_a[4*j+:4]} =
                row_a[4*j+:4] + term[4*j+:4] + {{4{1'b0}}, c};
        end
    endgenerate
    assign next_a[49:48] = row_a[49:48] + term[49:48] + {1'b0, row_b[11]};
    always @(posedge clk) begin
        right <= left;
        down <= up;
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
        shifts <= {shifts[4:0],next_shift};
        row_a <= shifts[5] ? drain_a : next_a;
        row_b <= shifts[5] ? drain_b : next_b;
    end

    // Prove one update from an arbitrary register state. No reset assumed.
    // Only the comparison enable gets an initial value.
`ifdef CHECK_STEP
    function [49:0] carry_value;
        input [11:0] value;
        integer h;
        begin
            carry_value = 50'd0;
            for (h = 0; h < 12; h = h+1)
                carry_value[4*(h+1)] = value[h];
        end
    endfunction
    wire [49:0] represented = row_a + carry_value(row_b);
    wire [49:0] arriving = drain_a + carry_value(drain_b);
    reg [49:0] expected;
    reg valid;
    initial valid = 0;
    always @(posedge clk) begin
        expected <= shifts[5] ? arriving : represented + term;
        valid <= 1'b1;
    end
    always @* if (valid) assert(represented == expected);
    // Unknown power-on state. Lift the one-cell update to an
    // arbitrary chain by checking the two induction cases:
    // (1) within the cleared prefix, hold through a zero product
    // (2) extend the prefix by one when the predecessor is zero.
    // The source of row 0 is hardwired to zero in strip.v.
    reg clean_step;
    initial clean_step = 0;
    always @(posedge clk) begin
        clean_step <= shifts[5] ? (drain_a == 0 && drain_b == 0)
                               : (row_a == 0 && row_b == 0 && term == 0);
    end
    always @* if (clean_step) assert(row_a == 0 && row_b == 0);

    // Independent seven-edge history of the registered inputs. At
    // the following edge, zero times any input must be zero. A high
    // drain request must take priority regardless of that product.
    reg [6:0] no_product, move;
    reg [6:0] primed;
    initial primed=0;
    always @(posedge clk) begin
        primed <= {primed[5:0],1'b1};
        move <= {move[5:0],shift};
        no_product <= {no_product[5:0],left[6:0]==0 || up[6:0]==0};
    end
    always @* if(primed[6]) begin
        assert(shifts[5] == move[6]);
        if(no_product[6]) assert(term == 0);
    end
`endif
endmodule
