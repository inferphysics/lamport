// First dot in the last two columns. Exercise the real register chain
// from unknown power-on state in a four-state simulator, without reset.
`timescale 1ps/1ps
module boot;
    localparam START = 128, COL = 62, K = 1;
    // Dense, last left lag 35 plus seven product edges. Sample on even.
    localparam B = (START+K+35+7+1)/2*2;
    reg clk = 0, even_clk = 0, odd_clk = 0;
    reg [255:0] left;
    reg [63:0] top;
    reg shift;
    wire [255:0] east;
    wire [31:0] next_shift, even_value, odd_value;
    strip dut(.clk(clk),.even_clk(even_clk),.odd_clk(odd_clk),.new_paths(1'b0),
              .left(left),.top(top),.shift(shift),.scale_even(8'd0),.scale_odd(8'd0),
              .east(east),.next_shift(next_shift),.even_value(even_value),.odd_value(odd_value));
    integer t,i,edge_id,clears,outputs;
    wire [123:0] halves [0:15];
    for (genvar n=0; n<16; n=n+1) begin : rows
        assign halves[n] = {dut.pairs[n].group4.partial_a,dut.pairs[n].group4.partial_b};
    end
    reg short;
    initial begin
        short = $test$plusargs("short");
        clears=0;
        outputs=0;
        for (t=0; t<=B+COL+63+30; t=t+1) begin
            clk=0; even_clk=0; odd_clk=0;
            // 62 stages between the left injection and column 62.
            edge_id=t-COL;
            left = edge_id<0 ? {256{1'bx}} : 256'd0;
            shift = edge_id<0 ? 1'bx : edge_id<(short ? 31 : 32);
            top=0;
            if (edge_id==START) top[7:0]=8'h38;
            if (edge_id==START+1) top[15:8]=8'h40;
            for (i=0; i<32; i=i+1)
                if (edge_id==START+1+i+i/8)
                    left[8*i+:8] = i%2==0 ? 8'h38 : 8'hb8;
            if (edge_id>=B-7 && edge_id<B-7+64)
                shift = (edge_id-(B-7))%2==0;
            #250;
            clk=1; even_clk=!(t%2); odd_clk=t%2;
            #250;
            if (t==COL+39) begin
                // Check both halves of every row pair in both columns.
                if (short) begin
                    if (!$isunknown({dut.da[16],dut.db[16]}))
                        $fatal(1,"31 shifts incorrectly certified as clean");
                    $display("31 shifts retained unknown state as expected");
                    $finish;
                end
                for (i=1; i<=16; i=i+1) begin
                    if (halves[i-1] !== 124'd0 || {dut.da[i],dut.db[i]} !== 124'd0)
                        $fatal(1,"uncleared drain %0d",i);
                    clears=clears+2;
                end
            end
            if (edge_id>=B+30) begin
                i=31-(edge_id-B-30)/2;
                if (t%2==0) begin
                    if (even_value !== (i%2 ? 32'hbf800000 : 32'h3f800000))
                        $fatal(1,"even row %0d returned %08x",i,even_value);
                end else if (odd_value !== (i%2 ? 32'hc0000000 : 32'h40000000))
                    $fatal(1,"odd row %0d returned %08x",i,odd_value);
                outputs=outputs+1;
            end
        end
        if (clears!=32 || outputs!=64) $fatal(1,"missing results");
        $display("32 shifts, %0d first results from unknown state",outputs);
        $finish;
    end
endmodule
