`timescale 1ps/1ps
module move_bits;
    reg clk=0,mode=0;
    reg [31:0] data=32'h4cf9481b;
    wire [15:0] observed;
    reg [15:0] expect_now;
    feed uut(.clk(clk),.paths(mode),.x(data[15:0]),.y(data[31:16]),.z(observed));
    integer i;
    initial begin
        for(i=0;i<1088;i=i+1) begin
            if (i==64) begin
                $dumpfile("switch.vcd");
                $dumpvars(1,uut);
            end
            mode=i[7];
            data=data ^ (data<<13);
            data=data ^ (data>>17);
            data=data ^ (data<<5);
            expect_now=mode?data[31:16]:data[15:0];
            #250 clk=1;
            #249 if (observed!==expect_now) $fatal(1,"feed");
            #1 clk=0;
        end
        $finish;
    end
endmodule
