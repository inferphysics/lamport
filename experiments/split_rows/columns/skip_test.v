`timescale 1ps/1ps
module check_skip;
    reg [6:0] skip;
    reg [64:0] send;
    wire [65:0] drive;
    reg [65:0] sense;
    wire [64:0] receive;
    skip_group dut(.*);
    integer i, b, k, n;
    initial begin
        n=0;
        if ($test$plusargs("power")) begin
            $dumpfile("switch.vcd");
            $dumpvars(0, dut);
            skip=32;
            for (i=0;i<4096;i=i+1) begin
                send=i<2048 ? {1'b1,$random,$random} : 0;
                sense=i>=2048 ? {2'b10,$random,$random} : 0;
                #1000;
            end
            $display("PASS switching");
            $finish;
        end
        // Force both values on the skipped path. Try the endpoints
        // and a moving one and zero on every other original wire.
        for (i=0;i<66;i=i+1) begin
            skip=i;
            for (b=0;b<2;b=b+1)
                for (k=0;k<65;k=k+1) begin
                    send={65{b[0]}};
                    send[k]=!b[0];
                    #1000;
                    if (drive[k+(i<=k)]!==send[k]) $fatal(1,"bit");
                    sense=drive;
                    sense[i]=1'b1;
                    #1000;
                    if (receive!==send) $fatal(1,"high");
                    sense[i]=1'b0;
                    #1000;
                    if (receive!==send) $fatal(1,"low");
                    n=n+2;
                end
        end
        $display("PASS %0d",n);
        $finish;
    end
endmodule
