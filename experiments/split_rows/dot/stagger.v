// Last 500 ps of distribution and alignment for eight adjacent columns.
// Both halves and 'used' must be stable for the two launch clocks.
// A false enable injects zeros. Drain the pipeline before releasing a tile.
module stagger(
    input wire clk, odd, used,
    input wire [127:0] both,
    output wire [63:0] aligned
);
    for (genvar c=0; c<8; c=c+1) begin: column
        reg [7:0] pipe [0:c];
        wire [7:0] value = odd ? both[64+8*c+:8] : both[8*c+:8];
        integer j;
        always @(posedge clk) begin
            pipe[0] <= used ? value : 8'd0;
            for (j=1; j<=c; j=j+1)
                pipe[j] <= pipe[j-1];
        end
        assign aligned[8*c+:8] = pipe[c];
    end
endmodule
