// One pair of eight-bit columns. Register new pages or pass through the previous result.
// The steering option is fixed for a wave. RTL exercised in strip.v.
module feed(input wire clk, input wire paths,
            input wire [15:0] x,y, output reg [15:0] z);
    always @(posedge clk) z <= paths ? y : x;
endmodule
