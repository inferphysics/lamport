// One byte out of sixteen across 16 input lanes. Shift by start modulo
// 16. Adjacent requests may wrap between queue slots inside the burst.
// Stage i moves lane d+2**i to d if the corresponding bit is set.
module rotate_ports(
    input wire clk,
    input wire [3:0] start,
    input wire [127:0] data,
    output wire [127:0] result
);
    reg [2:0] after_one;
    reg [1:0] after_two;
    reg after_three;
    always @(posedge clk) begin
        after_one <= start[3:1];
        after_two <= after_one[2:1];
        after_three <= after_two[1];
    end
    wire [3:0] phase = {after_three,after_two[0],after_one[0],start[0]};
    wire [127:0] value [0:4];
    assign value[0] = data;
    for (genvar i=0; i<4; i=i+1) begin: stage
        for (genvar d=0; d<16; d=d+1) begin: lane
            localparam FROM=(d+(1<<i))%16;
            reg [7:0] word;
            always @(posedge clk)
                word <= phase[i] ? value[i][8*FROM+:8] : value[i][8*d+:8];
            assign value[i+1][8*d+:8] = word;
        end
    end
    assign result = value[4];
endmodule
