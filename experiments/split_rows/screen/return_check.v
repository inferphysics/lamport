// Reduce a slice of a decoded FIFO beat. The supervisor checks valid and
// cycle count. Arm while idle. Flush two edges after the last sample.
module return_check(
    input wire clk, clear, valid,
    input wire phase, left, right,
    input wire [127:0] payload,
    output reg failed
);
    wire [127:0] target = {64{phase,~phase}};
    wire [127:0] change = {6'b0,right,119'b0,left,1'b0};
    wire [127:0] mismatch = payload ^ target ^ change;
    reg [7:0] part;
    for (genvar i=0;i<8;i=i+1) begin: check
        always @(posedge clk) begin
            part[i] <= valid && (|mismatch[16*i+:16]);
        end
    end
    always @(posedge clk) begin
        if (clear) failed <= 0;
        else if (|part) failed <= 1;
    end
endmodule
