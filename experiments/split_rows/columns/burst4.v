// Shift register shared by reads and writes. Parallel output is held
// for a whole column pulse. fetch and commit are mutually exclusive.
module burst4 (
    input wire clk, input wire fetch, input wire commit,
    input wire [3:0] from_array, input wire from_logic,
    output wire to_logic, output reg [3:0] to_array
);
    reg [3:0] bits;
    assign to_logic = bits[0];
    wire [3:0] advance = {from_logic, bits[3:1]};
    always @(posedge clk) begin
        bits <= fetch ? from_array : advance;
        if (commit) to_array <= advance;
    end
endmodule
