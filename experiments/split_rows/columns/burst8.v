// Shift register shared by reads and writes. Parallel output is held
// for a whole column pulse. fetch and commit are mutually exclusive.
module burst8 (
    input wire clk, input wire fetch, input wire commit,
    input wire [7:0] from_array, input wire from_logic,
    output wire to_logic, output reg [7:0] to_array
);
    reg [7:0] bits;
    assign to_logic = bits[0];
    wire [7:0] advance = {from_logic, bits[7:1]};
    always @(posedge clk) begin
        bits <= fetch ? from_array : advance;
        if (commit) to_array <= advance;
    end
endmodule
