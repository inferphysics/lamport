// Raw test at the existing 1 GHz pad rate. Use an even-aligned return.
// The source presents two 1036-bit words on an even edge. For an odd
// edge the source may change without affecting the second launch.
// next_pair is a local phase signal, not a combinational clock gate.
module shift_pair #(parameter N=16) (
    input wire clk, input wire next_pair,
    input wire [2*N-1:0] launch,
    output reg [N-1:0] drive,
    input wire [N-1:0] sense,
    output reg [2*N-1:0] sample
);
    reg [N-1:0] odd, prev, older;
    always @(posedge clk) begin
        prev <= sense;
        older <= prev;
        if (next_pair) begin
            odd <= launch[2*N-1:N];
            drive <= launch[N-1:0];
            sample <= {prev,older};
        end else begin
            drive <= odd;
        end
    end
endmodule

// One physical test port. Writes and reads use separate time slots.
// Provide an even-phase 500 MHz edge on 'half' and 1 GHz on 'clk'.
// 'beat_pair' and 'read_test' at the comparator must describe the
// pair assembled one half-clock ago, not an outgoing address on the same edge.
module paired_port #(parameter integer PORT=0) (
    input wire clk, half, next_pair, clear, write_test, read_test,
    input wire [1:0] pattern, input wire inverse,
    input wire [10:0] row, input wire [4:0] pair_id,
    input wire [2:0] plane, input wire [3:0] beat_pair,
    input wire [10:0] walking,
    input wire [1035:0] sense,
    output wire [1035:0] drive, output wire [1:0] bad
);
    wire [2071:0] sample, launch;
    for (genvar j=0; j<2; j=j+1) begin : split
        memory_lane #(.PORT(PORT)) stream (
            .clk(half),.clear(clear),.write_test(write_test),.read_test(read_test),
            .pattern(pattern),.inverse(inverse),.row(row),.pair_id(pair_id),.plane(plane),
            .beat({beat_pair,j[0]}),.walking(walking),.fifo_out(1036'b0),
            .memory_in(sample[1036*j+:1036]),.bus_out(launch[1036*j+:1036]),.bad(bad[j]));
    end
    shift_pair #(.N(1036)) io (.clk(clk),.next_pair(next_pair),.launch(launch),
        .drive(drive),.sense(sense),.sample(sample));
endmodule
