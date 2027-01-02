// Four independent parity checks for one 1,024-bit memory port.
// The wire at index q*257+256 is the check for stripe q. A data
// bit k sits at physical index k + floor(k/256) in an active beat.
// Different ports and the two directions need no arbitration.
module stripe_tree (
    input wire clk,
    input wire [1023:0] data,
    output wire [3:0] parity
);
    genvar q, s, j;
    wire [255:0] sorted [0:3];
    generate
        for (q = 0; q < 4; q = q + 1) begin : quarter
            for (s = 0; s < 4; s = s + 1) begin : stripe
                for (j = 0; j < 64; j = j + 1) begin : lane
                    assign sorted[s][q*64+j] = data[q*256+4*j+((s+4-q)%4)];
                end
            end
        end
        for (s = 0; s < 4; s = s + 1) begin : group
            reg [15:0] partial;
            for (j = 0; j < 16; j = j + 1) begin : block
                always @(posedge clk)
                    partial[j] <= ^sorted[s][j*16 +: 16];
            end
            assign parity[s] = ^partial;
        end
    endgenerate
endmodule

module stripe_port (
    input wire clk,
    input wire reset,
    input wire [1023:0] write_data,
    output reg [3:0] write_check,
    input wire read_valid,
    input wire [1023:0] read_data,
    input wire [3:0] read_check,
    output reg [3:0] syndrome,
    output reg fault
);
    wire [3:0] outgoing, expected;
    reg [3:0] received;
    reg valid;
    stripe_tree tx (.clk(clk), .data(write_data), .parity(outgoing));
    stripe_tree rx (.clk(clk), .data(read_data), .parity(expected));
    always @(posedge clk) begin
        write_check <= outgoing;
        received <= read_check;
        if (reset) begin
            valid <= 1'b0;
            syndrome <= 4'b0;
            fault <= 1'b0;
        end else begin
            valid <= read_valid;
            syndrome <= valid ? expected ^ received : 4'b0;
            fault <= fault | (|syndrome);
        end
    end
endmodule
