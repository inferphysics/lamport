// One group of 65 bit streams plus one spare. On the logic die use
// 16 copies per port. Index 64 is a check bit on twelve of these.
// Keep skip constant through all read and write traffic and across
// the four planes. A shift changes physical groups, never beat numbers.
module skip_group (
    input wire [6:0] skip,
    input wire [64:0] send,
    output wire [65:0] drive,
    input wire [65:0] sense,
    output wire [64:0] receive
);
    wire [64:0] shifted;
    for (genvar i=0; i<65; i=i+1) begin : pick
        assign shifted[i] = skip <= i;
        assign receive[i] = shifted[i] ? sense[i+1] : sense[i];
    end
    assign drive[0] = send[0];
    for (genvar j=1; j<65; j=j+1) begin : spread
        assign drive[j] = shifted[j-1] ? send[j-1] : send[j];
    end
    assign drive[65] = send[64];
endmodule

// Combinational proof. Force any value on the unused physical bit.
module prove_skip (
    input wire [6:0] skip, input wire [64:0] send, input wire damaged,
    output wire valid
);
    wire [65:0] drive;
    wire [64:0] receive;
    reg [65:0] sense;
    skip_group uut(.*);
    always @* begin
        sense=drive;
        sense[skip]=damaged;
    end
    assign valid = (skip>65) || (receive==send);
endmodule
