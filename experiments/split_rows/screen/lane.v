// One 1024-bit port in 500 MHz single-edge test mode. The normal memory controller performs the
// actual access. beat is the transfer count within the 4096-byte page.
// The compare pipeline drains before clear or the next test operation.
module memory_lane #(
    parameter integer PORT = 0
)(
    input wire clk, input wire clear,
    input wire write_test, input wire read_test,
    input wire [1:0] pattern, input wire inverse,
    input wire [10:0] row, input wire [4:0] pair_id,
    input wire [1:0] plane, input wire [4:0] beat,
    input wire [9:0] walking,
    input wire [1023:0] fifo_out, input wire [1023:0] memory_in,
    output wire [1023:0] bus_out, output reg bad
);
    localparam [4:0] PORT_ID = PORT;
    wire [27:0] address = {PORT_ID,plane,row,pair_id,beat};
    // 14 coordinate bits distinguish all DQ wires across 16 ports.
    // A common zero gives all-low and all-high beats. Send each bit
    // immediately followed by its complement. The inverted page reverses
    // all edges, so every pair sees all four simultaneous directions.
    reg [1023:0] identity;
    always @* begin
        case (beat[4:1])
            0: identity = {512{{1{1'b1}},{1{1'b0}}}};
            1: identity = {256{{2{1'b1}},{2{1'b0}}}};
            2: identity = {128{{4{1'b1}},{4{1'b0}}}};
            3: identity = {64{{8{1'b1}},{8{1'b0}}}};
            4: identity = {32{{16{1'b1}},{16{1'b0}}}};
            5: identity = {16{{32{1'b1}},{32{1'b0}}}};
            6: identity = {8{{64{1'b1}},{64{1'b0}}}};
            7: identity = {4{{128{1'b1}},{128{1'b0}}}};
            8: identity = {2{{256{1'b1}},{256{1'b0}}}};
            9: identity = {1{{512{1'b1}},{512{1'b0}}}};
            10: identity = {1024{PORT_ID[0]}};
            11: identity = {1024{PORT_ID[1]}};
            12: identity = {1024{PORT_ID[2]}};
            13: identity = {1024{PORT_ID[3]}};
            14: identity = {1024{PORT_ID[4]}};
            default: identity = 0;
        endcase
    end

    wire [1023:0] tagged_data;
    for (genvar j = 0; j < 16; j = j + 1) begin : words
        localparam [3:0] POS = j;
        wire [31:0] word_id = {address,POS};
        assign tagged_data[j*64 +: 64] = {~word_id,word_id};
    end

    reg [1023:0] base;
    always @* begin
        case (pattern)
            0: base = {512{2'b10}} & {1024{walking[0]}};
            1: base = tagged_data;
            2: base = identity ^ {1024{beat[0]}};
            3: base = 1024'b1 << walking;
        endcase
    end
    wire [1023:0] expected = base ^ {1024{inverse}};
    assign bus_out = write_test ? expected : fifo_out;
    reg [31:0] part;
    for (genvar group = 0; group < 32; group = group + 1) begin : chunks
        always @(posedge clk)
            part[group] <= read_test &&
                memory_in[group*32 +: 32] != expected[group*32 +: 32];
    end
    always @(posedge clk) begin
        if (clear) bad <= 0;
        else if (|part) bad <= 1;
    end
endmodule
