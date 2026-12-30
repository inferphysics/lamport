// One raw 1036-bit port in 500 MHz single-edge test mode. The normal memory controller performs the
// actual access. beat is the transfer count within the 4096-byte page.
// The compare pipeline drains before clear or the next test operation.
module memory_lane #(
    parameter integer PORT = 0
)(
    input wire clk, input wire clear,
    input wire write_test, input wire read_test,
    input wire [1:0] pattern, input wire inverse,
    input wire [10:0] row, input wire [4:0] pair_id,
    input wire [2:0] plane, input wire [4:0] beat,
    input wire [10:0] walking,
    input wire [1035:0] fifo_out, input wire [1035:0] memory_in,
    output wire [1035:0] bus_out, output reg bad
);
    localparam [4:0] PORT_ID = PORT[4:0];
    wire [27:0] address = {PORT_ID[3:0],plane,row,pair_id,beat};
    // 15 coordinate bits distinguish all DQ wires across 16 ports.
    // A common zero gives all-low and all-high beats. Send each bit
    // immediately followed by its complement. The inverted page reverses
    // all edges, so every pair sees all four simultaneous directions.
    wire [1035:0] identity;
    for (genvar j=0; j<1036; j=j+1) begin : wires
        localparam integer INDEX = PORT*2048+j;
        localparam [15:0] SERIAL = INDEX[15:0];
        assign identity[j] = SERIAL[beat[4:1]];
    end

    wire [1035:0] tagged_data;
    for (genvar j = 0; j < 16; j = j + 1) begin : words
        localparam [3:0] POS = j;
        wire [31:0] word_id = {address,POS};
        assign tagged_data[j*64 +: 64] = {~word_id,word_id};
    end

    // Exercise the check positions separately in raw mode. Their tag
    // repeats the low two row bits, pair ID and beat in the same word.
    assign tagged_data[1035:1024] = address[11:0];

    // The raw bitline within a mat has parity beat[0] XOR mat[0].
    // Each local wordline sequence starts at an even row. Alternate
    // physical neighbors within each mat before any spare remapping.
    wire phase = beat[0] ^ row[0];
    wire [1035:0] board;
    for (genvar j=0; j<1036; j=j+1) begin : columns
        localparam integer MAT = j<1024 ? (j%512)/32 : 3*((j-1024)%6);
        assign board[j] = phase ^ MAT[0];
    end
    reg [1035:0] base;
    always @* begin
        case (pattern)
            0: base = board & {1036{walking[0]}};
            1: base = tagged_data;
            2: base = identity ^ {1036{beat[0]}};
            3: base = 1036'b1 << walking;
        endcase
    end
    wire [1035:0] expected = base ^ {1036{inverse}};
    assign bus_out = write_test ? expected : fifo_out;
    reg [32:0] part;
    for (genvar group = 0; group < 32; group = group + 1) begin : chunks
        always @(posedge clk)
            part[group] <= read_test &&
                memory_in[group*32 +: 32] != expected[group*32 +: 32];
    end
    always @(posedge clk) begin
        part[32] <= read_test && memory_in[1035:1024] != expected[1035:1024];
        if (clear) bad <= 0;
        else if (|part) bad <= 1;
    end
endmodule
