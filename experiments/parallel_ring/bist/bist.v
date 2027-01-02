// Fixed-slot post-bond memory test for the eight-port ring.
// All counters include spare rows. Port p selects plane (rotation + p) mod 4.
// No read and write share a port. One tick per page command in ring_order.
`default_nettype none
module ring_order #(
    parameter integer PAGES = 92928
) (
    input wire clk, reset, advance,
    output wire [16:0] page,
    output wire [15:0] offsets,
    output wire [1:0] rotation,
    output wire [2:0] pattern,
    output wire invert, write,
    output wire [9:0] walk,
    output wire [7:0] mask,
    output wire end_arrays, end_wires, retired
);
    // Four marches, address tags, serial walk, simultaneous signatures, stop.
    reg [2:0] run, element;
    reg [1:0] turn;
    reg second;
    reg [16:0] cursor;
    localparam integer STEPS = 4 * (PAGES / 3);
    wire march = run < 4;
    wire paired = march && element != 0 && element != 5;
    wire descending = march && element >= 3;
    wire serial = run == 5;
    wire links = run >= 5;
    wire last = cursor == STEPS - 1 && turn == 3;
    assign retired = run == 7;
    assign end_arrays = run == 4 && element == 3 && last;
    assign end_wires = run == 6 && cursor == 15;
    // A group of four slots visits three consecutive pages on each port.
    // In each slot leave two ports idle. Alternate the pairs each pass.
    wire [1:0] slot = cursor[1:0];
    wire [16:0] floor_page = {2'b0, cursor[16:2]} + {1'b0, cursor[16:2], 1'b0};
    assign page = links ? 0 : (descending ? PAGES - 3 - floor_page : floor_page);
    assign rotation = serial ? cursor[13:12] :
                      links ? cursor[3:2] : descending ? ~turn : turn;
    genvar p;
    generate for (p = 0; p < 8; p = p + 1) begin : ports
        localparam [2:0] PORT = p;
        wire [2:0] adjusted = PORT - {2'b0, run[0]};
        wire [1:0] rest = adjusted[2:1];
        wire [1:0] ordinal = slot - {1'b0, (slot > rest)};
        assign mask[p] = !retired &&
            (serial ? cursor[16:14] == PORT : links || slot != rest);
        assign offsets[2*p+:2] = links || slot == rest ? 0 :
                                 (descending ? 2'd2 - ordinal : ordinal);
    end endgenerate
    assign walk = cursor[10:1];
    assign pattern = march ? {2'b0, run[0]} : run - 2;
    assign write = march ? (element == 0 || second) :
                   links ? !cursor[0] : !element[0];
    assign invert = march ? ((element == 2 || element == 4) ^ second) :
                    serial ? cursor[11] : links ? cursor[1] : element[1];

    always @(posedge clk) begin
        if (reset) begin
            run <= 0;
            element <= 0;
            turn <= 0;
            second <= 0;
            cursor <= 0;
        end else if (advance && !retired) begin
            if (links) begin
                if ((serial && &cursor) || end_wires) begin
                    cursor <= 0;
                    run <= run + 1'b1;
                end else cursor <= cursor + 1'b1;
            end else if (paired && !second) begin
                second <= 1;
            end else begin
                second <= 0;
                if (cursor != STEPS - 1) cursor <= cursor + 1'b1;
                else begin
                    cursor <= 0;
                    turn <= turn + 1'b1;
                    if (turn == 3) begin
                        if (element == 5 || end_arrays) begin
                            element <= 0;
                            run <= run + 1'b1;
                        end else element <= element + 1'b1;
                    end
                end
            end
        end
    end
endmodule

// One shared sequencer. Reset starts a new screen. The memory controller
// accepts a command on issue. Its 32 data beats occupy ticks 50 through 81.
// A missing acknowledgement on tick 99 fails that port without hanging.
module ring_timer #(
    parameter integer PAGES = 92928,
    parameter integer BLOCK = 72000,
    parameter integer GROUPS = 11616
) (
    input wire clk, reset,
    output wire [16:0] page,
    output wire [15:0] offsets,
    output wire [1:0] rotation,
    output wire [2:0] pattern,
    output wire invert, write,
    output wire [9:0] walk,
    output wire [7:0] mask,
    output wire issue, prepare, finish, refresh, done,
    output wire [4:0] beat,
    output reg [13:0] group_id
);
    reg [6:0] tick;
    reg [16:0] used;
    reg sweeping;
    wire end_arrays, end_wires, retired;
    wire enabled = !reset && !sweeping && !retired;
    assign issue = enabled && tick == 0;
    assign prepare = enabled && tick >= 48 && tick < 80;
    assign beat = tick[4:0] - 5'd16;
    assign finish = enabled && tick == 99;
    assign refresh = !reset && sweeping && tick == 0;
    assign done = !reset && retired && !sweeping;
    ring_order #(.PAGES(PAGES)) order (
        clk, reset, finish, page, offsets, rotation, pattern, invert, write, walk,
        mask, end_arrays, end_wires, retired
    );
    always @(posedge clk) begin
        if (reset) begin
            tick <= 0;
            used <= 0;
            sweeping <= 0;
            group_id <= 0;
        end else if (sweeping && tick == 49) begin
            tick <= 0;
            if (group_id == GROUPS - 1) begin
                group_id <= 0;
                sweeping <= 0;
            end else group_id <= group_id + 1'b1;
        end else if (finish) begin
            tick <= 0;
            if (used == BLOCK - 1 || end_arrays || end_wires) begin
                used <= 0;
                sweeping <= 1;
            end else used <= used + 1'b1;
        end else if (!done) tick <= tick + 1'b1;
    end
endmodule

// One lane at each port. The 32-bit tag identifies a 64-bit piece of a
// page. Adjacent ports use different planes, including on signatures.
// Drive data on writes and compare the same pattern on reads.
module ring_lane (
    input wire clk, reset,
    input wire [2:0] port,
    input wire [16:0] base,
    input wire [1:0] offset,
    input wire [1:0] rotation,
    input wire [2:0] pattern,
    input wire invert, write,
    input wire [9:0] walk,
    input wire selected, prepare, finish,
    input wire ack, read_valid,
    input wire [1023:0] read_data,
    output wire [1:0] plane,
    output reg [1023:0] expected,
    output reg data_valid, failed,
    input wire [4:0] beat
);
    wire [16:0] page = base + {15'b0, offset};
    assign plane = rotation + port[1:0];
    wire [1023:0] next_word;
    reg [1023:0] first;
    reg ready;
    reg [31:0] mismatch;
    wire [31:0] one = 32'b1 << walk[4:0];
    // A signature uses each bit of {port, wire} once, three zero bits,
    // each followed by its inverse. Simultaneous lines can now be distinguished.
    genvar i;
    generate for (i = 0; i < 32; i = i + 1) begin : slices
        localparam [4:0] SLICE = i;
        wire [31:0] tag = {1'b0, page, port, plane, beat, SLICE[4:1]};
        wire [15:0] uniform = {3'b0, port, SLICE, 5'b0};
        reg [31:0] signature;
        always @* begin
            case (beat[4:1])
                0: signature = 32'haaaaaaaa;
                1: signature = 32'hcccccccc;
                2: signature = 32'hf0f0f0f0;
                3: signature = 32'hff00ff00;
                4: signature = 32'hffff0000;
                default: signature = {32{uniform[beat[4:1]]}};
            endcase
        end
        wire [31:0] word = pattern == 0 ? 0 :
            pattern == 1 ? 32'haaaaaaaa :
            pattern == 2 ? (SLICE[0] ? ~tag : tag) :
            pattern == 3 ? (SLICE == walk[9:5] ? one : 32'b0) :
            signature ^ {32{beat[0]}};
        assign next_word[32*i+:32] = word ^ {32{invert}};
        always @(posedge clk) begin
            mismatch[i] <= !reset && data_valid && !write &&
                (!read_valid || read_data[32*i+:32] != expected[32*i+:32]);
        end
    end endgenerate
    always @(posedge clk) begin
        first <= next_word;
        expected <= first;
        ready <= !reset && selected && prepare;
        data_valid <= !reset && ready;
        if (reset) failed <= 0;
        else if ((|mismatch) || (selected && finish && !ack)) failed <= 1;
    end
endmodule
`default_nettype wire
