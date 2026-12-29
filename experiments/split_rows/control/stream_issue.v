// Lockstep inference. One sequencer per stream using a common 1 GHz clock.
// PREP requests the first word. Address and request are registered.
// The SRAM gets seven cycles from acceptance to data capture.
// Start only once the first words are available. A reset aborts any run.
module command_pipe (
    input wire clk, input wire reset, input wire prepare, input wire [16:0] tick, input wire [13:0] base,
    input wire [63:0] word,
    output reg [13:0] read_addr, output reg request,
    output reg [45:0] fields, output reg fired, output reg ended
);
    reg pending, last;
    reg [16:0] due;
    reg [45:0] queued;
    reg [3:0] fetch;
    reg [13:0] cursor;
    wire issue = pending && (due == tick);

    always @(posedge clk) begin
        request <= !reset && (prepare || (issue && !last));
        read_addr <= prepare ? base : cursor;
        fired <= issue;
        fields <= queued;
        if (reset || prepare) begin
            pending <= 0;
            ended <= 0;
            fired <= 0;
            cursor <= base + 1'b1;
            fetch <= prepare && !reset ? 8 : 0;
        end else begin
            if (fetch != 0) fetch <= fetch - 1'b1;
            if (fetch == 1) begin
                {last, due, queued} <= word;
                pending <= 1;
            end
            if (issue) begin
                pending <= 0;
                if (last) ended <= 1;
                else begin
                    cursor <= cursor + 1'b1;
                    fetch <= 8;
                end
            end
        end
    end
endmodule

// A command is held until its scheduled time, even during a producer stall.
// Writer opcodes 1 / 2 / 3 / 4 = row open / fill / refresh / write back.
// Reader fields address the striped 24 x 16 queue. refresh events advance
// even between independent invocations. epoch_reset starts the next window.
// One layer spans 135 row groups. Odd-numbered layers exchange
// the two sets of 16 pairs, wrapping to the next row when needed.
module stream_issue (
    input wire clk, input wire reset, input wire prepare, input wire start,
    input wire epoch_reset, input wire odd, input wire [10:0] row_base,
    input wire [13:0] writer_pc, input wire [13:0] reader_pc,
    input wire [63:0] writer_word, input wire [63:0] reader_word,
    output wire [13:0] wa, output wire [13:0] ra,
    output wire wr_req, output wire rd_req,
    output reg [2:0] op, output reg [2:0] plane, output reg [10:0] row,
    output reg [4:0] pair_no, output reg [4:0] destination,
    output reg [15:0] write_mask,
    output reg consume, output reg [8:0] source,
    output reg [6:0] pages, output reg [3:0] unit_id,
    output reg [11:0] packet, output reg [6:0] clocks,
    output reg fault, output reg [16:0] stamp, output wire finished
);
    reg run;
    reg [16:0] timer, prior;
    wire [16:0] t = timer;
    wire [45:0] w, r;
    wire write_pulse, read_pulse, done_w, done_r;
    command_pipe writer(clk, reset, prepare, t, writer_pc,
        writer_word, wa, wr_req, w, write_pulse, done_w);
    command_pipe reader(clk, reset, prepare, t, reader_pc,
        reader_word, ra, rd_req, r, read_pulse, done_r);
    reg [1:0] flush;
    assign finished = flush[1];
    always @(posedge clk) begin
        prior <= t;
        stamp <= prior;
        if (reset || prepare) begin
            run <= 0;
            timer <= 17'h1ffff;
            flush <= 0;
        end else begin
            if (run) timer <= t + 1'b1;
            if (start) begin
                run <= 1;
                timer <= 0;
            end
            flush <= {flush[0],done_w && done_r};
            if (timer == 17'h1fffe) run <= 0;
        end
    end

    reg upper;
    reg [2:0] tier;
    reg [10:0] line;
    wire refresh = write_pulse && (w[2:0] == 3);
    always @(posedge clk) begin
        if (reset || epoch_reset) begin
            line <= 0;
            tier <= 0;
            upper <= 0;
        end else if (refresh) begin
            upper <= !upper;
            if (upper) begin
                tier <= tier == 4 ? 0 : tier + 1'b1;
                if (tier == 4) line <= line == 1167 ? 0 : line + 1'b1;
            end
        end
    end

    always @(posedge clk) begin
        if ((write_pulse && |w[45:43]) || (read_pulse && |r[45:39]))
            fault <= 1;
        op <= write_pulse ? w[2:0] : 0;
        plane <= refresh ? tier : w[5:3];
        row <= refresh ? line : row_base + w[16:6] + {10'b0,odd && w[21]};
        pair_no <= refresh ? {upper,4'b0} : {odd ^ w[21],w[20:17]};
        destination <= w[26:22];
        write_mask <= w[42:27];
        consume <= read_pulse;
        source <= r[8:0];
        pages <= r[15:9];
        unit_id <= r[19:16];
        packet <= r[31:20];
        clocks <= r[38:32];
        if (reset || prepare) begin
            fault <= 0;
            consume <= 0;
            op <= 0;
        end
    end
endmodule
