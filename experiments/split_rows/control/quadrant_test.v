// Test harness for a single quadrant. Mirror the upper command stream into
// the 16th local stage and drive the other 15 pipeline registers explicitly.
module quadrant_test (
    input wire clk, input wire reset, input wire prepare, input wire start,
    input wire epoch_reset, input wire [3:0] phase, input wire [10:0] row_base,
    input wire [13:0] writer_pc, input wire [13:0] reader_pc,
    input wire [63:0] writer_word, input wire [63:0] reader_word,
    output wire [13:0] wa, output wire [13:0] ra,
    output wire wr_req, output wire rd_req,
    output wire [2:0] op, output wire [2:0] plane, output wire [10:0] row,
    output wire [4:0] pair_no, output wire [4:0] destination,
    output wire [15:0] write_mask,
    output wire consume, output wire [8:0] source,
    output wire [6:0] pages, output wire [3:0] unit_id,
    output wire [11:0] packet, output wire [6:0] clocks,
    output wire fault, output wire [17:0] stamp, output wire finished,
    output wire [3:0] activate, output wire [3:0] refresh,
    output wire [3:0] receive_data, output wire [3:0] send_data,
    output wire [2:0] tier, output wire [10:0] line,
    output wire [5:0] bank, output wire [4:0] slot,
    output wire [3:0] column, output wire collision,
    output wire [39:0] delivered
);
    stream_issue src(.*);
    reg [30:0] cmds [0:14];
    reg [39:0] packets [0:15];
    integer k;
    always @(posedge clk) begin
        cmds[0] <= {op, plane, row, pair_no, destination, write_mask[3:0]};
        packets[0] <= {consume, source, pages, unit_id, packet, clocks};
        for (k=1; k<15; k=k+1)
            cmds[k] <= cmds[k-1];
        for (k=1; k<16; k=k+1)
            packets[k] <= packets[k-1];
        if (reset) begin
            for (k=0; k<15; k=k+1) cmds[k] <= 0;
            for (k=0; k<16; k=k+1) packets[k] <= 0;
        end
    end
    assign delivered = packets[15];
    row_group dst(
        .clk(clk), .reset(reset), .op(cmds[14][30:28]),
        .plane(cmds[14][27:25]), .row(cmds[14][24:14]),
        .pair_no(cmds[14][13:9]), .destination(cmds[14][8:4]), .enable(cmds[14][3:0]),
        .activate(activate), .refresh(refresh), .receive_data(receive_data),
        .send_data(send_data), .tier(tier), .line(line), .bank(bank),
        .slot(slot), .column(column), .collision(collision)
    );
endmodule
