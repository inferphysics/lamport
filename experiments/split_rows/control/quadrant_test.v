// One central redirect and the branch to one quadrant. Pass the original
// row down a separate 16-stage path for use in the page key.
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
    input wire load, input wire lock, input wire [14:0] entry,
    output wire [14:0] readback, output wire locked, output wire error,
    output reg [10:0] intended, output wire replaced,
    output wire [39:0] delivered,
    output wire [3:0] readers, writers, openings, restores,
    output wire [8:0] local_word, output wire [3:0] phase_code
);
    stream_issue src(.*);
    wire [10:0] physical;
    redirect remap(.clk(clk),.reset(reset),.load(load),.lock(lock),.entry(entry),
        .readback(readback),.locked(locked),.error(error),.op(op),.plane(plane),
        .half(pair_no[4]),.row(row),.physical(physical),.replaced(replaced));
    reg [30:0] cmds [0:14];
    reg [10:0] selected [3:14];
    reg [39:0] packets [0:15];
    integer k;
    always @(posedge clk) begin
        cmds[0] <= {op, plane, row, pair_no, destination, write_mask[3:0]};
        packets[0] <= {consume, source, pages, unit_id, packet, clocks};
        for (k=1; k<15; k=k+1)
            cmds[k] <= cmds[k-1];
        selected[3] <= physical;
        for (k=4; k<15; k=k+1) selected[k] <= selected[k-1];
        if (cmds[14][30:28] != 0) intended <= cmds[14][24:14];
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
        .plane(cmds[14][27:25]), .row(selected[14]),
        .pair_no(cmds[14][13:9]), .destination(cmds[14][8:4]), .enable(cmds[14][3:0]),
        .activate(activate), .refresh(refresh), .receive_data(receive_data),
        .send_data(send_data), .tier(tier), .line(line), .bank(bank),
        .slot(slot), .column(column), .collision(collision)
    );
    // One shared trunk per port. Row decode is common to all sixteen
    // lanes in a half. The test mask below selects the full set in service.
    wire [30:0] trunk = {4'hf,activate[0],refresh[0],receive_data[0],
                         send_data[0],tier[1:0],line,bank,column};
    wire [10:0] rel = trunk[20:10];
    // Concatenate the two half-banks before chopping into 266-word
    // columns. The central column serves the tail and the next head.
    wire [11:0] code = {1'b0,rel} + (trunk[8] ? 12'd1456 : 12'd0);
    wire [9:0] hit;
    for (genvar c=1; c<=10; c=c+1) begin : boundary
        localparam [11:0] FIRST = 266*c;
        assign hit[c-1] = code >= FIRST;
    end
    // One hot at the selected column. Subtract each constant
    // independently in a local nine-bit word.
    wire [10:0] pick = {hit,1'b1} ^ {1'b0,hit};
    reg [3:0] index;
    reg [8:0] address;
    integer n;
    always @* begin
        index = 0;
        address = 0;
        for (n=0; n<=10; n=n+1) begin
            index = index | ({4{pick[n]}} & n[3:0]);
            address = address | ({9{pick[n]}} & (code[8:0] - 9'd266 * n[8:0]));
        end
    end
    assign phase_code = index;
    assign local_word = address;
    for (genvar d=0; d<4; d=d+1) begin : planes
        wire match_plane = (trunk[22] == d[1]) && (trunk[21] == d[0]);
        assign readers[d] = match_plane && trunk[24];
        assign writers[d] = match_plane && trunk[23];
        assign openings[d] = match_plane && trunk[26];
        assign restores[d] = match_plane && trunk[25];
    end
endmodule
