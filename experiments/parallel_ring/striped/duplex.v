// Self-test sequencer for the 16-port, 1028-bit raw path. Acknowledgment
// means the complete interval elapsed. Durations are in 500 MHz clocks.
// The clock divider, DRAM commands and response pipeline are external.
`default_nettype none
module cuts (
    input wire clk, reset, elapsed,
    output reg [2:0] mode, // 0 refresh, 1 array, 2 pause, 3 raw walk, 4 done
    output wire [23:0] clocks,
    output wire [13:0] address,  // {row[10:0], half, arm, wafer}
    output wire [2:0] cut,
    output wire side, descending, write, invert,
    output wire [1:0] kind,     // fill, alternating, tag or walk
    output wire [3:0] single_bank,
    output reg [10:0] walking
);
    localparam [2:0] REFRESH=0, ARRAY=1, PAUSE=2, WALK=3, DONE=4;
    reg [6:0] pass_no;
    reg [13:0] count;
    reg [1:0] resume_at;
    reg [7:0] group_no;  // {cold, half, arm, wafer, bank}
    reg compare;
    wire [6:0] march = pass_no - 7'd2;
    wire [6:0] extra = pass_no - 7'd68;
    wire changing = pass_no >= 2 && pass_no < 66;
    wire wire_mode = mode == WALK;
    assign descending = changing && march[2];
    assign side = changing ? (march[1] ^ march[2]) : pass_no[0];
    assign cut = changing ? march[5:3] :
                 (pass_no == 66 || pass_no == 67) ? 3'd7 : 3'd0;
    assign write = wire_mode ? !compare :
                   (pass_no < 2 || (changing && march[0]) ||
                    (pass_no >= 68 && !extra[1]));
    assign invert = wire_mode ? group_no[7] :
                    changing ? (march[0] ^ march[2]) :
                    (pass_no >= 68 && extra[2]);
    assign kind = wire_mode ? 2'd3 : pass_no < 68 ? 2'd0 :
                  extra[3] ? 2'd2 : 2'd1;
    assign address = wire_mode ? {11'd0, group_no[6:4]} :
                     descending ? 14'd11647 - count : count;
    assign single_bank = group_no[3:0];
    assign clocks = mode == REFRESH ? 24'd698880 :
                    mode == PAUSE ? 24'd15301120 :
                    mode == WALK ? 24'd110 :
                    mode == ARRAY ? 24'd460 : 24'd0;
    always @(posedge clk) begin
        if (reset) begin
            mode <= REFRESH;
            pass_no <= 0;
            count <= 0;
            resume_at <= 0;
            group_no <= 0;
            walking <= 0;
            compare <= 0;
        end else if (elapsed) begin
            case (mode)
                REFRESH: begin
                    mode <= resume_at == 1 ? PAUSE : resume_at == 2 ? WALK : ARRAY;
                    resume_at <= 0;
                end
                PAUSE: mode <= REFRESH;
                ARRAY: begin
                    if (count == 11647) begin
                        count <= 0;
                        mode <= REFRESH;
                        if (pass_no == 83) resume_at <= 2;
                        else begin
                            pass_no <= pass_no + 1;
                            if (pass_no == 77 || pass_no == 81) resume_at <= 1;
                        end
                    end else begin
                        count <= count + 1;
                        if (&count[11:0]) mode <= REFRESH;
                    end
                end
                WALK: begin
                    compare <= ~compare;
                    if (compare) begin
                        if (walking == 1027) begin
                            walking <= 0;
                            group_no <= group_no + 1;
                            if (&group_no) mode <= DONE;
                        end else walking <= walking + 1;
                    end
                end
                default: mode <= DONE;
            endcase
        end
    end
endmodule

// One instance per port. Hold command inputs valid across the read
// response including any pipeline delay. The top may register them.
// Link walk uses just the named pair. Neither path arms parity.
module raw_port (
    input wire clk, reset,
    input wire [3:0] port,
    input wire [13:0] address,
    input wire [2:0] cut, slot,
    input wire side, descending, invert,
    input wire [1:0] kind,
    input wire [3:0] single_bank,
    input wire [10:0] walking,
    input wire [4:0] beat,
    input wire check,
    input wire [1027:0] observed,
    output wire [15:0] opens,
    output wire [3:0] bank,
    output wire [1027:0] drive,
    output reg fault
);
    wire [1:0] axis = cut[1:0];
    wire [2:0] index = slot ^ {3{descending}};
    wire low = side ^ port[axis] ^ (cut[2] & index[0]);
    wire [3:0] pos = {index, low};
    wire [7:0] shifted = {pos, pos} << axis;
    assign bank = kind == 3 ? single_bank : shifted[7:4];
    genvar b;
    generate for (b=0; b<16; b=b+1) begin: enabled
        localparam [3:0] NUM = b;
        localparam [3:0] NEXT = {NUM[0], NUM[3:1]};
        wire which = port[axis] ^ NUM[axis] ^ (cut[2] & NEXT[axis]);
        assign opens[b] = kind == 3 ? (single_bank == NUM) : (side == which);
    end endgenerate
    wire [31:0] tag = {5'b0, port, address, bank, beat};
    wire start = port[0] ^ address[0] ^ address[3] ^ bank[0] ^ beat[0];
    wire [1027:0] alt = {514{~start, start}};
    wire [1027:0] hot;
    genvar i;
    generate for (i=0; i<1028; i=i+1) begin: select
        assign hot[i] = walking == i;
    end endgenerate
    wire [1027:0] data = kind == 3 ? hot :
                         kind == 2 ? {tag[3:0], {32{tag}}} :
                         kind == 1 ? alt : 1028'b0;
    assign drive = data ^ {1028{invert}};
    // Register local comparisons before the sticky reduction.
    reg [32:0] bad;
    generate for (i=0; i<32; i=i+1) begin: cmp
        always @(posedge clk)
            bad[i] <= !reset && check &&
                      (observed[32*i +: 32] != drive[32*i +: 32]);
    end endgenerate
    always @(posedge clk) begin
        bad[32] <= !reset && check && (observed[1027:1024] != drive[1027:1024]);
        fault <= !reset && (fault || (|bad));
    end
endmodule
`default_nettype wire
