// Shared controller downstream of a fixed-latency command tree. One copy per
// quadrant. The rotating test masks use a separate sequencer in screen/.
// Command 1 selects a group of sixteen pairs (32 banks). Command 3 refreshes
// a group. Commands 2 and 4 move a whole page per port, one beat per ns.
module row_group (
    input wire clk, input wire reset,
    input wire [2:0] op, input wire [2:0] plane,
    input wire [10:0] row, input wire [4:0] pair_no,
    input wire [4:0] destination, input wire [3:0] enable,
    output reg [3:0] activate, output reg [3:0] refresh,
    output reg [3:0] receive_data, output reg [3:0] send_data,
    output reg [2:0] tier, output reg [10:0] line,
    output reg [5:0] bank, output reg [4:0] slot,
    output reg [3:0] column, output reg collision
);
    reg opened;
    reg [6:0] busy;
    wire [3:0] idle = 4'b0;
    wire transfer = |receive_data || |send_data;
    always @(posedge clk) begin
        activate <= idle;
        refresh <= idle;
        if (busy != 0) busy <= busy - 1'b1;
        if (transfer) begin
            column <= column + 1'b1;
            if (&column) begin
                bank[5] <= !bank[5];
                if (bank[5]) begin
                    receive_data <= idle;
                    send_data <= idle;
                end
            end
        end
        if (op != 0) begin
            // Never queue, drop or retime part of the static trace on a hazard.
            // Collision invalidates the run. Reset is needed after an error.
            if (busy != 0 || enable != 15 || plane > 3 || row > 1455) begin
                collision <= 1;
            end else if (op == 1 || op == 3) begin
                line <= row;
                tier <= plane;
                bank <= {1'b0, pair_no[4], 4'b0};
                activate <= op == 1 ? enable : idle;
                refresh <= op == 3 ? enable : idle;
                opened <= op == 1;
                busy <= 119;
            end else if ((op == 2 || op == 4) && opened &&
                         line == row && tier == plane && bank[4] == pair_no[4]) begin
                column <= 0;
                bank <= {1'b0, pair_no};
                slot <= destination;
                receive_data <= op == 2 ? enable : idle;
                send_data <= op == 4 ? enable : idle;
                busy <= 31;
            end else begin
                collision <= 1;
            end
        end
        if (reset) begin
            busy <= 0;
            opened <= 0;
            collision <= 0;
            activate <= idle;
            refresh <= idle;
            receive_data <= idle;
            send_data <= idle;
        end
    end
endmodule
