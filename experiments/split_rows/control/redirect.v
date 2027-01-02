// Load exactly 16 entries in slot order, shift a second copy through for
// readback and check it in the loader. Lock once before issuing commands.
// Slot i redirects {plane,half,row} to {plane,half,1440+i}. All ports and
// all 16 pairs in a group move together. Refresh always uses the raw row.
module redirect (
    input wire clk, input wire reset,
    input wire load, input wire lock, input wire [14:0] entry,
    output wire [14:0] readback, output reg locked, output reg error,
    input wire [2:0] op, input wire [2:0] plane,
    input wire half, input wire [10:0] row,
    output reg [10:0] physical, output reg replaced
);
    // Even parity, plane, half, row. The all-ones key disables a slot.
    // The loader verifies unique keys and availability of the spare.
    reg [14:0] table_word [0:15];
    reg [4:0] count;
    wire [15:0] parity;
    wire [15:0] match_key;
    reg [13:0] key;
    reg move;
    reg [10:0] original;
    reg [15:0] hit;
    reg [10:0] delayed;
    reg active;
    assign readback = table_word[0];
    for (genvar i=0; i<16; i=i+1) begin : slots
        assign parity[i] = ^table_word[i];
        assign match_key[i] = key == table_word[i][13:0];
    end
    reg [3:0] target;
    integer j;
    always @* begin
        target = 0;
        for (j=0; j<16; j=j+1)
            target = target | (j[3:0] & {4{hit[j]}});
    end
    integer k;
    always @(posedge clk) begin
        if (load && !locked) begin
            for (k=0; k<15; k=k+1) table_word[k] <= table_word[k+1];
            table_word[15] <= entry;
            if (count < 16) count <= count + 1'b1;
        end
        if (lock && !locked && !load && count == 16) locked <= 1;
        if ((locked && (load || |parity)) ||
            (lock && (load || count != 16)) ||
            (op != 0 && (!locked || plane >= 4 ||
             (op == 3 ? row >= 1456 : row >= 1382)))) error <= 1;
        key <= {plane[1:0], half, row};
        original <= row;
        move <= op == 1 || op == 2 || op == 4;
        hit <= match_key;
        active <= move;
        delayed <= original;
        physical <= (active && |hit) ? {7'd90,target} : delayed;
        replaced <= active && |hit;
        if (reset) begin
            count <= 0;
            locked <= 0;
            error <= 0;
            move <= 0;
            active <= 0;
            replaced <= 0;
        end
    end
endmodule
