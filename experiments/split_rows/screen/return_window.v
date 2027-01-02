// One timer per four ports. Start from the registered first group open,
// one edge after tick 0. A decoded data word arrives at tick
// 920 (read) + 65 (first queue read) + 16 (steering) = 1001.
// Compare the valid mask even outside the data window, until clear.
module return_window (
    input wire clk, clear, opened, inverse, select_page,
    input wire [3:0] valid,
    output wire [7:1] number,
    output wire even, odd, page,
    output wire complete,
    output reg fault
);
    reg [10:0] tick;
    reg complement, alternate;
    wire active = tick[10:9] == 2'b10;
    // Adjacent beats have complementary payloads. Adjacent pages differ
    // in data bits 1 and 1017. Use physical port parity to select phase.
    assign number = {tick[8:6],tick[4:1]};
    assign even = tick[0] ^ complement;
    assign odd = ~even;
    assign page = tick[5] ^ alternate;
    assign complete = &tick[10:9];
    always @(posedge clk) begin
        if (clear) begin
            tick <= 0;
            complement <= inverse;
            alternate <= select_page;
            fault <= 0;
        end else begin
            if (valid != {4{active}}) fault <= 1;
            if (tick == 0) begin
                if (opened) tick <= 11'd25;
            end else if (!complete) begin
                tick <= tick + 1'b1;
            end
        end
    end
endmodule
