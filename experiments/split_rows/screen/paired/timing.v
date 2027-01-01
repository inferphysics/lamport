// Test-only command timing at the distribution root. One tick is 2 ns.
// Inputs come from screen_order. Retiming must preserve the relationships
// among commands, pattern selectors, strobes and the burst counter.
module test_timing (
    input wire clk, input wire reset, input wire run, input wire refresh,
    input wire reuse_row, input wire write_page, input wire hold_next,
    input wire last_in_group, input wire [15:0] mask,
    input wire [2:0] plane, input wire [10:0] row, input wire [4:0] pair_id,
    input wire [3:0] bank_group, input wire short_chain, input wire force_cold, input wire full_open,
    output wire complete,
    output wire [2:0] tier, output wire [10:0] line,
    output wire [5:0] bank, output wire [2:0] col,
    output wire [3:0] code,
    output wire [15:0] activate, output wire restore,
    output wire [15:0] reads, output wire [15:0] writes,
    output wire [15:0] close_after
);
    // State advances only on local clock edges. In service, disable this
    // path by resetting. Host must restart if a clock stops or a transfer fails.
    localparam [23:0] PAUSE = 24'd16000000 - 24'd698880;
    reg [6:0] tick;
    reg [2:0] layer;
    reg [10:0] which;
    reg half, dwell;
    reg [23:0] wait_left;
    wire enabled = run && !reset;
    wire delay_hold = wait_left!=0;
    wire end_group = tick==59;
    wire end_sweep = end_group && layer==3 && half && which==1455;
    wire cold = force_cold || !reuse_row;
    wire [6:0] pos = cold ? tick-7'd60 : tick;
    wire [15:0] selected = enabled && !refresh ? mask : 0;
    wire last = force_cold || last_in_group;
    // Two consecutive service beats per tick. Retain 36 ns whenever
    // a row may close. Inside one burst group, reserve 12 ns on
    // reads and 24 ns on writes, with no direction changes.
    wire chain = short_chain && !last;
    wire finish = chain ? (write_page ? pos==27 : pos==21) : pos==33;
    assign complete = enabled && (refresh ? end_sweep && !dwell : finish);
    assign activate = (tick==0 && cold) ? selected : 0;
    assign restore = enabled && refresh && !delay_hold && tick==0;
    assign reads = (!write_page && pos<16) ? selected : 0;
    assign writes = (write_page && pos<16) ? selected : 0;
    assign close_after = (pos==15 && last) ? selected : 0;
    assign code = (full_open || refresh) ? 4'd15 : bank_group;
    assign line = refresh ? which : row[10:0];
    assign tier = refresh ? layer : plane;
    assign bank = refresh ? {1'b0,half,4'b0000} : {pos[3],pair_id};
    assign col = pos[2:0];
    always @(posedge clk) begin
        if (!enabled) begin
            tick<=0;
            layer<=0;
            which<=0;
            half<=0;
            dwell<=0;
            wait_left<=0;
        end else if (!refresh) begin
            if (complete) begin
                tick<=0;
                dwell<=hold_next;
            end else tick<=tick+1'b1;
        end else if (delay_hold) wait_left<=wait_left-1'b1;
        else if (!end_group) tick<=tick+1'b1;
        else begin
            tick<=0;
            if (layer!=3) layer<=layer+1'b1;
            else begin
                layer<=0;
                half<=!half;
                if (half) which<=which==1455 ? 0 : which+1'b1;
            end
            if (end_sweep && dwell) begin
                dwell<=0;
                wait_left<=PAUSE;
            end
        end
    end
endmodule

// One per port and plane. Each bit enables both banks of a pair
// within the selected half. Commands to invalid groups fail closed.
module test_decode (
    input wire [3:0] code,
    output reg [15:0] enabled
);
    always @* begin
        case (code[3:1])
            0: enabled=16'h8787;
            1: enabled=16'h3a55;
            2: enabled=16'he1e1;
            3: enabled=16'h3c3c;
            4: enabled=16'h5aaa;
            5: enabled=16'h555a;
            6: enabled=16'haa3c;
            default: enabled=0;
        endcase
        if (code==15) enabled=16'hffff;
        else if (code<14 && code[0]) enabled=~enabled;
    end
endmodule
