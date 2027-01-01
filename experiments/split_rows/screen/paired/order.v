// Test command generator. Inputs are synchronous. Keep a descriptor
// stable until complete. A refresh always invalidates the previous open.
// Refresh at most every 65536 cold or 122880 grouped transfers. Change planes within each sweep.
module screen_order (
    input wire clk, input wire reset, input wire start, input wire complete,
    input wire links_only, // start at the wire walks (alternate steering)
    input wire force_cold, input wire swap, // swap checkerboard and uniform roles at start
    output reg run, output reg refresh, output reg done,
    output wire reuse_row, // only within one eight-column operation
    output wire [3:0] bank_group, // 0..13 = half group. 15 = all pairs.
    output wire last_in_group, output wire hold_next,
    output reg [15:0] mask, output reg [2:0] plane, output wire [10:0] row,
    output wire [4:0] pair_id, output wire [1:0] pattern, output reg inverse,
    output reg [10:0] walking, output reg write_page
);
    localparam [1:0] MARCH=0, TAG=1, WALK=2, SIGNATURE=3;
    localparam [15:0] LAST=16'd46591;
    reg [1:0] stage;
    reg group_id;
    reg [1:0] scan;
    reg [3:0] sweep;
    reg [15:0] address;
    reg [3:0] port;
    reg [16:0] elapsed;
    reg extra, sub;
    reg [2:0] step, burst;
    reg [10:0] index;
    reg last;
    wire split = scan==0;
    wire paired = split && sweep!=0 && sweep!=15;
    wire descending = (sweep==3 || sweep==4) ||
                      (split && (sweep==7 || sweep==8 || sweep==11 || sweep==12));
    wire last_sweep = split ? sweep==15 : sweep==5;
    wire plain_pair = !split && sweep!=0 && !last_sweep;
    wire last_address = descending ? address==0 : address==LAST;
    // Keep every interval homogeneous, including both edges of the paired sweeps.
    wire timeout = (stage==MARCH && paired && !force_cold) ?
                   elapsed==17'd122879 : elapsed==17'd65535;
    wire edge_fill = split && sweep==0 && last_address && plane==3;
    wire edge_split = split && sweep==14 && address==46576 && plane==3 &&
                      group_id && sub && step==4 && burst==7;
    wire boundary = stage==MARCH ? ((last_sweep && last_address && plane==3) ||
                                  edge_fill || edge_split) :
                    stage==TAG ? address==LAST :
                    stage==WALK ? scan==3 && walking==1035 : scan==3;
    reg [15:0] base_mask;
    reg [63:0] columns;
    wire [3:0] column_idx = {sub, burst};
    wire [3:0] local_pair = columns[4*column_idx +: 4];
    assign reuse_row=run && !refresh && stage==MARCH && paired &&
                     burst!=0 && elapsed!=0;
    // The sixteen bank pairs of one half have separate wordline
    // enables. Group codes count through the fourteen half masks.
    wire [3:0] code = sweep-1'b1;
    assign bank_group=(stage==MARCH && paired) ? {code[3:1],sub} : 4'd15;
    assign last_in_group=!(stage==MARCH && paired) || burst==7 || timeout;
    assign hold_next=run && !refresh && stage==TAG && plane==3 && address==LAST && !scan[0];
    assign row=address[15:5];
    assign pair_id=(stage==MARCH && paired) ? {address[4], local_pair} : address[4:0];
    assign pattern=stage==WALK ? 3 : stage==SIGNATURE ? 2 : stage;

    // Same balanced partition for ports and page numbers. Each group
    // visits its eight pages in increasing numerical order.
    always @* begin
        case (sweep)
            4'd1,4'd2: begin base_mask=16'h8787; columns=64'hedcb6543_fa987210; end
            4'd3,4'd4: begin base_mask=16'h3a55; columns=64'hfea87531_dcb96420; end
            4'd5,4'd6: begin base_mask=16'he1e1; columns=64'hcba94321_fed87650; end
            4'd7,4'd8: begin base_mask=16'h3c3c; columns=64'hfe987610_dcba5432; end
            4'd9,4'd10: begin base_mask=16'h5aaa; columns=64'hfda86420_ecb97531; end
            4'd11,4'd12: begin base_mask=16'h555a; columns=64'hfdb97520_eca86431; end
            4'd13,4'd14: begin base_mask=16'haa3c; columns=64'heca87610_fdb95432; end
            default: begin base_mask=16'hffff; columns=0; end
        endcase
        mask=16'hffff;
        if (stage==MARCH && paired) mask=group_id ? ~base_mask : base_mask;
        if (stage==WALK) mask=16'b1 << port;
        if (stage==MARCH) begin
            // Read b, write b, read b twice, write !b.
            write_page=paired ? step==1 || step==4 : sweep==0 || step!=0;
            inverse=paired ? (!sweep[0] ^ (step==4)) :
                    (plain_pair && ((!sweep[0]) ^ (step!=0)));
            walking={10'b0,scan[0]^extra};
        end else begin
            write_page=!scan[0];
            inverse=scan[1];
            walking=stage==WALK ? index : 11'b0;
        end
    end

    always @(posedge clk) begin
        if (reset || (!run && start)) begin
            run<=!reset;
            done<=0; refresh<=0; last<=0;
            stage<=(!reset && links_only) ? WALK : MARCH;
            sweep<=0; scan<=0;
            plane<=0; address<=0; group_id<=0; step<=0;
            sub<=0; burst<=0; extra<=!reset && swap;
            index<=0; port<=0; elapsed<=0;
        end else if (run && complete) begin
            if (refresh) begin
                refresh<=0;
                if (last) begin
                    run<=0;
                    done<=1;
                end
            end else begin
                if (boundary || timeout) begin
                    refresh<=1;
                    elapsed<=0;
                end else begin
                    elapsed<=elapsed+1'b1;
                end
                case(stage)
                    MARCH: begin
                        if (paired && burst!=7)
                            burst<=burst+1'b1;
                        else if ((paired && step!=4) || (plain_pair && step==0)) begin
                            step<=step+1'b1;
                            burst<=0;
                        end else begin
                            burst<=0;
                            step<=0;
                            if (paired && !sub) sub<=1;
                            else if (paired && !group_id) begin
                                sub<=0;
                                group_id<=1;
                            end else begin
                                sub<=0;
                                group_id<=0;
                                if (paired ? (descending ? address[15:4]!=0 :
                                              address[15:4]!=12'd2911) : !last_address) begin
                                    if (paired)
                                        address<=descending ? address-16 : address+16;
                                    else
                                        address<=descending ? address-1'b1 : address+1'b1;
                                end else if (descending ? plane!=0 : plane!=3) begin
                                    plane<=descending ? plane-1'b1 : plane+1'b1;
                                    address<=descending ? (split ? 16'd46576 : LAST) : 0;
                                end else if (!last_sweep) begin
                                    sweep<=sweep+1'b1;
                                    if (sweep==2 || sweep==3 || (split &&
                                        (sweep==6 || sweep==7 || sweep==10 || sweep==11))) begin
                                        address<=split ? 16'd46576 : LAST;
                                        plane<=3;
                                    end else begin
                                        plane<=0;
                                        address<=0;
                                    end
                                end else begin
                                    sweep<=0;
                                    address<=0;
                                    plane<=0;
                                    scan<=split ? 1 : 0;
                                    if (!split) stage<=TAG;
                                end
                            end
                        end
                    end
                    TAG: begin
                            group_id<=0;
                            if (address!=LAST) address<=address+1'b1;
                            else begin
                                address<=0;
                                if (plane!=3) plane<=plane+1'b1;
                                else begin
                                    plane<=0;
                                    scan<=scan+1'b1;
                                    if (scan==3) stage<=WALK;
                                end
                            end
                    end
                    WALK: begin
                        scan<=scan+1'b1;
                        if (scan==3) begin
                            index<=index+1'b1;
                            if (index==1035) begin
                                index<=0;
                                if (port!=15) port<=port+1'b1;
                                else begin
                                    port<=0;
                                    if (plane!=3) plane<=plane+1'b1;
                                    else begin plane<=0; stage<=SIGNATURE; end
                                end
                            end
                        end
                    end
                    SIGNATURE: begin
                        scan<=scan+1'b1;
                        if (scan==3) begin
                            if (plane!=3) plane<=plane+1'b1;
                            else last<=1;
                        end
                    end
                endcase
            end
        end
    end
endmodule
