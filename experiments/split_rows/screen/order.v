// Issue one descriptor at a time to the normal controller. complete is a
// one-cycle pulse when a page or a full refresh has finished. Keep outputs
// stable until that pulse. Reset and start are synchronous.
module screen_order (
    input wire clk, input wire reset, input wire start, input wire complete,
    output reg run, output reg refresh, output reg done,
    output reg [23:0] mask, output reg [1:0] plane, output wire [10:0] row,
    output wire [4:0] pair_id, output wire [1:0] pattern, output reg inverse,
    output reg [9:0] walking, output reg write_page
);
    localparam [1:0] MARCH=0, TAG=1, WALK=2, SIGNATURE=3;
    localparam [15:0] LAST=16'd41343;
    reg [1:0] stage;
    reg [1:0] group_id;
    reg [1:0] scan;
    reg [2:0] sweep;
    reg [15:0] address;
    reg [4:0] port;
    reg [16:0] elapsed;
    reg write_back;
    reg [9:0] index;
    reg last;
    wire descending = sweep==3 || sweep==4;
    wire edge_word = descending ? address==0 : address==LAST;
    wire edge_group = descending ? group_id==0 : group_id==2;
    wire paired = sweep>=1 && sweep<=4;
    wire advance = !paired || write_back;
    wire scan_done = sweep==5 && edge_word && edge_group;
    wire boundary = stage==MARCH ? scan_done :
                    stage==TAG ? address==LAST && group_id==2 :
                    stage==WALK ? scan==3 && walking==1023 : scan==3;
    assign row=address[15:5];
    assign pair_id=address[4:0];
    assign pattern = stage==WALK ? 3 : stage==SIGNATURE ? 2 : stage;

    // All masks visit the same page before moving to the next.
    always @* begin
        case ({scan,group_id})
            4'd0: mask = 24'h0490c7;
            4'd1: mask = 24'h924b20;
            4'd2: mask = 24'h692418;
            4'd4: mask = 24'hc62580;
            4'd5: mask = 24'h21c249;
            4'd6: mask = 24'h181836;
            4'd8: mask = 24'h0a7068;
            4'd9: mask = 24'h708192;
            4'd10: mask = 24'h850e05;
            4'd12: mask = 24'h00873c;
            4'd13: mask = 24'h4f0842;
            4'd14: mask = 24'hb07081;
            default: mask=0;
        endcase
        if (stage==WALK) mask=24'b1 << port;
        if (stage==SIGNATURE) mask=24'hffffff;
        if (stage==MARCH) begin
            write_page=sweep==0 || write_back;
            inverse=(sweep==2 || sweep==4) ^ write_back;
            walking={9'b0,scan[0]};
        end else begin
            write_page=!scan[0];
            inverse=scan[1];
            walking=stage==WALK ? index : 10'b0;
        end
    end

    always @(posedge clk) begin
        if (reset || (!run && start)) begin
            run<=!reset;
            done<=0; refresh<=0; last<=0;
            stage<=MARCH; sweep<=0; scan<=0;
            plane<=0; address<=0; group_id<=0;
            index<=0; write_back<=0; port<=0; elapsed<=0;
        end else if (run && complete) begin
            if (refresh) begin
                refresh<=0;
                if (last) begin
                    run<=0;
                    done<=1;
                end
            end else begin
                if (boundary || elapsed==74999) begin
                    refresh<=1;
                    elapsed<=0;
                end else begin
                    elapsed<=elapsed+1'b1;
                end
                case(stage)
                    MARCH: begin
                        if (!advance) begin
                            write_back<=1;
                        end else begin
                            write_back<=0;
                            if (!edge_group) group_id<=descending ? group_id-1'b1 : group_id+1'b1;
                            else if (!edge_word) begin
                                group_id<=descending ? 2 : 0;
                                address<=descending ? address-1'b1 : address+1'b1;
                            end else begin
                                // Sweeps 3 and 4 run downwards, including the mask order.
                                address<=(sweep==2 || sweep==3) ? LAST : 0;
                                group_id<=(sweep==2 || sweep==3) ? 2 : 0;
                                if (sweep!=5) sweep<=sweep+1'b1;
                                else begin
                                    sweep<=0;
                                    scan<=scan+1'b1;
                                    if (scan==3) begin
                                        if (plane==2) begin stage<=TAG; plane<=0; end
                                        else plane<=plane+1'b1;
                                    end
                                end
                            end
                        end
                    end
                    TAG: begin
                        if (group_id!=2) group_id<=group_id+1'b1;
                        else begin
                            group_id<=0;
                            if (address!=LAST) address<=address+1'b1;
                            else begin
                                address<=0;
                                if (plane!=2) plane<=plane+1'b1;
                                else begin
                                    plane<=0;
                                    scan<=scan+1'b1;
                                    if (scan==3) stage<=WALK;
                                end
                            end
                        end
                    end
                    WALK: begin
                        scan<=scan+1'b1;
                        if (scan==3) begin
                            index<=index+1'b1;
                            if (index==1023) begin
                                if (port!=23) port<=port+1'b1;
                                else begin
                                    port<=0;
                                    if (plane!=2) plane<=plane+1'b1;
                                    else begin plane<=0; stage<=SIGNATURE; end
                                end
                            end
                        end
                    end
                    SIGNATURE: begin
                        scan<=scan+1'b1;
                        if (scan==3) begin
                            if (plane!=2) plane<=plane+1'b1;
                            else last<=1;
                        end
                    end
                endcase
            end
        end
    end
endmodule
