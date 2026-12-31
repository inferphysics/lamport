// One vertical group of four ports on the four-plane option.
// Payload masks gate I/O only. The analog ACT and restore are collective.
// One cycle of digital admission. An external sequencer owns all delays.
module edge_issue (
    input wire clk,
    input wire reset,
    input wire [2:0] cmd,       // 0 idle, 1 ACT, 2 read, 3 write, 4 close, 5 next layer
    input wire [3:0] mask,
    input wire side,            // choose the packed side stripe below
    input wire [3:0] index_in_layer,
    input wire [2:0] plane,
    input wire [4:0] bank_pair,
    input wire [10:0] row,
    output reg fault,
    output reg [3:0] activate,
    output reg [3:0] restore,
    output reg [3:0] read_en,
    output reg [3:0] write_en,
    output reg [3:0] select_plane, // private selects qualify the shared address and strobes
    output reg [1:0] phase,     // ACT all physical mats congruent to phase, mod 4
    output reg [9:0] wordline,  // after ordinary row selection, before spare substitution
    output reg [6:0] even_mat,  // relative to each vertical port's base, 64*p
    output reg [5:0] odd_mat
);
    // Stripe 175536 = 1371 * 128 + 48. Four layers of memory
    // make the plane and bank half adjacent bits of the group index.
    // In the last layer the largest valid position is 48+9*79+8=767.
    reg [6:0] layer;
    reg [9:0] base;
    wire [4:0] pos = {1'b0,base[3:0]} + {1'b0,index_in_layer};
    wire [5:0] here = base[9:4];
    wire [5:0] next_group = here + 6'd1;
    wire [5:0] picked = pos[4] ? next_group : here;
    wire [1:0] p = side ? picked[1:0] : plane[1:0];
    wire half = side ? picked[2] : bank_pair[4];
    wire [3:0] slot = side ? pos[3:0] : bank_pair[3:0];
    wire upper = side || row >= 11'd728;
    wire [5:0] code = {slot,half,upper};
    wire [10:0] offset_row = side ? (11'd643 + {8'b0,picked[5:3]})
                                  : (upper ? row - 11'd728 : row);

    reg opened;
    reg [13:0] active_key;
    // Compare against both possible groups before selecting on the slot carry.
    wire [13:0] direct = {plane[1:0],bank_pair[4],row};
    wire [13:0] current = {here[1:0],here[2],11'd1371 + {8'b0,here[5:3]}};
    wire [13:0] following = {next_group[1:0],next_group[2],11'd1371 + {8'b0,next_group[5:3]}};
    wire [13:0] key = side ? (pos[4] ? following : current) : direct;
    wire address_ok = side ? index_in_layer < 9 : (plane < 4 && row < 1456);
    wire side_hit = pos[4] ? (following == active_key) : (current == active_key);
    wire matching = opened && address_ok && (side ? side_hit : direct == active_key);
    reg legal;
    always @* begin
        case (cmd)
            0: legal = 1;
            1: legal = !opened && address_ok && (&mask);
            2,3: legal = matching && (|mask);
            4: legal = matching && (&mask);
            5: legal = !opened && layer < 79;
            default: legal = 0;
        endcase
    end

    always @(posedge clk) begin
        select_plane <= 0;
        activate <= 0;
        restore <= 0;
        read_en <= 0;
        write_en <= 0;
        if (reset) begin
            fault <= 0;
            opened <= 0;
            active_key <= 0;
            layer <= 0;
            base <= 10'd48;
            phase <= 0;
            wordline <= 0;
            even_mat <= 0;
            odd_mat <= 0;
        end else if (!legal || fault) begin
            fault <= 1;
        end else begin
            if (cmd >= 1 && cmd <= 4) begin
                select_plane <= 4'b0001 << p;
                phase <= code[1:0];
                wordline <= offset_row[9:0];
                even_mat <= code == 0 ? 7'd64 : {1'b0,code};
                odd_mat <= code;
            end
            case (cmd)
                1: begin
                    activate <= 4'b1111;
                    opened <= 1;
                    active_key <= key;
                end
                2: read_en <= mask;
                3: write_en <= mask;
                4: begin
                    restore <= 4'b1111;
                    opened <= 0;
                end
                5: begin
                    layer <= layer + 1'b1;
                    base <= base + 10'd9;
                end
                default: begin end
            endcase
        end
    end
endmodule
