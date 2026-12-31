// One vertical group of four ports on the five-plane option.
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
    output reg [4:0] select_plane, // private selects qualify the shared address and strobes
    output reg [1:0] phase,     // ACT all physical mats congruent to phase, mod 4
    output reg [9:0] wordline,  // after ordinary row selection, before spare substitution
    output reg [6:0] even_mat,  // relative to each vertical port's base, 64*p
    output reg [5:0] odd_mat
);
    // Side start = stripe 175536, i.e. row 1097, bank pair 0, plane 1.
    // Each layer has one metadata and eight append stripes. The stride
    // cannot cross more than one 16-stripe boundary, including at wrap.
    reg [6:0] layer;
    // 175536 through 176255 map to rows 1097 through 1101.
    // All side words are in the upper half. Carry a bounded offset
    // so the column-select carry need not drive a full row subtractor.
    reg [2:0] base_delta;
    reg [2:0] base_plane;
    reg base_half;
    reg [3:0] base_offset;
    wire [4:0] pos = {1'b0,base_offset} + {1'b0,index_in_layer};
    wire [4:0] step = {1'b0,base_offset} + 5'd9;
    wire wrap = base_plane == 3'd4;
    wire [2:0] next_plane = wrap ? 3'd0 : base_plane + 3'd1;
    wire next_half = base_half ^ wrap;
    wire [2:0] next_delta = base_delta + {2'b0,(base_half && wrap)};
    wire [2:0] delta = pos[4] ? next_delta : base_delta;
    wire [2:0] p = side ? (pos[4] ? next_plane : base_plane) : plane;
    wire half = side ? (pos[4] ? next_half : base_half) : bank_pair[4];
    wire [3:0] slot = side ? pos[3:0] : bank_pair[3:0];
    wire upper = side || row >= 11'd580;
    wire [5:0] code = {slot,half,upper};
    wire [10:0] offset_row = side ? (11'd517 + {8'b0,delta})
                                  : (upper ? row - 11'd580 : row);

    reg opened;
    reg [14:0] active_key;
    // Compare both possibilities before selecting on the page carry.
    wire [14:0] direct = {plane,bank_pair[4],row};
    wire [14:0] current = {base_plane,base_half,11'd1097 + {8'b0,base_delta}};
    wire [14:0] following = {next_plane,next_half,11'd1097 + {8'b0,next_delta}};
    wire [14:0] key = side ? (pos[4] ? following : current) : direct;
    wire address_ok = side ? index_in_layer < 9 : (plane < 5 && row < 1160);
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
            base_delta <= 0;
            base_plane <= 1;
            base_half <= 0;
            base_offset <= 0;
            phase <= 0;
            wordline <= 0;
            even_mat <= 0;
            odd_mat <= 0;
        end else if (!legal || fault) begin
            fault <= 1;
        end else begin
            if (cmd >= 1 && cmd <= 4) begin
                select_plane <= 5'b00001 << p;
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
                    base_offset <= step[3:0];
                    if (step[4]) begin
                        base_delta <= next_delta;
                        base_half <= next_half;
                        base_plane <= next_plane;
                    end
                end
                default: begin end
            endcase
        end
    end
endmodule
