// One tile (four mats) per physical bank pair in this band. The
// hardwired TILE number changes only the permutation of one-hot lines.
// Slot can be pipelined ahead of the strobe. Keep each decoded mask
// stable until the last strobe falls. No page shares the driven bus.
module tile_pick #(
    parameter [3:0] TILE=0
)(
    input wire [15:0] slot, // decoded logical pair, low four bits
    input wire raw,        // raw uses physical pair directly
    input wire [7:0] pulse,
    output wire [527:0] enable
);
    wire [15:0] pages = raw ? {16{slot[TILE]}} : slot;
    for (genvar g=0; g<66; g=g+1) begin : group
        // Alternate the two 16-beat halves every sixteen groups.
        // The four taps in each phase remain in order.
        for (genvar p=0; p<8; p=p+1) begin : phases
            assign enable[g*8+p] = pages[TILE ^ (g%16)] & pulse[p ^ ((g/16%2)*4)];
        end
    end
endmodule

module band_pick (
    input wire [3:0] page,
    input wire [2:0] pack,
    input wire raw, input wire fire,
    output wire [8447:0] enables
);
    wire [15:0] slot = 16'h1 << page;
    wire [7:0] pulse = {8{fire}} & (8'h1 << pack);
    for (genvar j=0; j<16; j=j+1) begin : tiles
        tile_pick #(.TILE(j[3:0])) unit(
            .slot(slot),.raw(raw),.pulse(pulse),.enable(enables[j*528 +: 528]));
    end
endmodule
