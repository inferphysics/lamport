// One half-duplex port. Store 1024 data bits and 12 systematic checks.
// The eight rising edges include input capture and the output register.
// Read 1 consumes a codeword. Read 0 generates a codeword from payload.
// Flush read=0 for eight cycles and ignore results before enabling a port.
// Bind words to 25 rotated page bits and five beat bits from the requester.
// A poison flag invalidates the step even when data_out looks correct.
module protect (
    input wire clk, input wire read, input wire [29:0] location,
    input wire [1023:0] payload, input wire [11:0] check_in,
    output reg [1023:0] data_out, output reg [11:0] check_out,
    output reg corrected, output reg poison
);
    reg [1023:0] q1, q2, q3, q4, q5, q6, q7;
    reg r1, r2, r3, r4, r5, r6;
    reg [11:0] c1, c2, c3, c4, c5, c6, c7;
    always @(posedge clk) begin
        q1 <= payload;
        q2 <= q1;
        q3 <= q2;
        q4 <= q3;
        q5 <= q4;
        q6 <= q5;
        q7 <= q6;
        r1 <= read;
        r2 <= r1;
        r3 <= r2;
        r4 <= r3;
        r5 <= r4;
        r6 <= r5;
        c1 <= check_in;
        c2 <= c1;
        c3 <= c2;
        c4 <= c3;
        c5 <= c4;
    end

    // A matrix of 32 by 32 data bits. Reduce eight at a time along
    // both axes. The two sets of partials are shared by all checks.
    reg [127:0] rp, cp;
    reg [31:0] rows, cols;
    for (genvar i=0; i<32; i=i+1) begin : slices
        wire [31:0] col;
        for (genvar k=0; k<32; k=k+1) begin : transpose
            assign col[k] = q1[k*32+i];
        end
        for (genvar b=0; b<4; b=b+1) begin : folds
            always @(posedge clk) begin
                rp[4*i+b] <= ^q1[32*i+8*b +: 8];
                cp[4*i+b] <= ^col[8*b +: 8];
            end
        end
        always @(posedge clk) begin
            rows[i] <= ^rp[i*4 +: 4];
            cols[i] <= ^cp[i*4 +: 4];
        end
    end
    function automatic [31:0] mask(input integer digit);
        integer j;
        begin
            for (j=0; j<32; j=j+1)
                mask[j] = digit==5 ? ^j : j[digit];
        end
    endfunction
    reg [5:0] left, right;
    reg even_half, odd_half;
    for (genvar i=0; i<6; i=i+1) begin : weights
        always @(posedge clk) begin
            left[i] <= ^(rows & mask(i));
            right[i] <= ^(cols & mask(i));
        end
    end
    always @(posedge clk) begin
        even_half <= ^rows[15:0];
        odd_half <= ^rows[31:16];
    end
    // Use another set of odd columns for 18 data positions. Fold
    // their changes in parallel with the standard partial reductions.
    // Mark them with bits 11:10 = 01. Fold parity into digit 4.
    function automatic [17:0] delta(input [1023:0] q);
        integer j;
        begin
            delta = {15'b0,q[354:352]};
            for (j=0; j<16; j=j+1)
                if (j!=11) delta[(j<11 ? 3 : 2)+j] = q[543 + 32*j];
        end
    endfunction
    wire [17:0] special = delta(q1);
    reg [3:0] middle;
    reg flip3, fill3;
    reg [11:0] adjust;
    always @(posedge clk) begin
        middle[0] <= ^(special[8:0] & 9'h0b1);
        middle[1] <= ^(special[8:0] & 9'h14e);
        middle[2] <= ^(special[17:9] & 9'h0c6);
        middle[3] <= ^(special[17:9] & 9'h139);
        flip3 <= middle[0] ^ middle[2];
        fill3 <= middle[1] ^ middle[3];
        adjust <= {flip3 ^ fill3 ^ q3[0],fill3,5'd0,flip3,1'b0,{3{q3[0]}}};
    end
    wire [11:0] parity = {even_half ^ odd_half, left[5] ^ right[5],
                          left[4:0],right[4:0]} ^ adjust;
    // The 30 address columns have one bit in each of three fields.
    // An address-only mismatch may alias but cannot trigger correction.
    reg [29:0] addr;
    reg [9:0] tag2, tag3, tag4;
    function automatic [29:0] positions(input integer bitno);
        integer j;
        begin
            for (j=0; j<30; j=j+1)
                positions[j] = j%3==bitno || (3+j/3%3)==bitno || (6+j/9)==bitno;
        end
    endfunction
    for (genvar j=0; j<10; j=j+1) begin : protect_address
        always @(posedge clk) tag2[j] <= ^(addr & positions(j));
    end
    reg [11:0] s;
    always @(posedge clk) begin
        addr <= location;
        tag3 <= tag2;
        tag4 <= tag3;
        s <= parity ^ {2'b00,tag4} ^ (r4 ? c4 : 12'b0);
    end

    reg [31:0] hi, lo;
    reg [11:0] unit_bit;
    reg wrong, data_bit, any_error;
    wire lo_slot = s[9:5]==11 && !s[3] && !s[2] && !(&s[1:0]);
    wire hi_slot = s[9] && &s[3:0] && s[8:5]!=11;
    wire alternate = (lo_slot && !s[4]) || (hi_slot && s[4]);
    wire [4:0] digit = s[11] ? s[4:0] :
                       s[10] ? {s[9],s[3:0]} : 5'd0;
    for (genvar j=0; j<32; j=j+1) begin : decode
        always @(posedge clk) begin
            hi[j] <= s[9:5]==j;
            lo[j] <= digit==j;
        end
    end
    for (genvar k=0; k<12; k=k+1) begin : units
        always @(posedge clk) unit_bit[k] <= s==(12'b1 << k);
    end
    always @(posedge clk) begin
        wrong <= ^s;
        any_error <= |s;
        data_bit <= (s[11] && |s[9:0] && !alternate) ||
                    (!s[11] && s[10] && (lo_slot || hi_slot)) || s==12'h007;
        c6 <= r5 ? c5 : s;
    end
    reg [31:0] hit_row, hit_col;
    reg fixed_error, failed;
    wire valid_change = wrong && data_bit;
    always @(posedge clk) begin
        hit_row <= hi & {32{r6 && valid_change}};
        // The exception for position 0 has syndrome 0x007.
        hit_col <= lo;
        c7 <= c6 ^ (r6 ? unit_bit : 12'b0);
        fixed_error <= r6 && (valid_change || |unit_bit);
        failed <= r6 && any_error && !(valid_change || |unit_bit);
        corrected <= fixed_error;
        poison <= failed;
        check_out <= c7;
    end
    for (genvar row=0; row<32; row=row+1) begin : repair
        always @(posedge clk)
            data_out[32*row +: 32] <= q7[32*row +: 32] ^ (hit_col & {32{hit_row[row]}});
    end
endmodule
