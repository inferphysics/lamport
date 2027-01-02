// Derive the 30 check inputs from a requested logical location.
// page = {stack, port, plane[1:0], row[10:0], pair}. Advance this path with
// the request stream. Start two clocks before data enters protect.
module page_key (
    input wire clk,
    input wire [24:0] page,
    input wire [4:0] beat,
    output reg [29:0] location
);
    reg [24:0] p;
    reg [4:0] b;
    always @(posedge clk) begin
        p <= page;
        b <= beat;
        location[6] <= b[0];
        location[1] <= b[1];
        location[4] <= b[2];
        location[7] <= b[3];
        location[16] <= b[4];
    end
    // Rotate each bundle within columns that agree on check bits
    // 0, 3 and 4. Those three checks protect the selector itself.
    reg [3:0] ring0;
    always @* begin
        case (b[2:0])
            3'd0: ring0 = p[3:0];
            3'd1: ring0 = {p[2:0],p[3:3]};
            3'd2: ring0 = {p[1:0],p[3:2]};
            3'd3: ring0 = {p[0:0],p[3:1]};
            3'd4: ring0 = p[3:0];
            3'd5: ring0 = {p[2:0],p[3:3]};
            3'd6: ring0 = {p[1:0],p[3:2]};
            3'd7: ring0 = {p[0:0],p[3:1]};
        endcase
    end
    always @(posedge clk) {location[26],location[25],location[17],location[8]} <= ring0;
    reg [1:0] ring1;
    always @* begin
        case (b[2:0])
            3'd0: ring1 = p[5:4];
            3'd1: ring1 = {p[4:4],p[5:5]};
            3'd2: ring1 = p[5:4];
            3'd3: ring1 = {p[4:4],p[5:5]};
            3'd4: ring1 = p[5:4];
            3'd5: ring1 = {p[4:4],p[5:5]};
            3'd6: ring1 = p[5:4];
            3'd7: ring1 = {p[4:4],p[5:5]};
        endcase
    end
    always @(posedge clk) {location[24],location[15]} <= ring1;
    reg [6:0] ring2;
    always @* begin
        case (b[2:0])
            3'd0: ring2 = p[12:6];
            3'd1: ring2 = {p[11:6],p[12:12]};
            3'd2: ring2 = {p[10:6],p[12:11]};
            3'd3: ring2 = {p[9:6],p[12:10]};
            3'd4: ring2 = {p[8:6],p[12:9]};
            3'd5: ring2 = {p[7:6],p[12:8]};
            3'd6: ring2 = {p[6:6],p[12:7]};
            3'd7: ring2 = p[12:6];
        endcase
    end
    always @(posedge clk) {location[29],location[28],location[20],location[19],location[11],location[10],location[2]} <= ring2;
    reg [3:0] ring3;
    always @* begin
        case (b[2:0])
            3'd0: ring3 = p[16:13];
            3'd1: ring3 = {p[15:13],p[16:16]};
            3'd2: ring3 = {p[14:13],p[16:15]};
            3'd3: ring3 = {p[13:13],p[16:14]};
            3'd4: ring3 = p[16:13];
            3'd5: ring3 = {p[15:13],p[16:16]};
            3'd6: ring3 = {p[14:13],p[16:15]};
            3'd7: ring3 = {p[13:13],p[16:14]};
        endcase
    end
    always @(posedge clk) {location[27],location[18],location[9],location[0]} <= ring3;
    reg [4:0] ring4;
    always @* begin
        case (b[2:0])
            3'd0: ring4 = p[21:17];
            3'd1: ring4 = {p[20:17],p[21:21]};
            3'd2: ring4 = {p[19:17],p[21:20]};
            3'd3: ring4 = {p[18:17],p[21:19]};
            3'd4: ring4 = {p[17:17],p[21:18]};
            3'd5: ring4 = p[21:17];
            3'd6: ring4 = {p[20:17],p[21:21]};
            3'd7: ring4 = {p[19:17],p[21:20]};
        endcase
    end
    always @(posedge clk) {location[23],location[22],location[14],location[13],location[5]} <= ring4;
    reg [2:0] ring5;
    always @* begin
        case (b[2:0])
            3'd0: ring5 = p[24:22];
            3'd1: ring5 = {p[23:22],p[24:24]};
            3'd2: ring5 = {p[22:22],p[24:23]};
            3'd3: ring5 = p[24:22];
            3'd4: ring5 = {p[23:22],p[24:24]};
            3'd5: ring5 = {p[22:22],p[24:23]};
            3'd6: ring5 = p[24:22];
            3'd7: ring5 = {p[23:22],p[24:24]};
        endcase
    end
    always @(posedge clk) {location[21],location[12],location[3]} <= ring5;
endmodule
