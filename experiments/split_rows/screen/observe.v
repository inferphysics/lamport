// One local monitor per four-port group. Use only for the 512-beat
// service-rate screen. Arm with the read pipeline empty and clear held.
// receive_data goes high after the local read command edge. The codec
// samples on edge 16 and returns a registered result after edge 23.
// Observe that result on edge 24. Ignore unrelated pipeline outputs.
module observe (
    input wire clk, input wire clear,
    input wire [3:0] receive_data, corrected, poison,
    output reg [3:0] repaired, rejected,
    output reg complete, fault
);
    reg [22:0] pipe;
    reg [8:0] count;
    wire valid = pipe[22];

    always @(posedge clk) begin
        if (clear) begin
            pipe <= 0;
            count <= 0;
            complete <= 0;
            repaired <= 0;
            rejected <= 0;
            fault <= 0;
        end else begin
            pipe <= {pipe[21:0], &receive_data};
            if (receive_data != 0 && receive_data != 15) fault <= 1;
            if (valid) begin
                count <= count + 1'b1;
                if (complete) fault <= 1;
                if (&count) complete <= 1;
                repaired <= repaired | corrected;
                rejected <= rejected | poison;
            end else if (|count) begin
                fault <= 1;
            end
        end
    end
endmodule
