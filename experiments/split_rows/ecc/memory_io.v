// Functional harness. The scheduler supplies each intended address two
// clocks before data reaches the port. Wires between blocks have no delay.
module memory_io (
    input wire clk, input wire read,
    input wire [24:0] page, input wire [4:0] beat,
    input wire [1023:0] payload, input wire [11:0] check_in,
    output wire [1023:0] data_out, output wire [11:0] check_out,
    output wire corrected, output wire poison
);
    wire [29:0] location;
    page_key selector(.clk(clk),.page(page),.beat(beat),.location(location));
    protect port_io(.clk(clk),.read(read),.location(location),
        .payload(payload),.check_in(check_in),.data_out(data_out),
        .check_out(check_out),.corrected(corrected),.poison(poison));
endmodule
