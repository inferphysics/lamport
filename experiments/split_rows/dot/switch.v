`timescale 1ps/1ps
module switching;
  reg clk = 0;
  reg [31:0] state = 32'hcbac4175;
  function [31:0] advance;
    input [31:0] x;
    reg [31:0] y;
    begin
      y = x ^ (x << 13);
      y = y ^ (y >> 17);
      advance = y ^ (y << 5);
    end
  endfunction
  function [7:0] finite;
    input [7:0] x;
    begin finite = (&x[6:0]) ? (x ^ 8'd1) : x; end
  endfunction
  reg [15:0] p=0, q=0;
  reg [1:0] init=3, move=0;
  reg [99:0] a=0;
  reg [97:0] b=0;
  wire [15:0] east, south;
  wire [1:0] next_init, next_move;
  wire [99:0] ra;
  wire [23:0] rb;
  wire [31:0] value;
  integer i,t;
`ifdef ROUND
  localparam HALF=500;
  finish_dot uut(.clk(clk),.scale(8'h0),.a(a[49:0]),.b(b[48:0]),.value(value));
`else
  localparam HALF=250;
  patch uut(.clk(clk),.left(p),.up(q),.first(init),.shift(move),
    .drain_a(a),.drain_b(b[23:0]),.right(east),.down(south),.next_first(next_init),
    .next_shift(next_move),.row_a(ra),.row_b(rb));
`endif
  initial begin
    for (t=0;t<1088;t=t+1) begin
      if (t==64) begin
        $dumpfile("switch.vcd");
        $dumpvars(1,uut);
      end
      state=advance(state);
      p={finite(state[31:24]),finite(state[23:16])};
      q={finite(state[15:8]),finite(state[7:0])};
      init={t==1,t==0};
      for (i=0;i<7;i=i+1) begin
        state=advance(state);
        {a,b}={a[67:0],b,state};
      end
      #HALF clk=1;
      #HALF clk=0;
    end
    $finish;
  end
endmodule
