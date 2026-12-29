// Round an exact signed E4M3 dot to binary32. A power-of-two scale
// applied to either input is folded into the exponent. Scale sum -64..64.
module finish_dot(
    input wire clk,
    input wire [49:0] a, input wire [49:1] b,
    input wire signed [7:0] scale,
    output reg [31:0] value
);
    // Register each pair at the first half-ns edge after its launch.
    reg [49:0] x;
    reg [49:1] y;
    reg [7:0] power;
    // Add 50 bits in five ten-bit slices. Compute suffixes only once.
    reg [10:0] lo0;
    reg [39:0] ap0, bp0;
    reg [20:0] lo1;
    reg [29:0] ap1, bp1;
    reg [30:0] lo2;
    reg [19:0] ap2, bp2;
    reg [40:0] lo3;
    reg [9:0] ap3, bp3;
    reg [49:0] signed4;
    reg [49:0] ones;
    reg [49:0] magnitude;
    reg [4:0] comp;
    reg [7:0] s [0:15];
    reg [15:0] sign_pipe;
    integer i;
    reg [49:0] m0,m1,m2,m3,m4;
    reg [5:0] z0,z1,z2,z3,z4;
    reg [24:0] normalized;
    reg increment;
    reg [7:0] exponent;
    reg [24:0] mantissa;
    reg [7:0] exponent1;
    always @(posedge clk) begin
        x <= a;
        y <= b;
        power <= scale;
        s[0] <= power;
        for (i=1;i<16;i=i+1) s[i] <= s[i-1];
        lo0 <= {1'b0,x[9:0]} + {1'b0,y[9:1],1'b0};
        ap0 <= x[49:10];
        bp0 <= y[49:10];
        lo1 <= {{1'b0,ap0[9:0]} + {1'b0,bp0[9:0]} + {10'b0,lo0[10]}, lo0[9:0]};
        ap1 <= ap0[39:10];
        bp1 <= bp0[39:10];
        lo2 <= {{1'b0,ap1[9:0]} + {1'b0,bp1[9:0]} + {10'b0,lo1[20]}, lo1[19:0]};
        ap2 <= ap1[29:10];
        bp2 <= bp1[29:10];
        lo3 <= {{1'b0,ap2[9:0]} + {1'b0,bp2[9:0]} + {10'b0,lo2[30]}, lo2[29:0]};
        ap3 <= ap2[19:10];
        bp3 <= bp2[19:10];
        signed4 <= {ap3 + bp3 + {9'b0,lo3[40]}, lo3[39:0]};
        sign_pipe <= {sign_pipe[14:0],signed4[49]};
        ones <= signed4 ^ {50{signed4[49]}};
        comp[0] <= signed4[49];
        comp[1] <= signed4[49] && !(|signed4[9:0]);
        comp[2] <= signed4[49] && !(|signed4[19:0]);
        comp[3] <= signed4[49] && !(|signed4[29:0]);
        comp[4] <= signed4[49] && !(|signed4[39:0]);
        for(i=0;i<5;i=i+1) magnitude[i*10 +: 10] <= ones[i*10 +: 10] + {9'b0,comp[i]};
        m0 <= |magnitude[49:18] ? magnitude : magnitude << 32;
        z0 <= |magnitude[49:18] ? 6'd0 : 6'd32;
        m1 <= |m0[49:34] ? m0 : m0 << 16;
        z1 <= z0 | (|m0[49:34] ? 6'd0 : 6'd16);
        m2 <= |m1[49:42] ? m1 : m1 << 8;
        z2 <= z1 | (|m1[49:42] ? 6'd0 : 6'd8);
        m3 <= |m2[49:46] ? m2 : m2 << 4;
        z3 <= z2 | (|m2[49:46] ? 6'd0 : 6'd4);
        m4 <= |m3[49:48] ? m3 : m3 << 2;
        z4 <= z3 | (|m3[49:48] ? 6'd0 : 6'd2);
        normalized <= m4[49] ? {1'b0,m4[49:26]} : {1'b0,m4[48:25]};
        increment <= m4[49] ? (m4[25] && (m4[26] || |m4[24:0])) :
                              (m4[24] && (m4[25] || |m4[23:0]));
        exponent <= 8'd158 + s[11] - {2'b00,z4} - {7'b0,!m4[49]};
        mantissa <= normalized + {24'b0,increment};
        exponent1 <= exponent;
        value <= |mantissa[24:23] ?
                 {sign_pipe[8], exponent1 + {7'b0,mantissa[24]}, mantissa[22:0]} : 32'h0;
    end
endmodule
