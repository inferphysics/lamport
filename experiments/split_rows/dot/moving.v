`timescale 1ps/1ps
// Check all offsets, pauses, every input bit and back-to-back changes.
// The switching trace uses random data including both halves.
module moving;
    integer i,j,k;
    reg clk=0;
    reg [127:0] words;
    reg [3:0] start;
    reg [31:0] state=32'h86d5330b;
    task automatic mix;
        begin
            state=state^(state<<13);
            state=state^(state>>17);
            state=state^(state<<5);
        end
    endtask

`ifdef ALIGN
    reg used=0, odd=0;
    wire [63:0] aligned;
    reg [63:0] reference [0:7];
    stagger uut(.clk(clk),.odd(odd),.used(used),.both(words),.aligned(aligned));
    localparam DT=250;
`else
    reg [127:0] reference [0:3];
    wire [127:0] rotated;
    rotate_ports uut(.clk(clk),.start(start),.data(words),.result(rotated));
    localparam DT=500;
`endif

    initial begin
        // One-hot impulses at every offset, then a 2,048-clock power trace.
        for(i=0;i<4128;i=i+1) begin
            if (i==2080) begin
                $dumpfile("switch.vcd");
                $dumpvars(1,uut);
            end
`ifdef ALIGN
            odd=i[0];
            if (!odd) begin
                if (i<2048) words=128'd1<<((i/2)%128);
                else for(k=0;k<4;k=k+1) begin
                    mix();
                    words[32*k+:32]=state;
                end
                used=i<1792 || i>=2080;
            end
            for (j=7;j>0;j=j-1) reference[j]=reference[j-1];
            reference[0]=used ? (odd ? words[127:64] : words[63:0]) : 0;
            #DT clk=1;
            #DT;
            if (i>=7)
                for (j=0;j<8;j=j+1)
                    if (aligned[8*j+:8]!==reference[j][8*j+:8])
                        $fatal(1,"stagger %d col %d",i,j);
`else
            if (i<2048) begin
                words=128'd1<<i[6:0];
                start=i[10:7];
            end else begin
                for(k=0;k<4;k=k+1) begin
                    mix();
                    words[32*k+:32]=state;
                end
                mix();
                start=state[3:0];
            end
            for (j=3;j>0;j=j-1) reference[j]=reference[j-1];
            for (j=0;j<16;j=j+1)
                reference[0][8*j+:8]=words[8*((start+j)%16)+:8];
            #DT clk=1;
            #DT;
            if (i>=3 && reference[3]!==rotated) $fatal(1,"rotate %d",i);
`endif
            clk=0;
        end
        $display("PASS %d input clocks",i);
        $finish;
    end
endmodule
