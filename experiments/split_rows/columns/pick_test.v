module check_pick;
    reg [3:0] page;
    reg [2:0] pack;
    reg raw, fire;
    wire [8447:0] enables;
    reg [8447:0] expected, seen;
    integer m, n, g, p, tile, count;
    band_pick dut(.*);
    initial begin
        count=0;
        for (m=0; m<2; m=m+1) begin
            raw=m[0];
            seen=0;
            for (n=0; n<128; n=n+1) begin
                page=n[6:3];
                pack=n[2:0];
                fire=0;
                #1;
                if (enables!==0) $fatal(1,"disabled");
                fire=1;
                #1;
                expected=0;
                for (g=0; g<66; g=g+1) begin
                    tile=raw ? n/8 : (n/8) ^ (g & 15);
                    p=(n+4*(g/16))%8;
                    expected[tile*528+g*8+p]=1;
                    count=count+1;
                end
                if (enables!==expected || |(enables & seen)) $fatal(1,"pick");
                seen=seen|enables;
            end
            if (!(&seen)) $fatal(1,"coverage");
        end
        $display("PASS %0d selections, raw and service, one driver per bus", count);
        $finish;
    end
endmodule
