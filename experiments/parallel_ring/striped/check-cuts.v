// Check every accepted command, plus deliberately stalled clocks.
// The cadence is compressed. The sum of requested clocks is not.
`default_nettype none
module check_cuts;
    reg clk, reset, elapsed;
    wire [2:0] mode, cut;
    wire [23:0] clocks;
    wire [13:0] address;
    wire [10:0] walking;
    wire [3:0] single_bank;
    wire [1:0] kind;
    wire side, descending, write, invert;
    cuts dut(.*);
    integer visits, trains, pages, waiting, steps, i, j, q, lane, bank;
    reg [63:0] cycles;
    task pulse;
        begin #1; clk=1; #1; clk=0; end
    endtask
    task take(input integer m, input integer ticks);
        begin
            if (steps % 997 == 0) begin
                elapsed=0; pulse(); elapsed=1;
            end
            if (mode !== m || clocks !== ticks)
                $fatal(1,"Interval %d got %d/%d, expected %d/%d",steps,mode,clocks,m,ticks);
            cycles=cycles+ticks;
            steps=steps+1;
            pulse();
        end
    endtask
    task refresh;
        begin
            take(0,11648*60);
            trains=trains+1;
        end
    endtask
    task half_pass(input integer label, s, rev, wr, data, inv);
        integer n;
        begin
            for (n=0;n<11648;n=n+1) begin
                if (cut!==label || side!==s || descending!==rev ||
                    write!==wr || invert!==inv || kind!==data ||
                    address!==(rev ? 11647-n : n))
                    $fatal(1,"Mismatch at visit %d, step %d",visits,steps);
                take(1,60+8*50);
                visits=visits+1;
                if ((n+1)%4096==0 || n==11647) refresh();
            end
        end
    endtask
    initial begin
        visits=0; trains=0; pages=0; waiting=0; steps=0; cycles=0;
        clk=0; reset=1; elapsed=0;
        pulse(); reset=0; elapsed=1;
        refresh();
        for (i=0;i<2;i=i+1) half_pass(0,i,0,1,0,0);
        for (i=0;i<8;i=i+1)
            for (j=0;j<2;j=j+1)
                for (q=0;q<2;q=q+1) begin
                    half_pass(i,j^q,j,0,0,j);
                    half_pass(i,j^q,j,1,0,!j);
                end
        for (i=0;i<2;i=i+1) half_pass(7,i,0,0,0,0);
        for (i=1;i<=2;i=i+1)
            for (j=0;j<2;j=j+1) begin
                for (q=0;q<2;q=q+1) half_pass(0,q,0,1,i,j);
                if (i==2) begin
                    take(2,16000000-11648*60); refresh();
                    waiting=waiting+1;
                end
                for (q=0;q<2;q=q+1) half_pass(0,q,0,0,i,j);
            end
        if (cycles*2!==64'd1317790720 || trains!=255 ||
            visits!=978432 || waiting!=2) $fatal(1,"Array counters");
        $display("array visits=%d trains=%d holds=%d ns=%d",visits,trains,waiting,cycles*2);
        cycles=0;
        for (i=0;i<2;i=i+1)
            for (j=0;j<8;j=j+1)
                for (bank=0;bank<16;bank=bank+1)
                    for (lane=0;lane<1028;lane=lane+1)
                        for (q=1;q>=0;q=q-1) begin
                            if (invert!==i || address!==j || single_bank!==bank ||
                                walking!==lane || write!==q || kind!==3)
                                $fatal(1,"Mismatch at walk page %d",pages);
                            take(3,110); pages=pages+1;
                        end
        repeat(3) take(4,0);
        if (pages!=526336 || cycles*2!==64'd115793920) $fatal(1,"Walk counters");
        $display("raw pages per port=%d ns=%d",pages,cycles*2);
        $finish;
    end
endmodule
`default_nettype wire
