`timescale 1ps/1ps
// Check the burst register boundary for all 16 parallel words in
// each nibble position and direction. Each test uses one DQ lane.
module check_burst;
    reg clk = 0, fetch = 0, commit = 0, from_logic = 0;
    reg [3:0] from_array = 0;
    wire to_logic;
    wire [3:0] to_array;
    burst4 uut(.*);

    integer n, k, i, t, col, count, expected, raw;
    integer step, sample, free_at;
    reg [3:0] word, prior;
    reg [3:0] memory [0:127];
    reg [3:0] oracle [0:127];

    task automatic pulse;
        begin
            #(step*500) clk=1;
            #(step*500) clk=0;
        end
    endtask

    // The active page has eight four-beat chunks. Prepare a
    // different bit pattern at each successive pin and transfer.
    function automatic [3:0] value(input integer j, input integer tag);
        value = (173*tag + 71*j) & 15;
    endfunction

    // A transfer is launched at the left boundary of its first
    // interval. The write samples after each interval. The read
    // loads at the end of its first four and then shifts each edge.
    task automatic write_pages(input integer pages, input integer tag);
        begin
            fetch=0;
            for (col=0;col<pages*8;col=col+1) begin
                if (raw && col%8==0 && col>0) begin
                    // Adjacent writes with the grouped 36 ns gap.
                    for(t=0;t<18;t=t+1) pulse;
                end
                word=value(col,tag);
                oracle[col]=word;
                prior=to_array;
                for(i=0;i<4;i=i+1) begin
                    from_logic=word[i];
                    commit=i==3;
                    pulse;
                    if (i<3 && to_array!==prior) $fatal(1,"short write pulse");
                end
                commit=0;
                if (to_array!==oracle[col]) $fatal(1,"serial write");
                // Hold the latched word through the whole column slot.
                memory[col]=to_array;
                count=count+1;
            end
            for(i=0;i<4;i=i+1) begin
                pulse;
                if (to_array!==oracle[8*pages-1]) $fatal(1,"write drain");
            end
        end
    endtask

    task automatic read_pages(input integer pages);
        begin
            // 'pages' consecutive at full speed, or the 16 ns
            // inter-page read gap in the slower diagnostic program.
            sample=0;
            free_at=0;
            expected=0;
            for(t=0; t<pages*(32+8*raw)+8*(1-raw); t=t+1) begin
                col=t%(32+8*raw);
                k=t/(32+8*raw);
                fetch=col<32 && k<pages && col%4==3;
                if (fetch) from_array=memory[k*8+col/4];
                else from_array=~from_array;
                from_logic=~from_logic;
                pulse;
                if (fetch) begin
                    if (free_at>t) $fatal(1,"serializer still occupied");
                    free_at=t+4;
                end
                if (free_at>t) begin
                    if (to_logic!==oracle[expected/4][expected%4])
                        $fatal(1,"read data, index %d",expected);
                    expected=expected+1;
                    sample=sample+1;
                end
            end
            if (sample!=pages*32) $fatal(1,"read count");
        end
    endtask

    initial begin
        count=0;
        if ($test$plusargs("power")) begin
            $dumpfile("switch.vcd");
            $dumpvars(0,uut);
            step=1;
            raw=0;
            // Service writes followed by reads. Repeat at 1 GHz.
            // Toggle unused inputs as well in the read intervals.
            for(n=0;n<16;n=n+1) begin
                write_pages(16,n);
                read_pages(16);
            end
            $display("PASS switching %0d nibbles each way",count);
            $finish;
        end
        for(raw=0;raw<2;raw=raw+1) begin
            step=1+raw;
            for(n=0;n<256;n=n+1) begin
                write_pages(16/(raw+1),n);
                read_pages(16/(raw+1));
            end
        end
        $display("PASS nibbles per direction %0d",count);
        $finish;
    end
endmodule
