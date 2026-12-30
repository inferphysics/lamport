// Keep the current page descriptor through the drain and capture the
// port alarms before clearing them. Flip the first or last beat
// of a 32-cycle page for every physical group. A clean page always follows.
module diagnose_tb;
    reg clk=0, clear=1, write_test=0, read_test=0;
    reg [1:0] pattern=0;
    reg inverse=0;
    reg [10:0] row=0, walking=0;
    reg [4:0] pair_id=0, beat=0;
    reg [2:0] plane=0;
    reg [1035:0] fifo_out=0, memory_in=0;
    wire [1035:0] bus_out;
    wire bad;
    integer group_id, reported, count=0, faulted=0, j;
    memory_lane #(.PORT(0)) path(.*);
    task tick;
        begin #1;clk=1;#1;clk=0;end
    endtask
    task transfer(input integer flip);
        begin
            for (j=0;j<32;j=j+1) begin
                read_test=1;
                beat=j[4:0];
                memory_in=0;
                if (j==flip) memory_in[group_id%1036]=1'b1;
                tick;
            end
            // One clock drains the last comparison. Sample at the next
            // edge with clear asserted. No read until this clear completes.
            read_test=0;
            memory_in=0;
            tick;
            if (bad!==(flip>=0)) $fatal(1,"lost or stale flag");
            if (bad) begin
                reported=(row*2+32'(pair_id[4]))*6+32'(plane);
                if (reported!=group_id) $fatal(1,"wrong repair group");
                faulted=faulted+1;
            end
            clear=1;tick;clear=0;
            if (bad!==0) $fatal(1,"failed to rearm");
            count=count+1;
        end
    endtask
    initial begin
        tick;tick;clear=0;
        for(group_id=0;group_id<11712;group_id=group_id+1)begin
            row=11'(group_id/12);
            pair_id=5'(16*((group_id/6)%2)+(group_id%16));
            plane=3'(group_id%6);
            transfer(0);
            transfer(-1);
            transfer(31);
            transfer(-1);
        end
        if (count!=46848 || faulted!=23424) $fatal(1,"incomplete");
        $display("PASS groups=%0d read pages=%0d detected=%0d",group_id,count,faulted);
        $finish;
    end
endmodule
