// A tagged read after a pair of sweeps. Model one cell that decays
// from its sensitive value. No correction or scrubbing on this path.
// The order test covers every address. This bench uses one 32-beat
// page per group per polarity, each with a fresh error indication.
module hold_tb;
    reg clk=0, clear=1, write_test=0, read_test=0;
    reg [1:0] pattern=1;
    reg inverse=0;
    reg [10:0] row=0, walking=0;
    reg [4:0] pair_id=0, beat=0;
    reg [2:0] plane=0;
    reg [1035:0] fifo_out=0, memory_in=0;
    wire [1035:0] bus_out;
    wire bad;
    reg [1035:0] value;
    reg [31:0] field;
    integer g,j,pos,target,first,read_count=0,alarms=0;
    integer tag_checks=0,from_zero=0,from_one=0;
    memory_lane #(.PORT(15)) path(.*);
    task tick;
        begin #1;clk=1;#1;clk=0;end
    endtask

    // No intervening access between the two visits to g. Both use
    // ascending order. End the gap at the second activation.
    task readback(input integer wait_ns,input integer fails_after,input integer vulnerable);
        integer sensed, start_ns, end_ns, dt;
        begin
            start_ns=g*100;
            end_ns=1171200+wait_ns+g*100;
            dt=end_ns-start_ns;
            sensed=0;
            for (j=0;j<32;j=j+1) begin
                beat=j[4:0];
                value[1035:1024]={row[1:0],pair_id,beat};
                for (pos=0;pos<16;pos=pos+1) begin
                    field={4'd15,plane,row,pair_id,beat,pos[3:0]};
                    value[pos*64 +:64]={~field,field};
                end
                if (inverse) value=~value;
                read_test=1;
                memory_in=value;
                if (j==first && dt>fails_after && value[target]==vulnerable[0]) begin
                    memory_in[target]=~memory_in[target];
                    sensed=1;
                    if (target>=1024) tag_checks=tag_checks+1;
                    if (value[target]) from_one=from_one+1;
                    else from_zero=from_zero+1;
                end
                tick;
            end
            read_test=0;tick;
            if (bad!==sensed[0]) $fatal(1,"retention compare at group %d",g);
            if (bad) alarms=alarms+1;
            clear=1;tick;clear=0;
            if (bad!==0) $fatal(1,"failed to clear");
            read_count=read_count+1;
        end
    endtask

    integer c;
    initial begin
        tick;tick;clear=0;
        for (g=0;g<11712;g=g+1) begin
            row=11'(g/12);
            plane=3'(g%6);
            pair_id=5'(16*((g/6)%2)+g%16);
            target=g%1036;
            first=(g/1036+g)%32;
            for (c=0;c<2;c=c+1) begin
                inverse=c[0];
                // The extra 32 ms gap catches a persistent 18 ms
                // defect. The shorter gap and longer-lived controls
                // must stay quiet, even just after a failed compare.
                readback(30828800,18000000,0);
                readback(15000000,18000000,0);
                readback(30828800,18000000,1);
                readback(15000000,18000000,1);
                readback(30828800,32000000,0);
                readback(30828800,32000000,1);
            end
        end
        if (alarms!=23424 || read_count!=140544 || tag_checks!=264 ||
            from_one!=11712 || from_zero!=11712) $fatal(1,"coverage");
        $display("PASS groups=%0d reads=%0d caught=%0d check bits=%0d zero=%0d one=%0d",
                 g,read_count,alarms,tag_checks,from_zero,from_one);
        $finish;
    end
endmodule
