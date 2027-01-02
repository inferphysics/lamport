// Compute membership by enumeration, and data one wire at a time.
`default_nettype none
module check_port;
    reg clk, reset, check, descending, side, invert;
    reg [3:0] port, single_bank;
    reg [13:0] address;
    reg [10:0] walking;
    reg [4:0] beat;
    reg [2:0] slot, cut;
    reg [1:0] kind;
    reg [1027:0] observed, expected;
    wire [1027:0] drive;
    wire [15:0] opens;
    wire [3:0] bank;
    wire fault;
    raw_port dut(.*);
    integer p,k,s,d,n,b,i,label,rot,tag,v,seen,checks,flips;
    reg [15:0] enabled;
    task pulse;
        begin #1; clk=1; #1; clk=0; end
    endtask
    task clean;
        begin
            #1;
            if (drive!==expected) $fatal(1,"Drive mismatch at %d",checks);
            observed=expected;
            pulse();
            if (fault!==0) $fatal(1,"False alarm at %d",checks);
            checks=checks+1;
        end
    endtask
    initial begin
        clk=0; check=0; reset=1; cut=0; side=0; port=0;
        address=0; slot=0; beat=0; kind=0; single_bank=0; walking=0;
        observed=0; invert=0; descending=0; checks=0; flips=0;
        pulse(); check=1; reset=0;
        for (k=0;k<8;k=k+1) for (s=0;s<2;s=s+1)
            for (p=0;p<16;p=p+1) for (d=0;d<2;d=d+1) begin
                port=p; cut=k; side=s; descending=d; kind=2;
                enabled=0; seen=0;
                for (b=0;b<16;b=b+1) begin
                    label=(p^b) + 16*(p^b^(b>>1)^((b&1)*8));
                    enabled[b]=((label>>k)&1)==s;
                end
                for (n=0;n<8;n=n+1) begin
                    slot=n; beat=(checks%32);
                    address=(checks*7919)%11648; invert=(checks%3)==0;
                    #1;
                    rot=((bank+16*bank)>>((k%4)+1))&7;
                    if (opens!==enabled || enabled[bank]!==1 || rot!==(d?7-n:n))
                        $fatal(1,"Bank selector %d/%d/%d/%d/%d",p,k,s,d,n);
                    seen=seen|(1<<bank);
                    tag=((p*16384+address)*16+bank)*32+beat;
                    for (i=0;i<1028;i=i+1) expected[i]=tag[i%32]^invert;
                    clean();
                end
                if (seen!==enabled) $fatal(1,"Missed bank");
            end
        for (v=0;v<256;v=v+1) begin
            kind=v%2; invert=v[1]; address={10'h20,v[2],2'b11,v[3]};
            port=v[7:4]; slot=v[4:2]; beat=v[6:2]; #1;
            for (i=0;i<1028;i=i+1)
                expected[i]=invert^(kind==1 &&
                    ((port+address+(address>>3)+bank+beat+i)%2==1));
            clean();
        end
        kind=3;
        for (i=0;i<1028;i=i+1) begin
            walking=i; single_bank=i%16; invert=0;
            expected=0; expected[i]=1;
            clean();
            if (opens!==(1<<single_bank) || bank!==single_bank) $fatal(1,"Walk enable");
            invert=1; expected=~expected; clean();
            observed[i]=~expected[i]; check=0; pulse();
            check=1; pulse();
            if (fault!==0) $fatal(1,"Alarm latency");
            observed=expected; pulse();
            if (fault!==1) $fatal(1,"Missed wire %d",i);
            pulse();
            if (fault!==1) $fatal(1,"Alarm not sticky");
            reset=1; pulse(); reset=0; flips=flips+1;
        end
        if (fault!==0 || checks!=6408 || flips!=1028) $fatal(1,"Port counters");
        $display("clean beats=%d detected single wires=%d",checks,flips);
        $finish;
    end
endmodule
`default_nettype wire
