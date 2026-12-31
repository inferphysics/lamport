// Transaction checks only, no analog timing model. Use Icarus with -g2012.
module edge_test;
    reg clk, reset, side;
    reg [2:0] cmd, plane;
    reg [3:0] mask, index_in_layer;
    reg [4:0] bank_pair;
    reg [9:0] row;
    wire fault;
    wire [3:0] activate, restore, read_en, write_en;
    wire [2:0] plane_out;
    wire [1:0] phase;
    wire [8:0] wordline;
    wire [6:0] even_mat;
    wire [5:0] odd_mat;
    edge_issue dut(.*);

    integer count, failures, group_id, slot, layer, k, addr, m;
    task tick;
        begin #1 clk=1; #1 clk=0; end
    endtask
    task restart;
        begin
            reset=1; cmd=0; mask=0; plane=0; row=0; bank_pair=0;
            side=0; index_in_layer=0;
            tick;
            if (fault !== 0) $fatal(1,"reset failed");
            reset=0;
        end
    endtask
    task verify(input integer stripe, input integer op, input integer enabled);
        integer g, r, half, code;
        begin
            g = stripe / 16;
            r = g / 12;
            half = (g % 12) / 6;
            code = 4*(stripe%16) + 2*half + r/484;
            cmd=op; mask=enabled;
            tick;
            if (fault !== 0 || plane_out !== g%6 || phase !== code%4 ||
                wordline !== r%484 || odd_mat !== code ||
                even_mat !== ((code+63)%64)+1 ||
                activate !== (op==1 ? 15 : 0) || restore !== (op==4 ? 15 : 0) ||
                read_en !== (op==2 ? enabled : 0) || write_en !== (op==3 ? enabled : 0))
                $fatal(1,"bad operation %0d at stripe %0d",op,stripe);
            count=count+1;
        end
    endtask
    task reject;
        begin
            tick;
            if (fault !== 1 || {activate,restore,read_en,write_en} !== 16'b0)
                $fatal(1,"accepted illegal operation %0d",cmd);
            cmd=1; mask=15; side=0; row=0; bank_pair=0; plane=0;
            tick;
            if (fault !== 1 || {activate,restore,read_en,write_en} !== 16'b0)
                $fatal(1,"lost sticky failure");
            failures=failures+1;
            restart;
        end
    endtask
    initial begin
        clk=0; count=0; failures=0;
        restart;
        // Invert the physical row traversal to compare against a stripe oracle.
        for (group_id=0; group_id<11616; group_id=group_id+1) begin
            row=group_id/12;
            plane=group_id%6;
            bank_pair=16*((group_id/6)%2);
            verify(16*group_id,1,15);
            for (slot=0;slot<16;slot=slot+1) begin
                bank_pair[3:0]=slot;
                m=1+((group_id+slot)%15);
                verify(16*group_id+slot,2,16-m);
                verify(16*group_id+slot,3,m);
            end
            verify(16*group_id+15,4,15);
        end
        side=1;
        for (layer=0;layer<80;layer=layer+1) begin
            if (layer>0) begin
                cmd=5; tick;
                if (fault !== 0) $fatal(1,"lost layer %0d",layer);
            end
            for (k=0;k<11;k=k+1) begin
                index_in_layer=k;
                addr=175536 + 11*layer+k;
                verify(addr,1,15);
                verify(addr,2,15);
                if (k!=0) verify(addr,3,15);
                verify(addr,4,15);
            end
        end
        cmd=5; reject;  // layer 80
        side=1; index_in_layer=11; mask=15; cmd=1; reject;
        plane=6; mask=15; cmd=1; reject;
        row=968; mask=15; cmd=1; reject;
        mask=15; cmd=2; reject;
        mask=15; cmd=3; reject;
        mask=15; cmd=4; reject;
        cmd=7; reject;
        for (m=0;m<15;m=m+1) begin
            mask=m; cmd=1; reject;
            verify(0,1,15); mask=m; cmd=4; reject;
        end
        verify(0,1,15); row=1; cmd=3; reject;
        verify(0,1,15); bank_pair=16; cmd=2; reject;
        verify(0,1,15); plane=1; cmd=4; reject;
        verify(0,1,15); mask=0; cmd=2; reject;
        verify(0,1,15); cmd=1; reject;
        verify(0,1,15); cmd=5; reject;
        $display("PASS %0d legal commands, %0d invalid + latched cases",count,failures);
        $finish;
    end
endmodule
