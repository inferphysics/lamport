// Transaction checks only, no analog timing model. Use Icarus with -g2012.
module edge_test;
    reg clk, reset, side;
    reg [2:0] cmd, plane;
    reg [3:0] mask, index_in_layer;
    reg [4:0] bank_pair;
    reg [10:0] row;
    wire fault;
    wire [3:0] activate, restore, read_en, write_en;
    wire [3:0] select_plane;
    wire [1:0] phase;
    wire [9:0] wordline;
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
            if (fault !== 0 || select_plane !== 0) $fatal(1,"reset failed");
            reset=0;
        end
    endtask
    task verify(input integer stripe, input integer op, input integer enabled);
        integer g, r, half, code;
        begin
            g = stripe / 16;
            r = g / 8;
            half = (g % 8) / 4;
            code = 4*(stripe%16) + 2*half + r/728;
            cmd=op; mask=enabled;
            tick;
            if (fault !== 0 || select_plane !== (4'd1 << (g%4)) || phase !== code%4 ||
                wordline !== r%728 || odd_mat !== code ||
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
            if (fault !== 1 || select_plane !== 0 || {activate,restore,read_en,write_en} !== 16'b0)
                $fatal(1,"accepted illegal operation %0d",cmd);
            cmd=1; mask=15; side=0; row=0; bank_pair=0; plane=0;
            tick;
            if (fault !== 1 || select_plane !== 0 || {activate,restore,read_en,write_en} !== 16'b0)
                $fatal(1,"lost sticky failure");
            failures=failures+1;
            restart;
        end
    endtask
    initial begin
        clk=0; count=0; failures=0;
        restart;
        // Invert the physical row traversal to compare against a stripe oracle.
        for (group_id=0; group_id<11648; group_id=group_id+1) begin
            row=group_id/8;
            plane=group_id%4;
            bank_pair=16*((group_id/4)%2);
            verify(16*group_id,1,15);
            for (slot=0;slot<16;slot=slot+1) begin
                bank_pair[3:0]=slot;
                m=1+((group_id+slot)%15);
                verify(16*group_id+slot,2,16-m);
                verify(16*group_id+slot,3,m);
            end
            verify(16*group_id+15,4,15);
        end
        cmd=0; tick;
        if (fault !== 0 || select_plane !== 0 || {activate,restore,read_en,write_en} !== 16'b0)
            $fatal(1,"select while idle");
        side=1;
        for (layer=0;layer<80;layer=layer+1) begin
            if (layer>0) begin
                cmd=5; tick;
                if (fault !== 0 || select_plane !== 0) $fatal(1,"lost layer %0d",layer);
            end
            for (k=0;k<9;k=k+1) begin
                index_in_layer=k;
                addr=175536 + 9*layer+k;
                verify(addr,1,15);
                verify(addr,2,15);
                if (k!=0) verify(addr,3,15);
                // Close via the ordinary address. Then cross in the
                // reverse direction. Both keys must refer to one group.
                side=0;
                row=addr/128;
                plane=(addr/16)%4;
                bank_pair=16*((addr/64)%2)+addr%16;
                verify(addr,4,15);
                verify(addr,1,15);
                side=1;
                verify(addr,2,15);
                verify(addr,4,15);
            end
        end
        cmd=5; reject;  // layer 80
        for (k=9;k<16;k=k+1) begin
            side=1; index_in_layer=k; mask=15; cmd=1; reject;
        end
        side=1; verify(175536,1,15); side=0; cmd=2; reject;
        verify(0,1,15); side=1; cmd=3; reject;
        // The invalid high plane bit must never alias an open legal key.
        plane=4; mask=15; cmd=1; reject;
        verify(0,1,15); plane=4; cmd=2; reject;
        verify(0,1,15); plane=4; cmd=3; reject;
        verify(0,1,15); plane=4; cmd=4; reject;
        row=1456; mask=15; cmd=1; reject;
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
