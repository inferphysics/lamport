// Local raw checker at both rates. Validate a full page and both
// phases at every wire, including the first and last pairs.
module check_pairs;
    localparam W=1036;
    reg clk=0, half=0, next_pair=0;
    reg clear=1, write_test=0, read_test=0;
    reg [1:0] pattern=0;
    reg [2:0] plane=0;
    reg inverse=0;
    reg [10:0] row=0, walking=0;
    reg [4:0] pair_id=0;
    reg [3:0] beat_pair=0;
    reg [W-1:0] sense=0;
    wire [W-1:0] drive;
    reg [W-1:0] words [0:31];
    wire [1:0] bad;
    integer n,b,j,k,trials=0;
    paired_port #(.PORT(13)) io(.*);

    task edge_at(input reg early);
        begin
            next_pair=early;
            #499;clk=1;half=early;
            #499;clk=0;half=0;
            #2;
        end
    endtask

    task clear_all;
        begin
            read_test=0;write_test=0;clear=1;
            repeat(3) begin edge_at(1);edge_at(0);end
            clear=0;
            if(bad!==0) $fatal(1,"alarm could not be cleared");
        end
    endtask

    task send_page;
        reg [31:0] tag;
        begin
            write_test=1;
            for(b=0;b<32;b=b+1) begin
                words[b]=0;
                for(j=0;j<16;j=j+1) begin
                    tag={4'd13,plane,row,pair_id,b[4:0],j[3:0]};
                    words[b][64*j+:64]={~tag,tag};
                end
                words[b][1035:1024]={row[1:0],pair_id,b[4:0]};
                if(pattern!=1) begin
                    for(j=0;j<W;j=j+1)
                        case(pattern)
                            0: words[b][j]=walking[0] && (row[0]^b[0]^(j<1024?j[5]:j[0]));
                            2: words[b][j]=(((13*2048+j)>>(b/2)) & 1)!=0 ? ~b[0] : b[0];
                            3: words[b][j]=(j[10:0]==walking);
                            default: words[b][j]=0;
                        endcase
                end
                if(inverse) words[b]=~words[b];
                beat_pair=b[0]?~b[4:1]:b[4:1];
                edge_at(!b[0]);
                if(drive!==words[b]) $fatal(1,"write mismatch pattern %d beat %d",pattern,b);
            end
            write_test=0;
        end
    endtask

    task check_page(input integer beat, input integer bit_id);
        integer t;
        reg [1:0] alarm;
        begin
            for(t=0;t<40;t=t+1) begin
                sense=t<32?words[t]:{W{1'bx}};
                if(t==beat) sense[bit_id]=~sense[bit_id];
                read_test=(t>=4 && t<36);
                beat_pair=t[4:1]-4'd2;
                edge_at(!t[0]);
                alarm=beat<0?0:2'd1<<beat[0];
                if(beat<0 || t<2*(beat/2)+6) alarm=0;
                if(bad!==alarm) $fatal(1,"bad return beat %d bit %d time %d",beat,bit_id,t);
            end
            trials=trials+1;
            clear_all();
        end
    endtask

    initial begin
        clear_all();
        for(n=0;n<16;n=n+1) begin
            pattern=n[1:0]; inverse=n[2];
            walking=n[3]?1035:0; row=n[2]?1455:128;
            plane=n[2:0]&3; pair_id=n[3]?31:0;
            send_page();
            check_page(-1,0);
            for(k=0;k<32;k=k+1) check_page(k,(n*32+k)%W);
        end
        for(j=0;j<W;j=j+1) begin
            check_page(0,j);
            check_page(31,j);
        end
        $display("verified %0d returns, %0d clean, both phases and all wires",trials,16);
        $finish;
    end
endmodule
