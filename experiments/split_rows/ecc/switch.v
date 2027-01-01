`timescale 1ps/1ps
// High toggle trace. Reads of random protected data are interleaved
// with writes, clean reads and individual bit failures. Force checks
// and data to change every cycle during the final 64 transfers.
module toggle;
    reg clk=0, read;
    reg [1023:0] data;
    reg [11:0] chk;
    reg [29:0] location;
    wire [1023:0] out;
    wire [11:0] parity;
    wire corrected, poison;
    protect uut(.clk(clk),.read(read),.location(location),.payload(data),.check_in(chk),
                .data_out(out),.check_out(parity),.corrected(corrected),.poison(poison));
    integer seed=2971;
    integer t, i;
    reg [1035:0] word;
    function automatic [11:0] encode(input [1023:0] payload);
        integer j;
        begin
            encode=0;
            for (j=0; j<1024; j=j+1)
                if (payload[j]) begin
                    if ((j>=352 && j<=354) || ((j&543)==543 && j!=895))
                        encode = encode ^ {2'b01,j[9:5],j[4] ^ (^j[9:0]),j[3:0]};
                    else encode=encode^(j==0 ? 12'h007 : {1'b1,^j[9:0],j[9:0]});
                end
        end
    endfunction
    initial begin
        for(t=0; t<328; t=t+1) begin
            if (t==8) begin
                $dumpfile("switch.vcd");
                $dumpvars(0,uut);
            end
            if (t<264) begin
                for(i=0; i<32; i=i+1) word[i*32 +: 32]=$random(seed);
                word[1035:1024]=encode(word[1023:0]);
                location=$random(seed);
                for(i=0; i<30; i=i+1)
                    if (location[i]) word[1035:1024]=word[1035:1024] ^
                         ((1<<(i%3)) | (1<<(3+(i/3)%3)) | (1<<(6+i/9)));
                read=(t>=8 && (t%4)!=0);
                if ((t%4)==1) word[(t*23)%1036]=~word[(t*23)%1036];
                {chk,data}=word;
            end else begin
                read=~read;
                location=~location;
                {chk,data}=~{chk,data};
            end
            #500; clk=1;
            #500; clk=0;
        end
        $finish;
    end
endmodule

// Stress alternating selectors and page coordinates at one request per ns.
// The second half toggles every input every cycle.
module toggle_address;
    reg clk=0;
    reg [24:0] page;
    reg [4:0] beat;
    wire [29:0] location;
    page_key uut(.clk(clk),.page(page),.beat(beat),.location(location));
    integer seed=7309;
    integer t;
    initial begin
        for(t=0; t<328; t=t+1) begin
            if(t==8) begin
                $dumpfile("switch.vcd");
                $dumpvars(0,uut);
            end
            if(t<168) begin
                if(t%32==0) page=$random(seed);
                beat=t%32;
            end else begin
                page=~page;
                beat=~beat;
            end
            #500; clk=1;
            #500; clk=0;
        end
        $finish;
    end
endmodule
