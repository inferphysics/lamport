// Compare the generated patterns against an independent bit-level reference.
// A full tagged page and two walking backgrounds are checked on every port.
module tb;
  reg clk=0, clear=1, write_test=0, read_test=0;
  reg [1:0] pattern;
  reg [2:0] plane;
  reg inverse;
  reg [10:0] row;
  reg [4:0] pair_id, beat;
  reg [10:0] walking;
  reg [1035:0] fifo_out;
  wire [15:0] bad;
  wire [1035:0] data [0:15];
  reg [1035:0] reference [0:15];
  reg [1035:0] observed [0:15];
  reg [15:0] code [0:16575];
  integer p, i, j, n, k, cases=0, injections=0;
  reg [31:0] address_id;
  genvar lane;
  generate
    for (lane=0;lane<16;lane=lane+1) begin
      memory_lane #(.PORT(lane)) partial(.clk(clk),.clear(clear),.write_test(write_test),
        .read_test(read_test),.pattern(pattern),.inverse(inverse),.row(row),.pair_id(pair_id),
        .plane(plane),.beat(beat),.walking(walking),.fifo_out(fifo_out),
        .memory_in(observed[lane]),.bus_out(data[lane]),.bad(bad[lane]));
    end
  endgenerate
  task step;
    begin #1;clk=1;#1;clk=0;end
  endtask
  task do_clear;
    begin clear=1;read_test=0;write_test=0;step;step;clear=0;
      if(bad!==0) $fatal(1,"clear");end
  endtask
  task confirm;
    begin
      write_test=1; read_test=1;
      #1;
      for(p=0;p<16;p=p+1) begin
        if(pattern==0) begin
          reference[p]=0;
          if(walking[0]) for(j=0;j<1036;j=j+1) begin
            // The low data mat bit is bit 5. Each check tap
            // selects group 64 on a successive mat.
            reference[p][j]=(j<1024 ? j[5] : j[0]) ^ i[0] ^ row[0];
          end
        end
        if(pattern==1) begin
          reference[p][1035:1024]={row[1:0],pair_id,beat};
          for(j=0;j<16;j=j+1) begin
            address_id=((((p*8+plane)*2048+row)*32+pair_id)*32+beat)*16+j;
            reference[p][64*j +:32]=address_id;
            reference[p][64*j+32 +:32]=~address_id;
          end
        end
        if(pattern==2) begin
          for(j=0;j<1036;j=j+1) begin
            reference[p][j]=(((p*2048+j)>>(beat/2))&1)^(beat%2);
          end
        end
        if(pattern==3) begin reference[p]=0;reference[p][walking]=1;end
        if(inverse)reference[p]=~reference[p];
        if(data[p]!==reference[p])$fatal(1,"data mismatch in pattern %d, port %d",pattern,p);
        observed[p]=reference[p];
      end
      step;
      if(bad!==0)$fatal(1,"unexpected failure");
      cases=cases+16;
    end
  endtask
  initial begin
    fifo_out={12'h1cd,{32{32'h29a73f0d}}};
    row=0; pair_id=0; plane=0; beat=0; pattern=0; inverse=0; walking=0;
    for(p=0;p<16;p=p+1)observed[p]=0;
    do_clear;
    for(p=0;p<16;p=p+1)if(data[p]!==fifo_out)$fatal(1,"passthrough");
    for(k=0;k<2;k=k+1)begin
      inverse=k;pattern=0;
      walking=0;confirm;
      walking=1;
      for(i=0;i<32;i=i+1) for(n=0;n<2;n=n+1) begin
        beat=i;row=1454+n;confirm;
      end
      pattern=1;
      for(n=0;n<4;n=n+1) begin
        plane=n;
        for(i=0;i<32;i=i+1)begin
          beat=i;pair_id=31-i;
          row=(i==31)?1455:46*i;confirm;
          row=712+i;confirm;
        end
      end
      pattern=2;
      for(i=0;i<32;i=i+1)begin
        beat=i;confirm;
        for(p=0;p<16;p=p+1) begin
          for(j=0;j<1036;j=j+1) begin
            if(k==0 && i%2==0) code[1036*p+j][i/2]=data[p][j];
            // Every even-to-odd edge is a logical transition.
            // Repeating with inverse set sends the opposite edge.
            if((code[1036*p+j][i/2] ^ k[0] ^ i[0])!==data[p][j])
              $fatal(1,"signature polarity");
          end
        end
      end
      pattern=3;
      for(i=0;i<1036;i=i+1)begin walking=i;confirm;end
    end
    for(i=0;i<16576;i=i+1)
      if(code[i]!==((i/1036)*2048+i%1036))$fatal(1,"signature identity");
    write_test=0;read_test=0;step;
    if(bad!==0)$fatal(1,"drain of good reads");
    for(i=0;i<1036;i=i+1) begin
      do_clear;
      pattern=0;inverse=0;walking=0;read_test=1;
      for(p=0;p<16;p=p+1)begin
        observed[p]=0;
        if(((p+i)%3)!=0)begin observed[p][i]=1;injections=injections+1;end
      end
      step; read_test=0;step;step;
      for(p=0;p<16;p=p+1)if(bad[p]!==(((p+i)%3)!=0))$fatal(1,"partial error mask");
      do_clear;
      read_test=1;
      for(p=0;p<16;p=p+1)begin observed[p]=0;observed[p][i]=1;end
      step;read_test=0;step;step;
      if(bad!==16'hffff)$fatal(1,"missed injected bit");
      injections=injections+16;
    end
    do_clear;
    if(cases!=44448 || injections!=27626)$fatal(1,"short comparator test");
    $display("PASS vectors=%0d comparator errors injected=%0d",cases,injections);$finish;
  end
endmodule
