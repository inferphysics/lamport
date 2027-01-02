// Reference walks physical wires in order, inserting a check at each
// quarter boundary. The DUT instead rotates data within groups of four.
module exercise;
    reg clk, reset, valid;
    reg [1023:0] tx, rx;
    reg [3:0] check;
    wire [3:0] written, syndrome;
    wire fault;

    stripe_port dut(clk, reset, tx, written, valid, rx, check, syndrome, fault);

    function automatic [3:0] encode(input [1023:0] data);
        integer k, w;
        begin
            encode = 0;
            w = 0;
            for (k = 0; k < 1024; k = k+1) begin
                if ((w % 257) == 256)
                    w = w+1;
                encode[w % 4] = encode[w % 4] ^ data[k];
                w = w+1;
            end
        end
    endfunction

    reg [3:0] expect_write, expect_read, old_result;
    reg expect_fault;
    integer ticks, i, j, p, b;
    reg [31:0] seed;
    task step;
        begin
            #2 clk = 1;
            #1;
            if (reset) begin
                expect_fault = 0;
                expect_read = 0;
            end else
                expect_fault = expect_fault | (|old_result);
            if (ticks > 0 && written !== expect_write)
                $fatal(1, "wrong parity on edge %0d", ticks);
            if (syndrome !== expect_read || fault !== expect_fault)
                $fatal(1, "wrong receive result on edge %0d", ticks);
            old_result = expect_read;
            expect_read = (valid && !reset) ? encode(rx) ^ check : 0;
            expect_write = encode(tx);
            ticks = ticks+1;
            #1 clk = 0;
        end
    endtask

    initial begin
        clk = 0; ticks = 0;
        tx = 0; rx = 0; check = 0;
        valid = 0; reset = 1; step();
        reset = 0; valid = 1; step();
        // Exercise every input bit, both data directions, including
        // different simultaneous input values. Change all bits between
        // some adjacent reads, check 64 transitions without a bubble.
        for (i = 0; i < 1024; i = i+1) begin
            tx = 1024'b1 << (1023-i);
            rx = 1024'b1 << i;
            check = 0;
            step();
        end
        tx = 0; rx = 0;
        for (i = 0; i < 4; i = i+1) begin
            check = 1 << i;
            step();
        end
        reset = 1; step();
        reset = 0;
        seed = 314159;
        for (i = 0; i < 256; i = i+1) begin
            for (j = 0; j < 32; j = j+1) begin
                rx[32*j+:32] = $random(seed);
                tx[32*j+:32] = $random(seed);
            end
            check = encode(rx);
            valid = (i < 64) || (i % 7 != 0);
            if (!valid) check = ~check;
            step();
            if (fault !== 0) $fatal(1, "spurious fault");
        end
        // Check every possible single-wire error individually after reset.
        for (p = 0; p < 1028; p = p+1) begin
            reset = 1; valid = 0; step();
            reset = 0; valid = 1;
            rx = 0; check = 0;
            b = p - p/257;
            if (p % 257 == 256)
                check[p/257] = 1;
            else
                rx[b] = 1;
            step();
            valid = 0; step();
            if (syndrome !== (1 << (p%4))) $fatal(1, "missed wire %0d", p);
            step();
            if (fault !== 1) $fatal(1, "missed sticky fault");
        end
        reset = 1; step(); reset = 0; step(); step();
        $display("OK: %0d clocks, all 1028 wires, isolated faults and both directions", ticks);
        $finish;
    end
endmodule
