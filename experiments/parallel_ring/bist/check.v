// Directed checks on the actual lane width and slot timing.
`default_nettype none
module check;
    reg clk = 0;
    reg reset;
    task cycle;
        begin #1 clk = 1; #1 clk = 0; #1; end
    endtask

    // A complete memory round trip, shortening only dimensions and
    // refresh counts. The 500 MHz slot retains all 100 ticks.
    wire [16:0] page;
    wire [15:0] offsets;
    wire [16:0] local_page = page + {15'b0, offsets[10+:2]};
    wire [1:0] rotation;
    wire [2:0] pattern;
    wire invert, write;
    wire [9:0] walk;
    wire [7:0] mask;
    wire issue, prepare, finish, refresh, done;
    wire [4:0] beat;
    wire [13:0] group_id;
    reg probe;
    ring_timer #(.PAGES(3), .BLOCK(8), .GROUPS(3)) t(
        clk, reset || probe, page, offsets, rotation, pattern, invert, write, walk,
        mask, issue, prepare, finish, refresh, done, beat, group_id
    );
    reg [1023:0] ram [0:383];
    wire [1023:0] word;
    wire [1:0] plane;
    wire valid, failed;
    integer slot, ticks, sweeps, refreshes, index;
    ring_lane tied(
        clk, reset || probe, 3'd5, page, offsets[10+:2], rotation, pattern, invert, write,
        walk, mask[5], prepare, finish, 1'b1, slot >= 50 && slot < 82,
        ram[index], plane, word, valid, failed, beat
    );
    task roundtrip;
        integer commands;
        begin
            reset = 1; probe = 0; cycle(); reset = 0;
            commands = 0; ticks = 0; sweeps = 0;
            while (commands < 704) begin
                for (slot = 0; slot < 100; slot = slot + 1) begin
                    index = (plane * 3 + local_page) * 32 + (slot - 50) % 32;
                    #1;
                    if (issue !== (slot == 0) || finish !== (slot == 99) ||
                        prepare !== (slot >= 48 && slot < 80) ||
                        valid !== (mask[5] && slot >= 50 && slot < 82) ||
                        $countones(mask) != 6 || failed !== 0 || refresh || done)
                        $fatal(1, "timing error at %d:%d", commands, slot);
                    if (valid) begin
                        if (write) ram[index] = word;
                        else if (ram[index] !== word) $fatal(1, "memory mismatch");
                    end
                    cycle(); ticks = ticks + 1;
                end
                commands = commands + 1;
                if (commands % 8 == 0 || commands == 704) begin
                    for (refreshes = 0; refreshes < 150; refreshes = refreshes + 1) begin
                        if (issue || finish || valid || prepare || done ||
                            refresh !== (refreshes % 50 == 0) ||
                            group_id !== refreshes / 50) $fatal(1, "refresh");
                        cycle(); ticks = ticks + 1;
                    end
                    sweeps = sweeps + 1;
                end
            end
            if (pattern !== 3 || mask !== 1 || !issue || failed || ticks != 83600)
                $fatal(1, "array/interface boundary");
            $display("%0d commands, %0d sweeps at full slot length", commands, sweeps);
        end
    endtask

    // Independent data source, including malformed responses.
    reg [2:0] port;
    reg [4:0] sample;
    reg [16:0] addr;
    reg [1:0] turn;
    reg [2:0] kind;
    reg pol, selected, launch, check_ack, ack, response;
    reg [9:0] line;
    reg [1023:0] input_data;
    wire [1023:0] data;
    wire [1:0] die;
    wire ready, bad;
    ring_lane lane(
        clk, reset, port, addr, 2'b0, turn, kind, pol, 1'b0, line,
        selected, launch, check_ack, ack, response, input_data,
        die, data, ready, bad, sample
    );
    reg [1023:0] ref_word;
    reg [31:0] label;
    integer p, j, k, m, faults, cases;
    task sample_lane;
        input integer corrupt;
        begin
            reset = 1; launch = 0; check_ack = 0; cycle();
            reset = 0;
            launch = 1; cycle();
            if (ready !== 0 || bad !== 0) $fatal(1, "early");
            launch = 0; cycle();
            if (ready !== selected || data !== ref_word || die !== ((port + turn) % 4))
                $fatal(1, "data mismatch in %d, port %d, line %d, beat %d", kind, port, line, sample);
            input_data = ref_word;
            if (corrupt >= 0) input_data[corrupt] = !input_data[corrupt];
            cycle(); check_ack = 1; cycle();
            if (bad !== (selected && (!ack || !response || corrupt >= 0)))
                $fatal(1, "flag at %d", corrupt);
            check_ack = 0; cycle();
            if (bad && selected) faults = faults + 1;
            else if (bad || (selected && (!ack || !response || corrupt >= 0)))
                $fatal(1, "failure did not stick");
            cases = cases + 1;
        end
    endtask
    initial begin
        roundtrip();
        probe = 1; selected = 1; ack = 1; response = 1; cases = 0; faults = 0;
        port = 0; addr = 0; turn = 0; sample = 0; line = 0;
        for (m = 0; m < 2; m = m + 1) begin
            pol = m;
            kind = 0; ref_word = {1024{pol}}; sample_lane(-1);
            kind = 1; ref_word = {512{!pol, pol}}; sample_lane(-1);
            kind = 3;
            for (k = 0; k < 1024; k = k + 1) begin
                line = k; ref_word = {1024{pol}}; ref_word[k] = !pol;
                sample_lane(-1);
            end
        end
        for (p = 0; p < 8; p = p + 1) begin
            port = p;
            for (j = 0; j < 32; j = j + 1) begin
                sample = j;
                turn = j % 4;
                pol = p % 2;
                addr = (p + j) % 3 == 0 ? 92927 : (p * 1024 + j);
                kind = 2;
                for (k = 0; k < 16; k = k + 1) begin
                    label = ((((addr * 8 + p) * 4 + (p + turn) % 4) * 32 + j) * 16 + k);
                    ref_word[64*k+:64] = pol ? {label, ~label} : {~label, label};
                end
                sample_lane(-1);
                kind = 4;
                for (k = 0; k < 1024; k = k + 1)
                    ref_word[k] = (((1024 * p + k) >> (j / 2)) & 1) ^ (j % 2 == 1) ^ pol;
                sample_lane(-1);
            end
        end
        for (k = 0; k < 1024; k = k + 1) sample_lane(k);
        ack = 0; sample_lane(-1);
        ack = 1; response = 0; sample_lane(-1);
        selected = 0; ack = 0; sample_lane(33);
        if (faults != 1026 || cases != 3591) $fatal(1, "counts");
        $display("%0d lane cases, %0d injected faults detected", cases, faults);
        $finish;
    end
endmodule
`default_nettype wire
