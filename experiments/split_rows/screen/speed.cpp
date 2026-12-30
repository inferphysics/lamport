// Run the normal control and ECC paths with back-to-back reads and writes.
// The store and supervisor are behavioral. Simulate the ports separately at identical times.
#include "Vmemory_io.h"
#include "Vobserve.h"
#include "Vquadrant_test.h"
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
using U = uint32_t;
using D = uint64_t;
using Payload = std::array<U, 32>;

struct Word {
    Payload data{};
    unsigned check = 0;
};

constexpr U ports = 16, width = 1036, wires = ports * width, beats = 512;
using Burst = std::array<Word, beats>;
static std::array<Burst, ports> expected;
static Vquadrant_test q;
static Vmemory_io io;
static Vobserve obs;

static void tick(bool clear, U rx, U correct, U poison) {
    obs.clear = clear;
    obs.receive_data = rx;
    obs.corrected = correct;
    obs.poison = poison;
    obs.clk = 0;
    obs.eval();
    obs.clk = 1;
    obs.eval();
}

// Port, clock, plane, and injection pass. Pass zero uses the clean path.
static U port_index, tick_index, plane, trial_no;

static void require(bool ok, int line) {
    if (!ok) {
        std::fprintf(stderr, "assert at line %d (plane %u port %u tick %u pass %u)\n", line, plane,
                     port_index, tick_index, trial_no);
        std::abort();
    }
}

#define CHECK(x) require((x), __LINE__)

static void qualify() {
    // A one-cycle alarm on any beat is still visible at the end of a burst.
    for (U flag = 0; flag < 2; flag++)
        for (U port = 0; port < 4; port++)
            for (U n = 0; n < beats; n++) {
                tick(true, 0, 0, 0);
                for (U k = 0; k < beats + 48; k++) {
                    U value = (k == n + 23 ? 1U << port : 0U);
                    tick(false, k < beats ? 15 : 0, flag ? value : 0, flag ? 0 : value);
                    CHECK(!obs.fault && obs.complete == (k >= beats + 22));
                }
                CHECK(obs.repaired == (flag ? 1U << port : 0));
                CHECK(obs.rejected == (!flag ? 1U << port : 0));
            }
    for (U glitch = 0; glitch < 6; glitch++) {
        tick(true, 0, 0, 0);
        for (U k = 0; k < beats + 48; k++) {
            U mask = k < beats ? 15 : 0;
            if (k == 223 && glitch < 4)
                mask ^= 1U << glitch;
            if (k == beats - 1 && glitch == 4)
                mask = 0;
            if (k == beats && glitch == 5)
                mask = 15;
            tick(false, mask, 0, 0);
        }
        CHECK(obs.fault);
    }
}

static bool get(const Word &w, U j) {
    return (j < 1024 ? (w.data[j / 32] >> (j % 32)) : (w.check >> (j - 1024))) & 1;
}

static void flip(Word &w, U j) {
    if (j < 1024)
        w.data[j / 32] ^= 1U << (j % 32);
    else
        w.check ^= 1U << (j - 1024);
}

static constexpr U rows[6] = {0, 1, 487, 488, 919, 920};

static U page(U n) {
    return ((((3 * 16 + port_index) * 8 + plane) * 1024 + rows[plane]) * 32 + 16 * (plane % 2) + n);
}

// Independently derive the expected checks from the published column rules.
static U check_bits(const Payload &data, U addr, U beat) {
    constexpr U b[] = {6, 1, 4, 7, 16};
    constexpr U a[] = {8, 17, 25, 26, 15, 24, 2,  10, 11, 19, 20, 28, 29,
                       0, 9,  18, 27, 5,  13, 14, 22, 23, 3,  12, 21};
    auto tag = [](U n) { return (1U << (n % 3)) ^ (8U << (n / 3 % 3)) ^ (64U << (n / 9)); };
    U res = 0;
    for (U j = 0; j < 5; j++)
        if ((beat >> j) & 1)
            res ^= tag(b[j]);
    U start = 0;
    for (U n : {4, 2, 7, 4, 5, 3}) {
        for (U j = 0; j < n; j++, addr >>= 1)
            if (addr & 1)
                res ^= tag(a[start + (j + beat % 8) % n]);
        start += n;
    }
    for (U j = 0; j < 1024; j++)
        if ((data[j / 32] >> (j % 32)) & 1)
            res ^= j ? (2048 + 1024 * __builtin_parity(j) + j) : 7;
    return res;
}

// Every possible simultaneous transition on two wires has a launch slot.
// Use only the 511 within-burst boundaries. No boundary crosses a new open.
struct Layout {
    D maps[4][8]{};
};

static std::vector<Layout> bus(wires);

static void coverage() {
    for (U w = 0; w < wires; w++) {
        auto &b = expected[w / width];
        Layout mask;
        for (U n = 1; n < beats; n++) {
            unsigned u = 2 * get(b[n - 1], w % width) + get(b[n], w % width);
            mask.maps[u][n / 64] |= D(1) << (n % 64);
        }
        bus[w] = mask;
    }
    D pairs = 0;
    for (U a = 1; a < wires; a++)
        for (U b = 0; b < a; b++) {
            for (U v = 0; v < 4; v++)
                for (U z = 0; z < 4; z++) {
                    U k = 0;
                    while (k < 8 && !(bus[a].maps[v][k] & bus[b].maps[z][k]))
                        ++k;
                    if (k == 8)
                        std::fprintf(stderr, "miss %u %u transitions %u %u\n", a, b, v, z);
                    CHECK(k < 8);
                }
            ++pairs;
        }
    CHECK(pairs == 137373600ULL);
    std::printf("plane %u pairs %llu simultaneous combinations %llu\n", plane,
                (unsigned long long)pairs, (unsigned long long)(16 * pairs));
    std::fflush(stdout);
}

static constexpr U read_time = 820, data = 100, last = read_time + data + beats + 80;
static constexpr U none = width;
static std::array<std::array<U, beats>, 5> faults;

// Schedule one held bit per beat at most. Test both edge directions on every
// wire. Each substitution is the value on the preceding beat of that wire.
static void inject() {
    for (auto &a : faults)
        a.fill(none);
    for (U j = 0; j < width; j++)
        for (U edge : {0U, 1U}) {
            auto &b = expected[port_index];
            bool placed = false;
            for (U trial = 0; trial < 5 && !placed; trial++)
                for (U n = 1; n < beats; n++)
                    if (faults[trial][n] == none && get(b[n - 1], j) == edge &&
                        get(b[n], j) != edge) {
                        faults[trial][n] = j;
                        placed = true;
                        break;
                    }
            CHECK(placed);
        }
}

static D command(U at, U op, U n, bool stop = false) {
    return (D(stop) << 63) | (D(at) << 45) | (D(65535) << 27) | (D(n) << 22) |
           (D(n + 16 * (plane % 2)) << 17) | (D(rows[plane]) << 6) | (plane << 3) | op;
}

static D total, runs, corrections, written, checked;

static void round_trip() {
    std::vector<D> rom;
    for (U u : {0U, read_time}) {
        rom.push_back(command(u, 1, 0));
        for (U n = 0; n < 16; n++)
            rom.push_back(command(u + data + n * 32, u ? 2 : 4, n, u && n == 15));
    }
    // Reader returns the received pages to a comparison loop. Capture happens
    // in the test bench. In hardware a separate consumer drains the queue.
    U rp = rom.size();
    for (U n = 0; n < 16; n++) {
        U stamp = read_time + data + 65 + 32 * n;
        rom.push_back((D(n == 15) << 63) | (D(stamp) << 45) | (D(32) << 32) | (D(n) << 20) |
                      (D(16) << 9) | (D(16) * n));
    }
    Burst ram{};
    U next[2] = {0, rp}, due[2] = {0, 0}, addr[2] = {0, 0};
    q.epoch_reset = 0;
    q.phase = 0;
    q.row_base = 0;
    q.writer_pc = 0;
    q.reader_pc = rp;
    // command tick 0 is returned 11 edges after prepare. 16 further edges
    // carry a command to the port. Present beats to page_key two edges early.
    U zero = 36 + 11 + 16;
    bool sticky = false;
    for (tick_index = 0; tick_index < zero + last; tick_index++) {
        // Clock the monitor from the previous outputs of both synchronous blocks.
        U active = 1U << (port_index % 4);
        tick(tick_index < 36, q.receive_data, io.corrected ? active : 0, io.poison ? active : 0);
        U report = tick_index - zero - read_time - data - 24;
        if (report < beats && trial_no && faults[(trial_no - 1) % 5][report] != none)
            sticky = true;
        CHECK(obs.repaired == (sticky ? active : 0) && !obs.rejected && !obs.fault);
        CHECK(obs.complete == (tick_index >= zero + read_time + data + beats + 23));
        q.reset = tick_index < 2;
        q.load = tick_index >= 2 && tick_index < 34;
        q.entry = 7 * 2048 + 16384; // disabled, even parity
        q.lock = tick_index == 34;
        q.prepare = tick_index == 36;
        q.start = tick_index == 45;
        q.writer_word = tick_index == due[0] ? rom[addr[0]] : 0;
        q.reader_word = tick_index == due[1] ? rom[addr[1]] : 0;
        q.clk = 0;
        q.eval();
        if (tick_index >= 2)
            for (U x : {0U, 1U})
                if (x ? q.rd_req : q.wr_req) {
                    CHECK(tick_index >= due[x]);
                    addr[x] = x ? q.ra : q.wa;
                    CHECK(addr[x] == next[x]++);
                    CHECK(addr[x] < (x ? rom.size() : rp));
                    due[x] = tick_index + 7;
                }
        if (tick_index >= 18 && tick_index < 34)
            CHECK(q.readback == q.entry);
        q.clk = 1;
        q.eval();
        if (tick_index >= 2)
            CHECK(!q.error && !q.fault && !q.collision && !q.replaced);
        if (tick_index >= 35)
            CHECK(q.locked);
        // Unsigned offsets before a window wrap above its upper bound.
        U rel = tick_index - zero, w = rel - data, r = rel - (read_time + data);
        CHECK(q.send_data == (w < beats ? 15 : 0));
        CHECK(q.receive_data == (r < beats ? 15 : 0));
        CHECK(q.activate == ((rel == 0 || rel == read_time) ? 15 : 0));
        CHECK(!q.refresh);
        if (w < beats || r < beats) {
            U n = w < beats ? w : r;
            CHECK(q.bank == n / 32 + 16 * (plane % 2) + 32 * (n % 32 / 16) && q.column == n % 16);
            CHECK(q.intended == rows[plane] && q.line == rows[plane] && q.tier == plane &&
                  q.slot == n / 32);
        }
        // Input enters the encoder 8 clocks before launch. A read passes
        // 16 transport stages before the decoder. Shift one bit on the
        // write or return path when requested. Do not change the address.
        U enc = w + 8, dec = r - 16, key = (enc + 2 < beats ? enc + 2 : dec + 2);
        io.page = key < beats ? page(key / 32) : 0;
        io.beat = key % 32;
        io.read = dec < beats;
        Word input;
        if (enc < beats)
            input = expected[port_index][enc];
        if (dec < beats) {
            input = ram[dec];
            if (trial_no > 5) {
                U f = faults[trial_no - 6][dec];
                if (f != none) {
                    CHECK(dec > 0 && get(ram[dec - 1], f) != get(input, f));
                    flip(input, f);
                }
            }
        }
        io.check_in = io.read ? input.check : 0;
        for (U j = 0; j < 32; j++)
            io.payload[j] = input.data[j];
        io.clk = 0;
        io.eval();
        io.clk = 1;
        io.eval();
        U out = enc - 7, ret = dec - 7;
        if (out < beats || ret < beats) {
            bool write = out < beats;
            U n = write ? out : ret;
            const auto &good = expected[port_index][n];
            for (U j = 0; j < 32; j++)
                CHECK(io.data_out[j] == good.data[j]);
            CHECK(io.check_out == good.check);
            U bad = !trial_no ? none : faults[(trial_no - 1) % 5][n];
            CHECK(!io.poison && io.corrected == (!write && bad != none));
            if (write) {
                for (U j = 0; j < 32; j++)
                    ram[n].data[j] = io.data_out[j];
                ram[n].check = io.check_out;
                if (trial_no > 0 && trial_no <= 5 && bad != none) {
                    CHECK(n > 0 && get(expected[port_index][n - 1], bad) != get(ram[n], bad));
                    flip(ram[n], bad);
                }
                ++written;
            } else {
                corrections += io.corrected;
                ++checked;
            }
        }
        if (rel < last) {
            bool read_slot = r >= 65 && r < 65 + 512 && (r - 65) % 32 == 0;
            CHECK((q.delivered >> 39) == read_slot);
            if (read_slot) {
                U packet = (r - 65) / 32;
                CHECK(((q.delivered >> 30) & 511) == packet * 16);
                CHECK(((q.delivered >> 23) & 127) == 16);
                CHECK(((q.delivered >> 7) & 4095) == packet);
                CHECK((q.delivered & 127) == 32);
            }
        }
        total++;
    }
    CHECK(next[0] == rp && next[1] == rom.size() && q.finished);
    CHECK(obs.complete && bool(obs.repaired) == (trial_no != 0));
    ++runs;
}

int main() {
    qualify();
    std::mt19937 g(3417);
    for (auto &burst : expected)
        for (auto &word : burst)
            for (auto &u : word.data)
                u = g();
    for (plane = 0; plane < 6; plane++) {
        for (port_index = 0; port_index < ports; port_index++) {
            for (U n = 0; n < beats; n++) {
                auto &x = expected[port_index][n];
                x.check = check_bits(x.data, page(n / 32), n % 32);
            }
            inject();
            for (trial_no = 0; trial_no <= 10; trial_no++)
                round_trip();
        }
        coverage();
    }
    CHECK(runs == 6 * ports * 11 && written == runs * beats && checked == written);
    CHECK(corrections == 6 * wires * 4);
    q.final();
    io.final();
    obs.final();
    std::printf("PASS %llu clocks, %llu runs, %llu writes, %llu reads, %llu corrections\n",
                (unsigned long long)total, (unsigned long long)runs, (unsigned long long)written,
                (unsigned long long)checked, (unsigned long long)corrections);
}
