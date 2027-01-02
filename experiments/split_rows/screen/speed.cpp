// Full-rate local payload check with the inference pipeline.
// For each repair target install a temporary entry. All ports issue the same template.
#include "Vmemory_io.h"
#include "Vobserve.h"
#include "Vquadrant_test.h"
#include "Vreturn_check.h"
#include "Vreturn_window.h"
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <set>
#include <vector>

using U = uint32_t;
using D = uint64_t;
using Payload = std::array<U, 32>;
struct Word {
    Payload data{};
    U check = 0;
};

constexpr U rows = 1456, live = 1382, groups = 4 * 2 * (live + 16), beats = 512, ports = 16;
constexpr U gap = 2048, release_tick = 36, zero = release_tick + 11 + 16;
constexpr U launch = 120, second = 800, arrival = second + launch, read_fifo = arrival + 65;
constexpr U capture = read_fifo + 16;
static Vquadrant_test q;
static Vmemory_io io;
static Vobserve obs;
static std::array<Vreturn_check, 8> cmp;
static U group_no, pass, port_index, cycle;
static void require(bool ok, int line) {
    if (!ok) {
        std::fprintf(stderr, "check failed at %d, group %u pass %u port %u tick %u\n",
                     line, group_no, pass, port_index, cycle);
        std::abort();
    }
}
#define CHECK(x) require((x), __LINE__)

static bool repair(U g) { return g / 8 >= live; }
static U source_row(U g) { return repair(g) ? g / 8 - live : g / 8; }
static U destination_row(U g) { return source_row(g) + (repair(g) ? 1440 : 0); }
static U config(U g, U slot) {
    U x = 16383;
    if (repair(g) && slot == source_row(g))
        x = (g / 2 % 4) * 4096 + (g % 2) * 2048 + source_row(g);
    return x | (__builtin_parity(x) << 14);
}
static U page(U p, U g, U n) {
    U row = source_row(g), plane = g / 2 % 4, half = g % 2;
    return ((((3 * 16 + p) * 4 + plane) * 2048 + row) * 32 + 16 * half + n);
}

static U tag(U i) {
    return (1U << (i % 3)) ^ (8U << (i / 3 % 3)) ^ (64U << (i / 9));
}

static U signature(U n) {
    if ((n>=352 && n<=354) || ((n&543)==543 && n!=895))
        return 1024 + (n ^ (16 * __builtin_parity(n)));
    return n ? 2048 + 1024 * __builtin_parity(n) + n : 7;
}

static U addr_bits(U addr, U beat) {
    constexpr U b[] = {6, 1, 4, 7, 16};
    constexpr U a[] = {8, 17, 25, 26, 15, 24, 2, 10, 11, 19, 20, 28, 29,
                       0, 9, 18, 27, 5, 13, 14, 22, 23, 3, 12, 21};
    U res = 0, start = 0;
    for (U j = 0; j < 5; j++)
        if ((beat >> j) & 1)
            res ^= tag(b[j]);
    for (U n : {4, 2, 7, 4, 5, 3}) {
        for (U j = 0; j < n; j++, addr >>= 1)
            if (addr & 1)
                res ^= tag(a[start + (j + beat % 8) % n]);
        start += n;
    }
    return res;
}

static U parity_bits(const Payload &data) {
    U v = 0;
    for (U j = 0; j < 1024; j++)
        if ((data[j >> 5] >> (j & 31)) & 1)
            v ^= signature(j);
    return v;
}
static void flip(Word &v, U addr) {
    if (addr < 1024)
        v.data[addr / 32] ^= U(1) << (addr % 32);
    else
        v.check ^= U(1) << (addr - 1024);
}
// Within a pass the 8,192 payloads at one group identify a port and a beat.
// Only A and its complement need to be stored. On the third pass
// exchange each adjacent pair of 64 KiB stripes in the source image.
// The injection harness and the circuit derive the control bits separately.
static Word pattern(U p, U round, U n) {
    Word w;
    w.data.fill(((n ^ p ^ (round == 1)) & 1) ? 0xaaaaaaaaU : 0x55555555U);
    // The sixteen adjustable positions carry seven counter bits, a repeated
    // page bit and seven fixed port bits. Beat parity also flips the base.
    // Change two data positions together on pass 2 to toggle the other checks.
    if (((n >> 5) ^ (round == 2)) & 1) {
        flip(w, 1);
        flip(w, 1017);
    }
    for (U j = 1; j < 8; ++j) {
        U b = j < 5 ? j : j + 1;
        if ((n >> b) & 1)
            flip(w, 128 * j + 1);
    }
    for (U j = 0; j < 7; ++j)
        if ((p >> (j % 4)) & 1)
            flip(w, 128 * j + 121);
    return w;
}
using Image = std::array<std::array<Word, beats>, ports>;
static std::array<Image, 4> templates;

// Two changes relative to the first value toggle disjoint check positions.
// The address term is the same in all four writes at each location.
static void tables() {
    CHECK((signature(1) ^ signature(1017)) == 0x7f8);
    for (U p = 0; p < ports; ++p) {
        for (U n = 0; n < beats; ++n) {
            for (U r = 0; r < 4; ++r) {
                Word &w = templates[r][p][n];
                w = pattern(p, r, n);
                w.check = parity_bits(w.data);
            }
            const auto &a = templates[0][p][n], &b = templates[1][p][n],
                       &c = templates[2][p][n], &back = templates[3][p][n];
            CHECK(a.data == back.data && a.check == back.check);
            for (U j = 0; j < 32; j++)
                CHECK(a.data[j] == ~b.data[j]);
            CHECK((a.check ^ b.check) == 0x807 && (b.check ^ c.check) == 0xfff);
        }
    }
    for (U p = 0; p < ports; p++)
        for (U n = 0; n < beats; n++) {
            CHECK(templates[2][p][n].data == templates[0][p][n ^ 32].data);
            CHECK(templates[1][p][n].data == templates[0][p][n ^ 1].data);
        }
    for (U r = 0; r < 4; ++r) {
        std::set<Payload> distinct;
        for (auto &port : templates[r])
            for (auto &w : port)
                CHECK(distinct.insert(w.data).second);
        CHECK(distinct.size() == 8192);
    }
}
static Word expected(U p, U addr, U round, U n) {
    Word w = templates[round][p][n];
    w.check ^= addr_bits(page(p, addr, n / 32), n % 32);
    return w;
}

// Descriptor bits [26:22] select the source stripe on writes and the
// queue slot on reads. Changing the source never changes the memory key.
static D cmd(U at, U op, U n, bool swapped, bool stop = false) {
    U slot = n ^ U(swapped && op == 4);
    return (D(stop) << 63) | (D(at) << 45) | (D(65535) << 27) | (D(slot) << 22)
           | (D(n) << 17) | op;
}
static std::vector<D> code(bool swapped) {
    std::vector<D> rom;
    for (U x : {0U, second}) {
        rom.push_back(cmd(x, 1, 0, swapped));
        for (U j = 0; j < 16; j++)
            rom.push_back(cmd(x + launch + j * 32, x ? 2 : 4, j, swapped, x && j == 15));
    }
    for (U n = 0; n < 16; n++)
        rom.push_back((D(n == 15) << 63) | (D(read_fifo + n * 32) << 45) | (D(32) << 32)
                      | (D(n) << 20) | (D(16) << 9) | (D(16) * n));
    return rom;
}
static const std::vector<D> normal = code(false), swapped = code(true);
static U due[2], source[2], next_addr[2];
static D ctrs = 0, launches = 0, returns = 0, completions = 0, trials = 0;
static void controller(bool guard = false, U row = 0, U period = gap) {
    const auto &rom = pass == 2 ? swapped : normal;
    q.reset = cycle < 2;
    q.load = cycle >= 2 && cycle < 34;
    q.entry = config(group_no, (cycle - 2) % 16);
    q.lock = cycle == 34;
    q.prepare = cycle == release_tick;
    q.start = cycle == release_tick + 9;
    q.epoch_reset = 0;
    q.phase = (group_no % 2) * 8 + group_no / 2 % 4;
    q.row_base = guard ? row : source_row(group_no);
    q.writer_pc = 0;
    q.reader_pc = 34;
    if (cycle == 0)
        for (U j : {0U, 1U}) {
            due[j] = 0;
            source[j] = 0;
            next_addr[j] = j * 34;
        }
    q.writer_word = cycle == due[0] ? rom[source[0]] : 0;
    q.reader_word = cycle == due[1] ? rom[source[1]] : 0;
    q.clk = 0;
    q.eval();
    if (cycle >= 2)
        for (U j : {0U, 1U})
            if (j ? q.rd_req : q.wr_req) {
                CHECK(cycle >= due[j]);
                source[j] = j ? q.ra : q.wa;
                CHECK(source[j] == next_addr[j]++);
                CHECK(source[j] < (j ? rom.size() : 34));
                due[j] = cycle + 7;
            }
    if (cycle >= 18 && cycle < 34)
        CHECK(q.readback == q.entry);
    q.clk = 1;
    q.eval();
    if (cycle >= 2)
        CHECK(q.error == (guard && cycle == zero - 15) && !q.fault && !q.collision);
    U at = cycle - zero + 13;
    bool command = at == 0 || at == second || (at - launch < beats && (at - launch)%32 == 0) ||
                   (at - arrival < beats && (at - arrival)%32 == 0);
    if (cycle >= 2)
        CHECK(q.replaced == (command && repair(group_no)));
    if (cycle >= 35)
        CHECK(q.locked);
    U rel = cycle - zero, w = rel - launch, r = rel - arrival;
    CHECK(!q.refresh);
    CHECK(q.activate == ((rel == 0 || rel == second) ? 15 : 0));
    CHECK(q.send_data == (w < beats ? 15 : 0));
    CHECK(q.receive_data == (r < beats ? 15 : 0));
    if (w < beats || r < beats) {
        U n = w < beats ? w : r;
        CHECK(q.bank == n / 32 + 16 * (group_no % 2) + 32 * (n % 32 / 16));
        CHECK(q.column == n % 16 && q.slot == ((n / 32) ^ U(w < beats && pass == 2)));
        CHECK(q.intended == source_row(group_no) && q.line == destination_row(group_no));
        CHECK(q.tier == group_no / 2 % 4);
        if (w < beats)
            ++launches;
        else
            ++returns;
    }
    U packet = rel - read_fifo;
    if (cycle >= 2) {
        bool get = packet < beats && packet % 32 == 0;
        CHECK((q.delivered >> 39) == get);
        if (get) {
            CHECK(((q.delivered >> 30) & 511) == packet / 2);
            CHECK(((q.delivered >> 23) & 127) == 16);
            CHECK(((q.delivered >> 7) & 4095) == packet / 32);
            CHECK((q.delivered & 127) == 32);
        }
    }
    if (!guard)
        ++ctrs;
    if (cycle == period - 1) {
        CHECK(next_addr[0] == 34 && next_addr[1] == rom.size() && q.finished);
        ++completions;
    }
}

static void guard() {
    U seen = 0;
    for (U row = live; row < rows; ++row)
        for (group_no = 0; group_no < 8; ++group_no) {
            for (cycle = 0; cycle <= zero - 15; ++cycle)
                controller(true, row);
            CHECK(q.error);
            ++seen;
        }
    std::printf("blocked %u direct requests to reserved rows\n", seen);
}

static void bulk() {
    std::set<U> seen;
    for (group_no = 0; group_no < groups; group_no++) {
        for (pass = 0; pass < 4; pass++) {
            for (cycle = 0; cycle < gap; cycle++)
                controller();
            if (pass == 0) {
                // Sample the actual final open group, including the redirected row.
                CHECK(q.line == destination_row(group_no) && q.tier == group_no / 2 % 4);
                CHECK(seen.insert(q.line * 8 + 2 * q.tier + ((q.bank >> 4) & 1)).second);
            }
        }
    }
    for (U v = 0; v < rows * 8; ++v)
        CHECK(seen.count(v) == (v / 8 < live || v / 8 >= 1440));
    CHECK(launches == D(groups) * 4 * beats && launches == returns);
    CHECK(completions == groups * 4);
    std::printf("PASS %llu control ticks, %llu trips, %llu full-width beats each way\n",
                (unsigned long long)ctrs, (unsigned long long)completions,
                (unsigned long long)launches);
}

// Retain the pseudo-random wire test with the four distinct source addresses.
static constexpr U width = 1036, wires = ports * width;
static Image random_image;
static U plane;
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

static void monitor_tests() {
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


// Every possible simultaneous transition on two wires has a launch slot.
// Use only the 511 within-burst boundaries. No boundary crosses a new open.
struct Layout {
    D maps[4][8]{};
};

static std::vector<Layout> bus(wires);

static void coverage() {
    for (U w = 0; w < wires; w++) {
        auto &b = random_image[w / width];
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

static constexpr U none = width;
static std::array<std::array<U, beats>, 5> faults;

// Schedule one held bit per beat at most. Test both edge directions on every
// wire. Each substitution is the value on the preceding beat of that wire.
static void inject() {
    for (auto &a : faults)
        a.fill(none);
    for (U j = 0; j < width; j++)
        for (U edge : {0U, 1U}) {
            auto &b = random_image[port_index];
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


// Drive each checker's controls from the independent count at the output.
// The reference phase is sampled immediately before the edge.
static Vreturn_window sink;
static bool received(U mask, bool opened) {
    sink.clear = cycle < release_tick;
    sink.valid = mask;
    sink.opened = opened;
    sink.inverse = pass == 1;
    sink.select_page = pass == 2;
    sink.clk = 0;
    sink.eval();
    sink.clk = 1;
    sink.eval();
    return cycle < release_tick || (!sink.fault &&
           sink.complete == (cycle >= zero + capture + beats - 1));
}
static void sample(U mask, U p, const Payload &value) {
    for (U j = 0; j < 8; ++j) {
        Vreturn_check &v = cmp[j];
        v.clear = cycle < release_tick;
        v.valid = (mask >> (p % 4)) & 1;
        v.phase = (p & 1) ? sink.odd : sink.even;
        v.left = j ? ((sink.number >> (j - 1)) & 1) : sink.page;
        v.right = j == 7 ? sink.page : ((p >> (j % 4)) & 1);
        for (U k = 0; k < 4; k++)
            v.payload[k] = v.valid ? value[4 * j + k] : 0;
        v.clk = 0;
        v.eval();
        v.clk = 1;
        v.eval();
    }
}
static bool mismatch() {
    for (auto &v : cmp)
        if (v.failed)
            return true;
    return false;
}

static void gaps() {
    U faults = 0;
    cycle = 0;
    received(0, false);
    for (U fault = 0; fault < 9; fault++) {
        U choices = fault <= 4 ? beats : 1;
        for (U at = 0; at < choices; at++) {
            bool good = true;
            for (cycle = zero + 1; cycle < zero + capture + beats + 32; cycle++) {
                U n = cycle - zero - capture;
                U mask = n < beats ? 15 : 0;
                if (n == at && fault <= 4) mask ^= (fault < 4 ? (1U << fault) : 15);
                if (fault == 5 && n == beats) mask = 15;  // extra
                if (fault == 6) mask = n + 1 < beats ? 15 : 0;  // early
                if (fault == 7) mask = n - 1 < beats ? 15 : 0;  // late
                if (fault == 8) mask = 0;
                good &= received(mask, cycle == zero + 1);
            }
            CHECK(!good);
            cycle = 0;
            received(0, false);
            faults++;
        }
    }
    CHECK(faults == 2564);
    std::printf("rejected %u damaged valid sequences\n", faults);
}

// Slots 0..15 of a 16-page circular queue on one port. Store the exact
// result and its index at the specified single-port SRAM bank address.
struct Queue {
    struct Cell {
        U tag = beats;
        Payload payload{};
    };
    Cell bank[2][16 * 16]{};
    U front = 0, back = 0, start = beats;
    bool put = false;

    void enqueue(U n, const Payload &v) {
        CHECK(n < beats && n == back++);
        Cell &slot = bank[n % 2][16 * (n / 32) + (n % 32) / 2];
        CHECK(slot.tag == beats);
        slot = Cell{n, v};
        put = true;
    }
    Payload take(U n) {
        if (q.delivered >> 39) {
            CHECK((q.delivered & 127) == 32 && ((q.delivered >> 23) & 127) == ports);
            U base = (q.delivered >> 30) & 511;
            CHECK(base % ports == 0 && base / ports == n / 32);
            start = base / ports;
        }
        CHECK(n < beats && n == front++ && n < back);
        CHECK(!put || ((back - 1) & 1) != (n & 1));
        CHECK(start < 16);
        Cell &slot = bank[n % 2][16 * start + (n % 32) / 2];
        CHECK(slot.tag == n);
        slot.tag = beats;
        return slot.payload;
    }
};

enum Kind {
    Clean, Single, Double, Triple, Quartet, ThreeChecks, BadQueue, Wrong, Many,
    Beat, Port, Drop, Missing, Extra, Shift, Wires
};
static void corrupt(Word &w, U kind, U n) {
    if (kind == Single)
        flip(w, (n + 53 * group_no + port_index) % 1036);
    if (kind == Double) {
        flip(w, 1);
        flip(w, 1026);
    }
    if (kind == Triple || kind == Quartet) {
        for (U j : {1, 2, 4})
            flip(w, j);
        if (kind == Quartet)
            flip(w, 7);
    }
    if (kind == ThreeChecks)
        for (U j : {1024, 1025, 1026})
            flip(w, j);
    if (kind == Wrong)
        w.data[11] ^= 3;
    if (kind == Many)
        for (U j : {1,2,4,7,8,16,32,56})
            flip(w,j);
}
static void qualify() {
    Vreturn_check &edge = cmp[0];
    // independently test each slice pin, the observer flag and all eight
    // combinations of the three pattern controls.
    for (U code = 0; code < 8; code++)
        for (U bit = 0; bit <= 128; bit++) {
            for (cycle = 0; cycle < 7; ++cycle) {
                edge.clear = cycle == 0 || cycle == 6;
                edge.valid = cycle == 1 || cycle == 2;
                edge.phase = code & 1;
                edge.left = (code >> 1) & 1;
                edge.right = (code >> 2) & 1;
                for (int i = 0; i < 4; ++i)
                    edge.payload[i] = code & 1 ? 0xaaaaaaaaU : 0x55555555U;
                if (code & 2) edge.payload[0] ^= 2;
                if (code & 4) edge.payload[3] ^= U(1) << 25;
                if (bit < 128 && cycle == 2)
                    edge.payload[bit / 32] ^= U(1) << (bit % 32);
                if (cycle == 4)
                    edge.payload[0] ^= 1;
                edge.clk = 0; edge.eval();
                edge.clk = 1; edge.eval();
                CHECK(edge.failed == (bit < 128 && cycle >= 3 && cycle < 6));
            }
        }
}
static D latched = 0, repaired = 0, rejected = 0, silent = 0;
static D wire_corrections;
static void checked_trip(U kind, U hit) {
    bool random = kind == Wires;
    U period = random ? 1600 : gap;
    auto held = [&](U n) -> U {
        if (!random || !hit || n >= beats)
            return none;
        return faults[(hit - 1) % 5][n];
    };
    // One physical port for this simulation. The RTL returns codec output
    // seven edges after the input. Model a 16-tick pipeline after the FIFO.
    U lane = U(1) << (port_index % 4);
    std::array<Word, beats> ram{};
    Word pending;
    Queue queue;
    struct Stage {
        U valid = 0;
        Payload payload{};
    };
    std::array<Stage, 16> wire{};
    bool protocol = true;
    U write_count = 0, return_count = 0, drained = 0;
    Word outgoing;
    bool saw = false, sticky = false;
    for (cycle = 0; cycle < period; cycle++) {
        U t = cycle - zero, w = t - launch, r = t - arrival;
        tick(cycle < release_tick, q.receive_data, io.corrected ? lane : 0, io.poison ? lane : 0);
        sticky |= held(r - 24) != none;
        if (random)
            CHECK(obs.repaired == (sticky ? lane : 0) && !obs.rejected);
        CHECK(!obs.fault && obs.complete == (cycle >= zero + arrival + beats + 23));
        bool activate = q.activate == 15;
        controller(false, 0, period);
        // The preceding write launches the beat after encoding. The normal
        // read path crosses 16 transport stages before the decoder.
        U enc = w + 8, dec = r - 16;
        U key = (enc + 2 < beats) ? enc + 2 : dec + 2;
        io.page = key < beats ? page(port_index, group_no, key / 32) : 0;
        io.beat = key % 32;
        io.read = dec < beats;
        Word in;
        if (enc < beats)
            in = random ? random_image[port_index][enc]
                        : templates[pass == 1][port_index][enc ^ (pass == 2 ? 32 : 0)];
        if (dec < beats) {
            CHECK(write_count == beats);
            in = ram[dec];
            if (random && hit > 5 && held(dec) != none) {
                CHECK(dec && get(ram[dec - 1], held(dec)) != get(in, held(dec)));
                flip(in, held(dec));
            } else if (!random && dec == hit)
                corrupt(in, kind, dec);
        }
        io.check_in = io.read ? in.check : 0;
        for (U j = 0; j < 32; ++j)
            io.payload[j] = in.data[j];
        io.clk = 0; io.eval();
        io.clk = 1; io.eval();
        // Write the registered decoder result on the following edge.
        queue.put = false;
        if (r - 24 < beats)
            queue.enqueue(r - 24, pending.data);
        if (w < beats) {
            CHECK(q.send_data == 15 && 32 * q.slot + w % 32 == (w ^ (pass == 2 ? 32U : 0U)));
            ram[w] = outgoing;
            CHECK(w == write_count++);
        }
        U out = enc - 7, ret = dec - 7;
        if (out < beats || ret < beats) {
            bool send = out < beats;
            U n = send ? out : ret;
            Word exp = random ? random_image[port_index][n] : expected(port_index, group_no, pass, n);
            Word &got = send ? outgoing : pending;
            for (U j = 0; j < 32; ++j)
                got.data[j] = io.data_out[j];
            got.check = io.check_out;
            bool fault = !send && n == hit && kind && !random;
            if (send || !fault || kind == Single || kind == BadQueue || kind > Many) {
                CHECK(got.data == exp.data && got.check == exp.check);
            }
            if (send) {
                CHECK(!io.corrected && !io.poison);
                if (random && hit <= 5 && held(n) != none) {
                    CHECK(n && get(random_image[port_index][n - 1], held(n)) != get(got, held(n)));
                    flip(got, held(n));
                }
            } else {
                bool fixed = (fault && (kind == Single || kind == Triple || kind == ThreeChecks))
                             || held(n) != none;
                if (random)
                    wire_corrections += io.corrected;
                bool bad = fault && (kind == Double || kind == Wrong);
                CHECK(io.corrected == fixed && io.poison == bad);
                CHECK(ret == return_count++);
            }
        }
        Stage &slot = wire[t % 16];
        Stage arriving = slot;
        slot.valid = 0;
        U rd = t - read_fifo;
        if (rd < beats) {
            slot.payload = queue.take(rd);
            slot.valid = 15;
            if (kind == BadQueue && rd == hit) {
                U where = (port_index * 29 + rd * 7) % 1024;
                slot.payload[where / 32] ^= U(1) << (where % 32);
            }
            // Swap the two full words after correction. Vary the bit
            // distinguishing the beats or the two ports across trials.
            U mate = hit ^ (1U << ((group_no + pass) % 9));
            if (kind == Beat && (rd == hit || rd == mate))
                slot.payload = templates[pass][port_index][rd == hit ? mate : hit].data;
            if (kind == Port && rd == hit) {
                U other = port_index ^ (1U << ((group_no + pass) % 4));
                slot.payload = templates[pass][other][rd].data;
            }
            if (kind == Drop && rd == hit) slot.valid ^= lane;
            if (kind == Missing && rd == hit) slot.valid = 0;
        }
        if (kind == Extra && rd == beats) slot.valid = 15;
        if (kind == Shift) slot.valid = rd - 1 < beats ? 15 : 0;
        U n = t - capture;
        if (random) {
            if (n < beats)
                CHECK(arriving.payload == random_image[port_index][n].data);
        } else {
            sample(arriving.valid, port_index, arriving.payload);
            saw |= mismatch();
            if (cycle <= zero + capture + hit && kind != Shift && kind != Beat)
                CHECK(!saw);
        }
        protocol &= received(arriving.valid, activate);
        if (n < beats)
            ++drained;
    }
    CHECK(write_count == beats && return_count == beats && drained == beats);
    CHECK(queue.front == beats && queue.back == beats && obs.complete && !obs.fault);
    if (random) {
        CHECK(protocol && bool(obs.repaired) == (hit != 0) && !obs.rejected);
        return;
    }
    CHECK(protocol == (kind <= Port));
    U cs = kind == Single || kind == Triple || kind == ThreeChecks;
    U ds = kind == Double || kind == Wrong;
    CHECK(obs.repaired == cs * lane && obs.rejected == ds * lane);
    CHECK((obs.repaired || obs.rejected || saw || !protocol) == (kind != Clean));
    if (kind == Single)
        CHECK(!saw);
    if (kind == Triple || kind == Quartet || kind == ThreeChecks ||
        kind == BadQueue || kind == Many || kind == Beat || kind == Port)
        CHECK(saw);
    bool status = false;
    for (auto &v : cmp)
        status |= v.failed;
    CHECK(status == saw);
    if (saw) ++latched;
    if (cs) ++repaired;
    if (ds) ++rejected;
    if (saw && !cs && !ds && protocol) ++silent;
    ++trials;
}

static void workload() {
    const U edge[] = {0, 1, 727, 728, 1380, 1381};
    for (U ri = 0; ri < 22; ri++) {
        U row = ri < 6 ? edge[ri] : live + ri - 6;
        for (U d = 0; d < 8; d++) {
            group_no = 8 * row + d;
            port_index = (ri + 7 * d) % ports;
            for (pass = 0; pass < 4; pass++) {
                checked_trip(Clean, 0);
                for (U k = Single; k <= Shift; k++) {
                    U hit = (k + pass) % 4;
                    hit = hit == 0 ? 0 : hit == 1 ? 511 : (group_no * 17 + 9 * k + pass) % beats;
                    checked_trip(k, hit);
                }
            }
        }
    }
    std::printf("trips %llu payload %llu corrected %llu rejected %llu only-local %llu\n",
                (unsigned long long)trials, (unsigned long long)latched,
                (unsigned long long)repaired, (unsigned long long)rejected,
                (unsigned long long)silent);
}

static void transitions() {
    pass = 0;
    std::mt19937 g(3417);
    for (auto &burst : random_image)
        for (auto &word : burst)
            for (auto &u : word.data)
                u = g();
    constexpr U base[4] = {0, 727, 728, 1381};
    for (plane = 0; plane < 4; plane++) {
        group_no = base[plane] * 8 + plane * 2 + (plane % 2);
        for (port_index = 0; port_index < ports; port_index++) {
            for (U n = 0; n < beats; n++) {
                auto &x = random_image[port_index][n];
                x.check = parity_bits(x.data) ^ addr_bits(page(port_index, group_no, n / 32), n % 32);
            }
            inject();
            for (U trial = 0; trial <= 10; trial++)
                checked_trip(Wires, trial);
        }
        coverage();
    }
    CHECK(wire_corrections == 4 * wires * 4);
    CHECK(completions == 4 * ports * 11 && launches == completions * beats && returns == launches);
    CHECK(ctrs == completions * 1600);
    std::printf("wire test %llu ticks %llu runs %llu beats each way %llu corrections\n",
                (unsigned long long)ctrs, (unsigned long long)completions,
                (unsigned long long)launches, (unsigned long long)wire_corrections);
    launches = returns = completions = ctrs = 0;
}

int main() {
    tables();
    monitor_tests();
    qualify();
    gaps();
    guard();
    transitions();
    bulk();
    workload();
    CHECK(trials == 10560 && latched == 7744 && silent == 3520 && repaired == 2112 && rejected == 1408);
    for (auto &v : cmp)
        v.final();
    io.final();
    obs.final();
    sink.final();
    q.final();
}
