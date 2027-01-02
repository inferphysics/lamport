// Compare the synthesized order at every command against plain nested loops.
// Assertions are part of the test. Compile without NDEBUG.
#ifdef NDEBUG
#error This test requires assertions
#endif
#include "order.cc"
#include <cassert>
#include <cstdint>
#include <cstdio>

int main() {
    cxxrtl_design::p_ring__order unit;
    auto tick = [&](bool advance) {
        unit.p_advance.set(advance);
        for (bool clk : {false, true, false}) {
            unit.p_clk.set(clk);
            unit.step();
        }
    };
    unit.p_reset.set(true);
    tick(false);
    unit.p_reset.set(false);
    tick(false);
    unsigned arrays = 0, interfaces = 0;
    constexpr unsigned pages = 64 * 1452;
    constexpr unsigned array_slots = 44 * 4 * pages / 3 * 4;
    constexpr unsigned wire_slots = 8 * 4 * 2 * 1024 * 2 + 16;
    constexpr unsigned resting[2][4] = {{3,12,48,192},{6,24,96,129}};
    auto check = [&](unsigned rot, unsigned kind, bool inv,
                     bool write, unsigned mask = 255, unsigned wire = 0) {
        assert(!unit.p_retired.get<bool>());
        if (kind >= 3) {
            assert(!unit.p_page.get<unsigned>());
            assert(!unit.p_offsets.get<unsigned>());
        }
        assert(unit.p_rotation.get<unsigned>() == rot);
        assert(unit.p_pattern.get<unsigned>() == kind);
        assert(unit.p_invert.get<bool>() == inv);
        assert(unit.p_write.get<bool>() == write);
        assert(unit.p_mask.get<unsigned>() == mask);
        if (kind == 3) assert(unit.p_walk.get<unsigned>() == wire);
        if (kind < 3) ++arrays;
        else ++interfaces;
        assert(unit.p_end__arrays.get<bool>() == (arrays == array_slots && !interfaces));
        assert(unit.p_end__wires.get<bool>() == (interfaces == wire_slots));
        tick(true);
    };
    unsigned long long visits = 0;
    auto walk = [&](unsigned rot, unsigned bg, bool down, bool stores_only, bool reads_only, bool inv) {
        unsigned next[8]{};
        unsigned bank = bg == 1 ? 1 : 0;
        for (unsigned i = 0; i < (pages / 3) * 4; ++i) {
            unsigned mask = 255 ^ resting[bank][i % 4];
            unsigned n = 0;
            for (int half = 0; half < (stores_only || reads_only ? 1 : 2); ++half) {
                auto a = unit.p_page.get<unsigned>(), o = unit.p_offsets.get<unsigned>();
                for (unsigned p = 0; p < 8; ++p) {
                    unsigned shift = (o >> (p*2)) & 3;
                    if ((mask >> p) & 1) {
                        assert(shift < 3);
                        unsigned want = down ? pages - next[p] - 1 : next[p];
                        assert(a + shift == want);
                        ++visits;
                        if (!half) ++n;
                    } else assert(!shift);
                }
                check(rot,bg,inv != (half != 0),stores_only || half,mask);
            }
            assert(n == 6);
            for (unsigned p = 0; p < 8; ++p) next[p] += (mask >> p) & 1;
        }
        for (auto x : next) assert(x == pages);
    };
    for (unsigned pass = 0; pass < 4; ++pass) {
        for (unsigned e = 0; e < 6; ++e) {
            for (unsigned k = 0; k < 4; ++k) {
                bool down = e >= 3;
                walk(down ? 3-k : k, pass % 2, down, e == 0, e == 5, e == 2 || e == 4);
            }
        }
    }
    for (bool inv : {false, true})
        for (bool wr : {true, false})
            for (unsigned rot = 0; rot < 4; ++rot)
                walk(rot, 2, false, wr, !wr, inv);
    assert(visits == 8ULL * pages * 4 * 44);
    std::printf("%llu enabled-port accesses\n", visits);
    assert(arrays == array_slots);
    for (unsigned p = 0; p < 8; ++p)
        for (unsigned rot = 0; rot < 4; ++rot)
            for (bool inv : {false, true})
                for (unsigned line = 0; line < 1024; ++line)
                    for (bool wr : {true, false})
                        check(rot, 3, inv, wr, UINT32_C(1) << p, line);
    for (unsigned rot = 0; rot < 4; ++rot)
        for (bool inv : {false, true})
            for (bool wr : {true, false})
                check(rot, 4, inv, wr);
    assert(interfaces == wire_slots);
    for (int i = 0; i < 4; ++i) {
        assert(unit.p_retired.get<bool>() && unit.p_mask.get<unsigned>() == 0);
        tick(true);
    }
    std::printf("%u array slots, %u interface slots, %u total\n",
                arrays, interfaces, arrays + interfaces);
}
