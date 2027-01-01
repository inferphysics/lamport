// Cycle check at the launch end of a balanced command tree.
// Independently track open bank sets, page boundaries, masks, recovery,
// retention and traffic. Optional cold mode always opens before each page.
#include "Vraw_test.h"
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <array>
using U=std::uint32_t;
using T=std::uint64_t;
static Vraw_test d;
static T now=0, pages=0, hits=0, opens=0, writes=0, beats=0, refreshes=0;
static T stamps=0, selective=0, first_tag=0;
static T rows=0, part_beats=0;
[[noreturn]] static void error(const char *s,int line) {
    throw std::runtime_error(std::string("cycle ")+std::to_string(now)+" page "+
        std::to_string(pages)+" check "+s+" at "+std::to_string(line));
}
#define REQUIRE(c) do { if(!(c)) error(#c,__LINE__); } while(false)
static inline void next() {
    d.clk=1; d.eval();
    d.clk=0; d.eval();
    ++now;
}
constexpr U full=65535, groups=11648, hold_ticks=16000000, stride=65536, batch_stride=122880;
static U group_mask(U code) {
    if(code==15) return full;
    REQUIRE(code<14);
    constexpr U words[]={7,49,75,120,106,92,38,21,37,83,41,90,58,78,52,69};
    U bits=0;
    for(U j=0;j<16;++j) if (((words[j]>>(code/2))&1)!=(code&1)) bits|=1u<<j;
    REQUIRE(__builtin_popcount(bits)==8);
    return bits;
}
static U selected[16]{};
static T last_start=0, worst_refresh=0;
static T pulse[groups]{};
static U events=0, active=0, owner=0, left=0, position=0, prior=0, batch=0;
static bool held=false;
// Time in ns from a command slot at the root. The column path adds
// eight ns for prefetch and alignment plus eight ns of transport.
// A pair sampled at t and t+1 is compared on t+4 and flagged on t+6.
static T pair_free=0, compare_free=0, last_flag=0;
static T shared_ns=0, window=0, windows=0;
static void check_path(bool write_page) {
    const T start=now*2;
    const T pads=start+16+(write_page?0:4);
    const T work=start+(write_page?0:36);
    REQUIRE(pads>=pair_free && work>=compare_free);
    // All active ports are synchronous. The same comparisons are safe
    // for a change of port mask as for reuse of a single port.
    pair_free=pads+32;
    compare_free=work+32;
    if (!write_page) last_flag=work+30+2;
}
static void ensure_quiet() {
    REQUIRE(!d.writes && !d.reads && !d.close_after);
}
static void sweep(bool hold) {
    REQUIRE(!active && events<=batch_stride);
    REQUIRE(last_flag<=now*2 && compare_free<=now*2 && pair_free<=now*2+16);
    if (window) {
        REQUIRE(window>2000);
        shared_ns+=window-2000;
        window=0;
        ++windows;
    }
    events=0;
    ++refreshes;
    last_start=now;
    U passes=hold?2:1;
    for(U pass=0;pass<passes;++pass) {
        if(pass) {
            const T gap=last_start+hold_ticks;
            REQUIRE(now<gap);
            while(now<gap) {
                REQUIRE(d.refresh && d.run && !d.done && !d.restore && !d.activate && !d.complete);
                ensure_quiet();
                next();
            }
            ++stamps;
        }
        for (U j=0;j<groups;++j) {
            REQUIRE(d.restore && d.code==15 && d.enabled==full);
            REQUIRE(d.tier==j%4 && d.line==j/8 && d.bank==16*((j/4)%2));
            if(pulse[j]) {
                const T diff=now-pulse[j];
                if(pass) REQUIRE(diff==hold_ticks);
                else {
                    REQUIRE(diff<=stride*94+groups*60);
                    worst_refresh=std::max(worst_refresh,diff);
                }
            }
            pulse[j]=now;
            rows+=512;
            for (U i=0;i<60;++i) {
                REQUIRE(!d.activate && d.restore==(i==0) && d.refresh && d.run && !d.done);
                REQUIRE(d.complete==(j==groups-1 && i==59 && pass==passes-1));
                ensure_quiet();
                next();
            }
        }
    }
    REQUIRE(!d.refresh);
}
static inline void page(bool cold, bool unmasked) {
    const T start=now;
    const U mask=d.mask, a=d.row, b=d.pair_id, p=d.plane;
    const U m=d.pattern, dir=d.write_page;
    const U key=(a*2+(b>>4))*4+p;
    const bool reuse=d.reuse_row && !cold;
    const bool close=d.last_in_group || cold;
    const U expected=unmasked?15:d.bank_group;
    const U set=selected[expected];
    const bool hold=d.hold_next;
    const U bit=1u<<(b&15);
    const U ports=__builtin_popcount(mask);
    REQUIRE(mask && a<1456 && p<4 && key<groups);
    REQUIRE(d.code==expected && set && (set&bit) && set==d.enabled);
    REQUIRE((expected!=15)==(!unmasked && m==0 && mask!=full));
    if (m==0 && mask!=full) REQUIRE(ports==8 && __builtin_popcount(set)==(unmasked?16:8));
    if (m==1) {
        REQUIRE(mask==full && !reuse);
        if(!first_tag) first_tag=now;
    }
    REQUIRE(hold==(m==1 && dir && p==3 && a==1455 && b==31));
    if(!reuse) {
        REQUIRE(!active && d.activate==mask && !d.restore);
        REQUIRE(d.line==a && d.tier==p && (d.bank&31)==b);
        active=mask;
        owner=key;
        left=set;
        prior=dir;
        position=0;
        batch=set;
        ++opens;
        rows+=2*__builtin_popcount(set)*ports;
        if(set!=full) ++selective;
        for(U i=0;i<60;++i) {
            REQUIRE(d.activate==(i?0:mask));
            REQUIRE(!d.complete && !d.restore && !d.refresh);
            ensure_quiet();
            next();
        }
    } else ++hits;
    REQUIRE(active==mask && owner==key && (left&bit) && batch==set && prior==dir);
    left^=bit;
    ++position;
    if(m==0 && mask!=full && !cold)
        REQUIRE(position<=8 && close==(position==8));
    if(!cold && !unmasked && position==8) REQUIRE(!left);
    const U data_cycles=(d.short_chain && !close)?(dir?28:22):34;
    check_path(dir);
    for (U i=0;i<data_cycles;++i) {
        REQUIRE(!d.refresh && !d.restore && !d.activate && d.complete==(i==data_cycles-1));
        REQUIRE(d.reads==(!dir && i<16?mask:0));
        REQUIRE(d.writes==(dir && i<16?mask:0));
        REQUIRE(d.close_after==(i==15 && close?mask:0));
        REQUIRE(d.tier==p && d.line==a && d.mask==mask && d.write_page==dir);
        if(i<16) {
            // The two edges have one bank, two successive column numbers.
            for(U j=0;j<2;++j) {
                U beat=2*i+j;
                REQUIRE(d.bank==(b+32*(beat/16)) && 2*d.col+j==beat%16);
            }
        }
        next();
    }
    REQUIRE(now-start==(reuse?0:60)+data_cycles);
    if (mask!=full && m==0 && !cold && !unmasked) window+=2*(now-start);
    if (close) active=0;
    ++pages;
    writes+=dir;
    beats+=32;
    part_beats+=32*ports;
    ++events;
    held=hold;
    const U limit=(!cold && mask!=full && m==0)?batch_stride:stride;
    REQUIRE(events<=limit);
    if(hold || events==limit) REQUIRE(d.refresh);
}
int main(int argc, char **argv) {
    bool cold=false, unmasked=false, swap=false, fast=false, links=false;
    for(int i=1;i<argc;++i) {
        const std::string arg=argv[i];
        if(arg=="cold") cold=true;
        else if(arg=="links") links=true;
        else if(arg=="all") unmasked=true;
        else if(arg=="short") fast=true;
        else if(arg=="swap") swap=true;
        else error("argument",__LINE__);
    }
    for(U i=0;i<16;++i) selected[i]=i<14 || i==15?group_mask(i):0;
    d.links_only=links;
    d.short_chain=fast;
    d.reset=1; d.start=0; d.swap=swap; d.force_cold=cold; d.full_open=unmasked;
    d.clk=0; d.eval(); next();
    REQUIRE(!d.run && !d.done && !d.complete);
    d.reset=0; d.start=1; next();
    d.start=0;
    now=0;
    REQUIRE(d.run);
    while(d.run) {
        REQUIRE(!d.done && now<3700000000ULL);
        if(d.refresh) {
            sweep(held);
            held=false;
        } else page(cold,unmasked);
    }
    REQUIRE(!active && !events && d.done && !d.complete);
    ensure_quiet();
    if (links) {
        REQUIRE(pages==265232 && writes==132616 && refreshes==68 && !stamps);
        REQUIRE(opens==pages && !hits && !selective && !first_tag);
        REQUIRE(now*2==144911296ULL && beats==32*pages);
        REQUIRE(part_beats==32*(265216+16*16));
        REQUIRE(rows==512*(68*groups+16)+32*265216);
    } else {
        REQUIRE(pages==29338640 && refreshes==(cold?518:332) && stamps==2);
        REQUIRE(hits==(cold?0:22830080));
        REQUIRE(opens+hits==pages && beats==32*pages);
        REQUIRE(selective==(unmasked?0:(cold?26091520:3261440)));
        REQUIRE(now*2==(cold?6303704000ULL:fast?2865773504ULL:3304111040ULL));
    }
    if (links || cold || unmasked) REQUIRE(windows==0 && shared_ns==0);
    else REQUIRE(windows==213 && shared_ns==(fast?1726832624ULL:2165170160ULL));
    REQUIRE(!window && last_flag<=2*now);
    std::cout<<"eligible ns "<<shared_ns<<" windows "<<windows<<"\n";
    std::cout<<"links "<<links<<" cold "<<cold<<" short "<<fast<<" full "<<unmasked<<" swap "<<swap
             <<" pages "<<pages<<" writes "<<writes<<" opens "<<opens
             <<" partial "<<selective<<" hits "<<hits<<" beats "<<beats
             <<" port-beats "<<part_beats<<" rows "<<rows
             <<" sweeps "<<refreshes+stamps<<" holds "<<stamps
             <<" max normal ns "<<2*worst_refresh<<" total ns "<<2*now<<"\n";
    d.final();
}
