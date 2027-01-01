// Independent expected command stream, one step per acknowledged transfer.
#include "Vscreen_order.h"
#include <array>
#include <cstdint>
#include <iostream>
#include <stdexcept>
using U = std::uint32_t;
static Vscreen_order controller;
static std::uint64_t transfers, refreshes;
static U block;

// One visit may reuse a row across eight distinct columns. A fresh
// visit always reopens it, including after every update of a cell.
struct OpenPage {
    U plane=0, row=0, pair=0, mask=0;
    bool open=false, prev_write=false;
    std::uint64_t hits[2]{};
    void check_hint(U, U, U, U, bool);
};
static OpenPage recent;
static std::array<U, 16> visits{};

static void check(bool condition) {
    if (!condition) {
        throw std::runtime_error("order mismatch at step " + std::to_string(transfers));
    }
}
static void clock_step(bool acknowledge) {
    controller.complete=acknowledge;
    controller.clk=0;
    controller.eval();
    controller.clk=1;
    controller.eval();
}

void OpenPage::check_hint(U tier, U index, U select, U op, bool wr) {
    bool inside = op==0 && select!=65535 && block%8!=0;
    // A plane and all wide setup sweeps end on a multiple of eight.
    check(controller.reuse_row==inside);
    if (inside) {
        check(open && prev_write==wr && plane==tier && row==(index>>5));
        check(mask==select && (pair>>4)==((index>>4)&1) && pair<(index&31));
    }
}

// After the last tag write, acknowledge the refresh only after two
// sweeps starting 32 ms apart. The DUT holds refresh high across both.
using T = std::uint64_t;
constexpr U rows=1456, groups=4*rows*2, open_ns=120;
constexpr U sweep_ns=groups*open_ns, dwell=32000000;
constexpr U page_ns=220, full=65535;
struct Retention {
    // Per physical group, one bit for each of 16 pages on each port.
    using Map = std::array<std::array<U,16>,groups>;
    Map live{}, read{};
    std::array<T,groups> last{};
    U polarity=0, holds=0;
    T bits=0, now=0, longest=0;
    bool waiting=false, tag=false, wrap=false;
    void issue() {
        tag=controller.pattern==1;
        if (!tag) return;
        wrap=(controller.plane==3);
        const U g=(2*controller.row+(controller.pair_id>>4))*4+controller.plane;
        check(g<groups);
        const U bit=1u<<(controller.pair_id%16);
        check(controller.inverse==polarity);
        check(controller.write_page==!waiting);
        for (U p=0; p<16; ++p) {
            if (!((controller.mask>>p)&1)) continue;
            U &word=waiting ? read[g][p] : live[g][p];
            check(!(word & bit));
            if (waiting) check(live[g][p] & bit);
            word|=bit;
        }
        now+=page_ns;
    }
    void sweep(bool timed) {
        for (U g=0; g<groups; ++g) {
            if (timed) {
                check(now-last[g]==dwell);
                if (now-last[g]>longest) longest=now-last[g];
            }
            last[g]=now;
            now+=open_ns;
        }
    }
    void sync() {
        // Decide from the last tag transfer, before the sequencer
        // changes to the next pattern. Check that the plane wrapped.
        if (!tag) return;
        sweep(false);
        if (!wrap) return;
        check(controller.plane==0);
        check(controller.row==0 && controller.pair_id==0);
        if (waiting) {
            for (auto &ports:read)
                for (U word:ports) check(word==full);
            live={};
            read={};
            waiting=false;
            ++polarity;
            return;
        }
        check(controller.pattern==1 && !controller.write_page && controller.inverse==polarity);
        for (auto &ports:live)
            for (U word:ports) check(word==full);
        // Check each 2 ns cycle, including both the idle time and the
        // additional sweep. Only the original acknowledgement advances.
        for (U i=0; i<dwell/2; ++i) {
            clock_step(false);
            check(controller.run && !controller.done && controller.refresh);
            check(!controller.write_page && controller.pattern==1);
            check(controller.inverse==polarity && controller.plane==0);
            check(!controller.row && !controller.pair_id && !controller.walking);
            check(controller.mask==full);
        }
        now+=dwell-sweep_ns;
        sweep(true);
        bits+=T(groups)*16*16*32*1036;
        ++holds;
        waiting=true;
    }
    void finish() {
        check(holds==2 && polarity==2 && !waiting);
        check(now==250368000 && longest==32000000);
        check(bits==197711101952ULL);
        std::cout<<"holds "<<holds<<" groups "<<groups<<" bits per polarity "<<bits/2
                 <<" gap ns "<<longest<<" tag ns "<<now<<"\n";
    }
};
static Retention retention;

static void refresh() {
    check(controller.run && controller.refresh && !controller.done && !controller.reuse_row);
    recent.open=false;
    check(!controller.hold_next);
    if ((refreshes%11)==0) {
        clock_step(false);
        check(controller.refresh);
    }
    retention.sync();
    clock_step(true);
    ++refreshes;
    block=0;
}
static void flush() {
    if (block) refresh();
}
static void emit(U plane, U index, U mask, U mode, U inv, U walking, bool write, U group=15) {
    for (int delay=0; ; ++delay) {
        check(controller.run && !controller.done && !controller.refresh);
        check(controller.plane==plane && controller.row==(index>>5) && controller.pair_id==(index & 31));
        check(controller.mask==mask && controller.write_page==write);
        check(controller.pattern==mode && controller.inverse==inv && controller.walking==walking);
        check(controller.bank_group==group);
        check(controller.last_in_group==(group==15 || block%8==7));
        check(controller.hold_next==(mode==1 && plane==3 && write && index==46591));
        recent.check_hint(plane,index,mask,mode,write);
        if (transfers%37!=0 || delay==2) break;
        clock_step(false);
    }
    if (controller.reuse_row) ++recent.hits[recent.prev_write];
    recent.plane=plane;
    recent.row=index>>5;
    recent.pair=index&31;
    recent.mask=mask;
    recent.open=(mode==0);
    recent.prev_write=write;
    retention.issue();
    if(mode==0) {
        for (U bits=mask; bits; bits&=bits-1) ++visits[__builtin_ctz(bits)];
    }
    clock_step(true);
    ++transfers;
    const U limit=(group==15 || controller.force_cold)?65536:122880;
    if (++block==limit) refresh();
}
static U grouping(U scan, U id) {
    U bits=0;
    constexpr U words[]={7,49,75,120,106,92,38,21,37,83,41,90,58,78,52,69};
    for(U j=0;j<16;++j) if (((words[j]>>scan)&1)!=id) bits|=1u<<j;
    check(__builtin_popcount(bits)==8);
    return bits;
}
static void run(bool swap, bool cold, bool links=false) {
    controller.links_only=links;
    controller.force_cold=cold;
    transfers=refreshes=block=0;
    visits.fill(0);
    retention=Retention{};
    recent=OpenPage{};
    controller.swap=swap;
    controller.reset=1;
    clock_step(false);
    controller.reset=0;
    check(!controller.run && !controller.done);
    controller.start=1;
    clock_step(false);
    controller.start=0;
    controller.swap=!swap; // pins may change after the start pulse
    controller.links_only=!links;
    if (!links) {
        constexpr U pages=32*1456;
        for(U plane=0;plane<4;++plane)
            for(U i=0;i<pages;++i) emit(plane,i,full,0,0,swap,true);
        flush();
        for(U k=0;k<7;++k) {
            U subsets[2]={grouping(k,0),grouping(k,1)};
            for (U inv=0;inv<2;++inv)
              for (U tier=0;tier<4;++tier)
                for(U i=0;i<pages/16;++i) {
                    const U plane=k%2 ? 3-tier : tier;
                    const U x=(k%2 ? pages/16-1-i : i)*16;
                    for(U mask: subsets)
                        for(U pageset: subsets)
                            for(U op=0;op<5;++op)
                                for(U j=0;j<16;++j)
                                    if(pageset>>j&1)
                                        emit(plane,x+j,mask,0,inv^(op==4),swap,
                                             op==1 || op==4, 2*k+(pageset==subsets[1]));
                }
        }
        flush();
        for(U plane=0;plane<4;++plane)
            for(U i=0;i<pages;++i) emit(plane,i,full,0,0,swap,false);
        flush();
        for(U pass=0;pass<6;++pass) {
          for(U tier=0;tier<4;++tier)
            for(U i=0;i<pages;++i) {
                const U plane=(pass==3 || pass==4)?3-tier:tier;
                const auto n=(pass==3 || pass==4)?pages-1-i:i;
                if(pass!=0) emit(plane,n,full,0,pass==2 || pass==4,!swap,false);
                if(pass!=5) emit(plane,n,full,0,pass%2,!swap,true);
            }
        }
        flush();
        for (U v : visits) check(v==82*4*pages);
        std::cout<<"march "<<transfers<<" refresh "<<refreshes<<"\n";
        for(U flip=0;flip<2;++flip) {
            for (bool write : {true,false}) {
                for(U plane=0;plane<4;++plane) {
                    for(U i=0;i<pages;++i) emit(plane,i,full,1,flip,0,write);
                    flush();
                }
            }
        }
        retention.finish();
    }
    for(U plane=0;plane<4;++plane) {
        for(U port=0;port<16;++port) {
            for(U wire=0;wire<1036;++wire)
                for(U flip=0;flip<2;++flip)
                    for(bool write:{true,false}) emit(plane,0,1u<<port,3,flip,wire,write);
            flush();
        }
    }
    for(U plane=0;plane<4;++plane) {
        for(U flip=0;flip<2;++flip)
            for(bool write:{true,false}) emit(plane,0,0xffffu,2,flip,0,write);
        flush();
    }
    check(!controller.run && controller.done && !controller.reuse_row);
    std::cout<<"hits "<<recent.hits[0]<<" "<<recent.hits[1]<<" total "<<transfers<<" refresh "<<refreshes<<"\n";
    if (links) {
        check(transfers==265232 && refreshes==68);
        check(transfers*page_ns + refreshes*sweep_ns == 153398720);
        check(!retention.holds && !recent.hits[0] && !recent.hits[1]);
        return;
    }
    check(transfers==29338640 && refreshes==(cold?518:332));
    const T cold_ns=transfers*page_ns + refreshes*sweep_ns + 2*dwell;
    if(cold) check(cold_ns==7242540480ULL);
    check(recent.hits[0]+recent.hits[1]==22830080);
    const T raw_ns=cold_ns-(cold?0:120*(recent.hits[0]+recent.hits[1]));
    if(!cold) {
        check(raw_ns==4242947520ULL);
        check(raw_ns-20*recent.hits[0]==3968986560ULL);
    }
    check(recent.hits[0]==13698048 && recent.hits[1]==9132032);
    std::cout<<"commands "<<transfers<<" requests "<<refreshes<<" sweeps "<<refreshes+retention.holds
             <<" total ns "<<raw_ns<<"\n";
    controller.start=1;
    controller.links_only=0;
    clock_step(false);
    check(controller.run && !controller.done && controller.mask==full);
    controller.reset=1;
    clock_step(true);
    check(!controller.run && !controller.done && !controller.refresh);
}
int main() {
    run(false,false,true);
    run(false,false);
    run(true,false);
    run(false,true);
    controller.final();
}
