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

// Derive the fast option independently from the previous accepted
// command. Never keep a row across a refresh, new page or enabled mask.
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
    bool can_keep=open && op==0 && wr && plane==tier && row==(index>>5) &&
                  pair==(index&31) && mask==select;
    check(controller.reuse_row==can_keep);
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
        wrap=(controller.plane==3 && controller.row==rows-1 && controller.pair_id==31);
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
            check(controller.mask==(polarity ? 0x00ff : 0xcc33));
        }
        now+=dwell-sweep_ns;
        sweep(true);
        bits+=T(groups)*16*16*32*1036;
        ++holds;
        waiting=true;
    }
    void finish() {
        check(holds==2 && polarity==2 && !waiting);
        check(now==436736000 && longest==32000000);
        check(bits==197711101952ULL);
        std::cout<<"holds "<<holds<<" groups "<<groups<<" bits per polarity "<<bits/2
                 <<" gap ns "<<longest<<" tag ns "<<now<<"\n";
    }
};
static Retention retention;

static void refresh() {
    check(controller.run && controller.refresh && !controller.done && !controller.reuse_row);
    recent.open=false;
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
static void emit(U plane, U index, U mask, U mode, U inv, U walking, bool write) {
    for (int delay=0; ; ++delay) {
        check(controller.run && !controller.done && !controller.refresh);
        check(controller.plane==plane && controller.row==(index>>5) && controller.pair_id==(index & 31));
        check(controller.mask==mask && controller.write_page==write);
        check(controller.pattern==mode && controller.inverse==inv && controller.walking==walking);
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
    if (++block==75000) refresh();
}
static U grouping(U scan, U id) {
    U bits=0;
    for (U p=0; p<16; ++p) {
        U slot=p<8 ? p : 23-p;
        if(((slot>>scan)&1)==id) bits|=1u<<p;
    }
    check(__builtin_popcount(bits)==8);
    return bits;
}
static void run(bool extended) {
    transfers=refreshes=block=0;
    visits.fill(0);
    retention=Retention{};
    recent=OpenPage{};
    controller.extended=extended;
    controller.reset=1;
    clock_step(false);
    controller.reset=0;
    check(!controller.run && !controller.done);
    controller.start=1;
    clock_step(false);
    controller.start=0;
    controller.extended=!extended; // pin may change after the start pulse
    constexpr U pages=32*1456;
    for (U plane=0; plane<4; ++plane) {
        for(U scan=0; scan<4; ++scan) {
            U masks[2]={grouping(scan,0),grouping(scan,1)};
            for (U pass=0; pass<6; ++pass) {
                for(U n=0; n<pages*2; ++n) {
                    U slot=(pass==3 || pass==4) ? pages*2-1-n:n;
                    U bg=pass==2 || pass==4;
                    if(pass!=0) emit(plane,slot/2,masks[slot%2],0,bg,scan%2,false);
                    if(extended && pass!=0 && pass!=5)
                        emit(plane,slot/2,masks[slot%2],0,bg,scan%2,true);
                    if(pass!=5) emit(plane,slot/2,masks[slot%2],0,pass%2,scan%2,true);
                }
            }
            flush();
        }
    }
    for (U v : visits) check(v==(extended ? 56 : 40)*4*pages);
    std::cout<<"march "<<transfers<<" refresh "<<refreshes<<"\n";
    for(U flip=0;flip<2;++flip) {
        for (bool write : {true,false}) {
            U scan=flip*2+!write;
            U masks[2]={grouping(scan,0),grouping(scan,1)};
            for(U plane=0;plane<4;++plane) {
                for(U i=0;i<pages;++i) for(U m: masks) emit(plane,i,m,1,flip,0,write);
                flush();
            }
        }
    }
    retention.finish();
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
    check(recent.hits[0]==5963776 && recent.hits[1]==(extended ? 5963536 : 0));
    auto fast=transfers*page_ns + refreshes*sweep_ns + 2*dwell
               - 120*(recent.hits[0]+recent.hits[1]);
    check(fast==(extended ? 4153519680ULL : 3445292480ULL));
    std::cout<<"after read "<<recent.hits[0]<<" after write "<<recent.hits[1]
             <<" raw with reuse ns "<<fast<<"\n";
    check(transfers==(extended ? 22629392 : 16665616));
    check(refreshes==(extended ? 388 : 308));
    check(transfers*page_ns + refreshes*sweep_ns + 2*dwell ==
          (extended ? 5584797120ULL : 4160945600ULL));
    std::cout<<"commands "<<transfers<<" requests "<<refreshes<<" sweeps "<<refreshes+retention.holds<<" ns "
             <<transfers*page_ns + refreshes*sweep_ns + 2*dwell<<"\n";
    controller.start=1;
    clock_step(false);
    check(controller.run && !controller.done && controller.mask==grouping(0,0));
    controller.reset=1;
    clock_step(true);
    check(!controller.run && !controller.done && !controller.refresh);
}
int main() {
    run(false);
    run(true);
    controller.final();
}
