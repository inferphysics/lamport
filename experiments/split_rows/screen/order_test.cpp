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
static std::array<U, 24> visits{};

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
static void refresh() {
    check(controller.run && controller.refresh && !controller.done);
    if ((refreshes%11)==0) {
        clock_step(false);
        check(controller.refresh);
    }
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
        if (transfers%37!=0 || delay==2) break;
        clock_step(false);
    }
    if(mode==0) {
        for (U bits=mask; bits; bits&=bits-1) ++visits[__builtin_ctz(bits)];
    }
    clock_step(true);
    ++transfers;
    if (++block==75000) refresh();
}
static U grouping(U scan, U id) {
    constexpr U order[24]={12,18,21,20,5,13,6,0,16,1,8,10,15,11,4,9,17,22,3,2,7,23,14,19};
    U bits=0;
    for (U p=0; p<24; ++p) {
        U s=order[p]/3+1, x=order[p]%3;
        U offset[4]={0,s/3,s%3,3+s/3-s%3};
        if ((x+offset[scan])%3==id) bits|=1u<<p;
    }
    check(__builtin_popcount(bits)==8);
    return bits;
}
int main() {
    controller.reset=1;
    clock_step(false);
    controller.reset=0;
    check(!controller.run && !controller.done);
    controller.start=1;
    clock_step(false);
    controller.start=0;
    constexpr U pages=32*1292;
    for (U plane=0; plane<3; ++plane) {
        for(U scan=0; scan<4; ++scan) {
            U masks[3]={grouping(scan,0),grouping(scan,1),grouping(scan,2)};
            for (U pass=0; pass<6; ++pass) {
                for(U n=0; n<pages*3; ++n) {
                    U slot=(pass==3 || pass==4) ? pages*3-1-n:n;
                    U bg=pass==2 || pass==4;
                    if(pass!=0) emit(plane,slot/3,masks[slot%3],0,bg,scan%2,false);
                    if(pass!=5) emit(plane,slot/3,masks[slot%3],0,pass%2,scan%2,true);
                }
            }
            flush();
        }
    }
    for (U v : visits) check(v==40*3*pages);
    std::cout<<"march "<<transfers<<" refresh "<<refreshes<<"\n";
    for(U flip=0;flip<2;++flip) {
        for (bool write : {true,false}) {
            U scan=flip*2+!write;
            U masks[3]={grouping(scan,0),grouping(scan,1),grouping(scan,2)};
            for(U plane=0;plane<3;++plane) {
                for(U i=0;i<pages;++i) for(U m: masks) emit(plane,i,m,1,flip,0,write);
                flush();
            }
        }
    }
    for(U plane=0;plane<3;++plane) {
        for(U port=0;port<24;++port) {
            for(U wire=0;wire<1024;++wire)
                for(U flip=0;flip<2;++flip)
                    for(bool write:{true,false}) emit(plane,0,1u<<port,3,flip,wire,write);
            flush();
        }
    }
    for(U plane=0;plane<3;++plane) {
        for(U flip=0;flip<2;++flip)
            for(bool write:{true,false}) emit(plane,0,0xffffffu,2,flip,0,write);
        flush();
    }
    check(!controller.run && controller.done);
    check(transfers*200 + refreshes*775200 == 3568315200u);
    std::cout<<"commands "<<transfers<<" refresh "<<refreshes<<" ns "
             <<transfers*200 + refreshes*775200<<"\n";
    controller.start=1;
    clock_step(false);
    check(controller.run && !controller.done && controller.mask==grouping(0,0));
    controller.reset=1;
    clock_step(true);
    check(!controller.run && !controller.done && !controller.refresh);
    controller.final();
}
