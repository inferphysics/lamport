// Test the issued record on every cycle, including cycles with neither command.
// Test SRAM returns arbitrary values until the seventh cycle. The oracle
// reconstructs absolute addresses from scratch without decoding stored rows.
#include "Vquadrant_test.h"

#include <array>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using U = std::uint32_t;
using D = std::uint64_t;
static Vquadrant_test dut;
static bool extra;
static U refreshes;
static std::vector<D> image;
static U index_no, cycle, fresh, reads, writes;
static D simulated;
static void check_at(bool ok,int line) {
    if (!ok) throw std::runtime_error("Mismatch at layer " +
        std::to_string(index_no)+" tick "+std::to_string(cycle)+" line "+std::to_string(line)+" time "+std::to_string(simulated));
}

#define check(cond) check_at((cond),__LINE__)
struct Ram {
    std::array<D,8192> slots{};
    std::array<bool,8192> loaded{};
    D due=0;
    U addr=0, expected=0, end=0;
    bool busy=false;
    void add(U a) {
        check(a<image.size() && !loaded[a%8192]);
        loaded[a%8192]=true;
        slots[a%8192]=image[a];
    }
    D get() {
        if (busy && simulated==due) {
            busy=false;
            check(loaded[addr%8192]);
            return slots[addr%8192];
        }
        return 0x6789abcdf1234567ULL ^ (simulated * 0x8f2167cbd249e35dULL);
    }
    void latch(U a,bool enable) {
        if (!enable) return;
        check(!busy && a==expected && a<end);
        ++expected;
        due=simulated+7;
        busy=true;
        addr=a;
    }
    void setup(U from,U to) {
        check(!busy && end==expected);
        expected=from; end=to;
    }
};

// Check every beat after the 16 distribution stages. The other three
// quadrants have the same inputs, including the all-enabled port mask.
struct Record {
    U op{}, tier{}, row{}, pair{}, slot{};
    D packet{};
};
static std::array<Record,16> history;
static Record moving;
static U beat=32;
static D beats=0;

// Each group covers 16 pairs on each of 16 ports. Include all eight phases and a repeat in the next row,
// the append groups in layers 0 and 79 and both ends of the output table.
static constexpr std::array<U,16> retired{
    0,1,2,3,4,5,6,7,8,9,10,11,134,10799,10800,10925
};
static U corrected_row(const Record& r) {
    if (!r.op || r.op==3) return r.row;
    U group=r.row*8+r.tier+(r.pair>=16?4:0);
    for(U j=0;j<retired.size();++j)
        if(retired[j]==group) return 1440+j;
    return r.row;
}
static U encoding(U i) {
    U group=retired.at(i);
    U bits=(group%4)*4096+(group/4%2)*2048+group/8;
    U parity=0;
    for(U n=bits;n;n>>=1) parity^=n&1u;
    return bits+parity*16384;
}
static U retired_beats, write_beats, seen;

static void monitor() {
    U position=simulated%16;
    Record rec=history[position];
    U op=rec.op;
    check(!dut.collision && !dut.error);
    const auto& incoming=history[(position+13)%16];
    check(dut.replaced==(corrected_row(incoming)!=incoming.row));
    check(dut.activate==(op==1?15u:0u));
    check(dut.refresh==(op==3?15u:0u));
    check((dut.delivered>>39)==(rec.packet>>39));
    if (rec.packet>>39) check(dut.delivered==rec.packet);
    if (op!=0) {
        check(beat==32 && dut.tier==rec.tier && dut.intended==rec.row);
        check(dut.line==corrected_row(rec));
        if (op==1 || op==3) {
            check(dut.bank==(rec.pair&16u));
        } else {
            moving=rec;
            beat=0;
        }
    }
    check(dut.receive_data==((beat<32 && moving.op==2)?15u:0u));
    check(dut.send_data==((beat<32 && moving.op==4)?15u:0u));
    check(dut.openings==(op==1?1u<<rec.tier:0u));
    check(dut.restores==(op==3?1u<<rec.tier:0u));
    check(dut.readers==(beat<32 && moving.op==2?1u<<moving.tier:0u));
    check(dut.writers==(beat<32 && moving.op==4?1u<<moving.tier:0u));
    if(op || beat<32) {
        const auto &active=beat<32?moving:rec;
        U row=corrected_row(active);
        U code=row+1456*(active.pair>>4);
        check(dut.phase_code==code/266);
        check(dut.local_word==code%266);
        check((dut.local_word&1)==(corrected_row(active)&1));
    }
    if (beat<32) {
        check(dut.bank==moving.pair+(beat/16)*32);
        check(dut.column==beat%16 && dut.slot==moving.slot);
        check(dut.tier==moving.tier && dut.intended==moving.row);
        check(dut.line==corrected_row(moving));
        if(dut.line!=moving.row) {
            seen|=1u<<(dut.line-1440);
            ++retired_beats;
            if (moving.op==4) ++write_beats;
        }
        ++beat;
        ++beats;
    }
    D payload=(D(dut.consume)<<39) | (D(dut.source)<<30) | (D(dut.pages)<<23)
             | (D(dut.unit_id)<<19) | (D(dut.packet)<<7) | dut.clocks;
    history[position]={dut.op,dut.plane,dut.row,dut.pair_no,dut.destination,payload};
}

static Ram writer, reader;
static void step() {
    dut.clk=0;
    dut.writer_word=writer.get();
    dut.reader_word=reader.get();
    dut.eval();
    if(!dut.reset)writer.latch(dut.wa,dut.wr_req);
    if(!dut.reset)reader.latch(dut.ra,dut.rd_req);
    dut.clk=1;
    dut.eval();
    if (!dut.reset) monitor();
    ++simulated;
    check(!dut.fault);
}
static U at(D word) { return (word>>45)&262143u; }

struct Entry { U span, wp, rp; };
static Entry programs[2];

static void trace(U i) {
    index_no=i;
    U head=i==80;
    Entry a=programs[head];
    U end=head?image.size():programs[1].wp;
    U w=a.wp,r=a.rp;
    writer.setup(w,r);
    reader.setup(r,end);
    dut.writer_pc=w;
    dut.reader_pc=r;
    dut.row_base=i*135/8;
    U base=(i*135)%8;
    dut.phase=(base/4)*8+base%4;
    dut.prepare=1;
    step();
    dut.prepare=0;
    for(U j=0;j<8;++j) step();
    dut.start=1;
    step();
    dut.start=0;
    step();
    check(!dut.op && !dut.consume);
    U count=0,append=0,pages=0,issued=0,refr=0;
    for(cycle=0;cycle<a.span;++cycle) {
        step();
        check(dut.stamp==cycle);
        bool wr=w<a.rp && at(image[w])==cycle;
        bool rd=r<end && at(image[r])==cycle;
        check((dut.op!=0)==wr && rd==(dut.consume!=0));
        if(wr) {
            D word=image[w++];
            ++writes;
            check(dut.op==(word&7u) && dut.write_mask==65535u);
            if (dut.op==3) {
                check(!head && dut.row==(fresh/8)%1456);
                check(dut.plane==(fresh/2)%4 && dut.pair_no==(fresh%2)*16);
                ++fresh;
                ++refr;
            } else {
                U pos=i*2160+count+append;
                U group=pos/16;
                check(dut.row==group/8 && dut.plane==group%4);
                check(dut.pair_no==pos%16+16*((group/4)%2));
                check(dut.destination==((word>>22)&31u));
                if(dut.op==2) {
                    check(dut.destination==count%16);
                    ++count;
                } else if(dut.op==4) {
                    check(!head && dut.destination==append && count==2145);
                    ++append;
                } else check(dut.op==1);
            }
        }
        if(rd) {
            D word=image[r++];
            ++reads;
            check(dut.source==pages%256 && dut.packet==issued);
            check(dut.pages==((word>>9)&127u) && dut.clocks==((word>>32)&127u));
            U stop=extra?657:673;
            U fn=head?6:(issued>=1)+(issued>=257)+(issued>=513)+(issued>=stop)+(issued>=stop+1024);
            check(dut.unit_id==fn);
            ++issued;
            pages+=dut.pages;
        }
    }
    check(w==a.rp && r==end && dut.finished);
    check(issued==(head?(extra?2176:2304):(extra?2185:2257)) && count==(head?2008:2145));
    check(append==(head?0:2) && refr==(head?0:2*refreshes));
    check(pages==16*count);
    for (U k=0;k<16;++k) step();
    check(beat==32);
}

int main(int argc, char** argv) {
    check(argc==3 && (std::string(argv[1])=="14" || std::string(argv[1])=="15"));
    extra=std::string(argv[1])=="15";
    refreshes=std::stoul(argv[2]);
    check(refreshes==37 || refreshes==49);
    U n;
    check(bool(std::cin>>n) && n<=16384 && n>0);
    image.resize(n);
    for(D& x:image) check(bool(std::cin>>x));
    for(auto& a:programs) check(bool(std::cin>>a.span>>a.wp>>a.rp));
    for(U k=0;k<2;k++) {
        auto [span,w,r]=programs[k];
        U end=k?n:programs[1].wp;
        check(w<r && r<end && end<=n && span<262143);
        for(U i=w;i<r;i++) writer.add(i);
        for(U i=r;i<end;i++) reader.add(i);
    }
    dut.reset=1;
    dut.epoch_reset=1;
    dut.lock=dut.load=dut.entry=0;
    step();step();
    dut.reset=0;
    dut.epoch_reset=0;
    dut.load=1;
    for(U pass=0;pass<2;++pass) {
        for(U i=0;i<16;++i) {
            if(pass) check(dut.readback==encoding(i));
            dut.entry=encoding(i);
            step();
        }
    }
    check(!dut.locked);
    dut.load=0;
    dut.lock=1;
    step();
    dut.lock=0;
    step();
    check(dut.locked && !dut.error);
    D setup=simulated;
    for(U token=0;token<2;token++)
        for(U i=0;i<=80;i++) trace(i);
    check(fresh==320*refreshes);
    check(reads==2*(extra?(80*2185+2176):(80*2257+2304)));
    check(writes==2*(80*(2285+2*refreshes)+(extra?2144:2134)));
    check(beats==2*32*(80*2147+2008));
    check(seen==65535 && write_beats==2*32*4);
    check(retired_beats==2*32*(12*16+2*3+16+8));
    std::cout<<"PASS setup "<<setup<<" clocks "<<(simulated-setup)<<" writes "<<writes<<" reads "<<reads
        <<" refresh "<<fresh<<" groups "<<11648<<" beats "<<beats<<" redirected "<<retired_beats<<"\n";
    dut.final();
}
