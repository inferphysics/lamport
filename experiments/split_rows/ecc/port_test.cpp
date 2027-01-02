// Independent parity columns, no implementation-specific partial reductions.
// Mix encodes and decodes. Exercise all singles and doubles including the address.
#include "Vprotect.h"
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <random>

using Payload = std::array<uint32_t,32>;
static Vprotect dut;
static unsigned cycles;
static std::mt19937 rng(2407);
struct Result {
    Payload data;
    unsigned check;
    bool corrected, poison;
};
static std::deque<Result> expected;

static unsigned encode(const Payload& data) {
    unsigned parity = 0;
    for (unsigned k=0; k<32; ++k) {
        for (uint32_t v=data[k]; v; v&=v-1) {
            unsigned j=32*k+__builtin_ctz(v);
            unsigned h=j ? 2048u+1024u*__builtin_parity(j)+j : 7u;
            if ((j>=352 && j<=354) || ((j&543)==543 && j!=895))
                h=1024u+(j^(16u*__builtin_parity(j)));
            parity^=h;
        }
    }
    return parity;
}

static void fail() {
    std::fprintf(stderr,"protect failed at edge %u\n",cycles);
    std::abort();
}

static unsigned tag(unsigned address) {
    unsigned bits = 0;
    for (int j=0; j<30; ++j) if ((address>>j)&1u)
        bits ^= (1u<<(j%3)) | (8u<<(j/3%3)) | (64u<<(j/9));
    return bits;
}

static void step(Payload data, unsigned check, bool read, int i=-1, int j=-1, int z=-1) {
    // All 30 inputs vary freely here. page_test.cpp checks the upstream permutation.
    unsigned address=rng()&0x3fffffffu;
    check ^= tag(address);
    const bool bad = j>=0 || i>=1036;
    Result want{data,check,read && !bad && i>=0,read && bad};
    if (!read) check=rng()&4095u;
    for (int k : {i,j,z}) if (k>=0) {
        if (k<1024) data[k/32]^=1u<<(k%32);
        else if (k<1036) check^=1u<<(k-1024);
        else address^=1u<<(k-1036);
    }
    if (bad) {
        // Detected words are untrusted. Also require the pins to hold
        // the uncorrected values rather than silently flip a third bit.
        want.data=data;
        want.check=check;
    }
    expected.push_back(want);
    for (int k=0; k<32; ++k) dut.payload[k]=data[k];
    dut.check_in=check;
    dut.location=address;
    dut.read=read;
    dut.clk=0; dut.eval(); dut.clk=1; dut.eval();
    ++cycles;
    if (expected.size()==8) {
        const auto& out=expected.front();
        if (dut.poison!=out.poison || dut.corrected!=out.corrected ||
            dut.check_out!=out.check) fail();
        for (int k=0; k<32; ++k) if (dut.data_out[k]!=out.data[k]) fail();
        expected.pop_front();
    }
}

int main(int argc, char** argv) {
    Verilated::commandArgs(argc,argv);
    bool all=argc==1;
    for (int k=0; k<8; ++k) step({},0,false);
    for (unsigned v : {0u,~0u,0xaaaaaaaau,0x55555555u}) {
        Payload data{}; data.fill(v);
        step(data,encode(data),false);
        step(data,encode(data),true);
    }
    for (int i=0; i<1024; ++i) {
        Payload d{};
        d[i/32]=1u<<(i%32);
        step(d,encode(d),false);
        step(d,encode(d),true);
    }
    Payload data{};
    unsigned doubles=0, check=0;
    for (int i=0; i<1066; ++i) {
        for (auto& w:data) w=rng();
        check=encode(data);
        step(data,check,true,i);
        for (int j=i+1; j<1066; ++j) {
            if (!all && j!=i+1 && j!=1065 && (i+j)%257!=0) continue;
            step(data,check,true,i,j);
            ++doubles;
        }
    }
    // Every triple possible on a single physical x line. Use an
    // independent table of logical group numbers for all skip codes.
    unsigned triples=0;
    for (int m=0; m<16; ++m) {
        int a=32*m, b=512+a;
        step(data,check,true,a==0 ? 4 : a,a+31,b+31);
        step(data,check,true,a==0 ? 4 : a,b+12,b+31);
        triples+=2;
        if (m<12) {
            step(data,check,true,a==0 ? 4 : a,b+12,1024+m);
            step(data,check,true,a+1,b+12,1024+m);
            step(data,check,true,a+1,b+13,1024+m);
            triples+=3;
        }
    }
    if (triples!=68) fail();
    for (int t=0; t<8192; ++t) {
        for (auto& w:data) w=rng();
        check=encode(data);
        unsigned i=rng()%1036, j=(i+1+rng()%1035)%1036;
        switch (rng()%4) {
            case 0: step(data,check,false); break;
            case 1: step(data,check,true); break;
            case 2: step(data,check,true,i); break;
            default: step(data,check,true,i,j);
        }
    }
    for (int k=0; k<7; ++k) step({},0,false);
    if (all && doubles!=567645) fail();
    std::printf("PASS %u clocks, 1024 basis, 1036 corrected, 30 address alarms, %u double, 68 triples, 8192 mixed\n",
                cycles,doubles);
    dut.final();
}
