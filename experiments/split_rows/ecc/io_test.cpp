// Write and read real encoded pages in a behavioral storage model.
// Drive the intended address two clocks ahead, with no stalls within a burst.
#include "Vmemory_io.h"
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>

using Payload = std::array<uint32_t,32>;
struct Word {
    Payload data;
    unsigned check;
};
using Page = std::array<Word,32>;
struct Flags {
    bool corrected, poison;
};
struct Request {
    unsigned page, beat;
    bool read;
    Word input;
};
struct Reply {
    Word word;
    Flags flags;
};
using Batch = std::array<Request,32>;
static Vmemory_io dut;
static unsigned cycles;
static std::mt19937 random_bits(11233);

static void require(bool condition) {
    if (!condition) {
        std::fprintf(stderr,"Page transfer failed at clock %u\n",cycles);
        std::abort();
    }
}

static unsigned page_id(unsigned stack, unsigned port, unsigned plane, unsigned row, unsigned pair) {
    return ((((stack*16+port)*4+plane)*2048+row)*32+pair);
}

// Schedule two clocks of lookahead, eight rising edges to the registered output.
// Each 32-beat burst is full rate. Ignore the warm-up and drain traffic.
static std::array<Reply,32> burst(const Batch& stream) {
    std::array<Reply,32> output{};
    for (unsigned t=0; t<41; ++t) {
        dut.page=t<32 ? stream[t].page : 0;
        dut.beat=t<32 ? stream[t].beat : 0;
        Request request=t>=2 && t<34 ? stream[t-2] : Request{};
        dut.read=request.read;
        for (unsigned j=0; j<32; ++j) dut.payload[j]=request.input.data[j];
        dut.check_in=request.input.check;
        dut.clk=0;
        dut.eval();
        dut.clk=1;
        dut.eval();
        ++cycles;
        if (t<9) continue;
        auto& reply=output[t-9];
        for (unsigned j=0; j<32; ++j) reply.word.data[j]=dut.data_out[j];
        reply.word.check=dut.check_out;
        reply.flags={bool(dut.corrected),bool(dut.poison)};
    }
    return output;
}

static Page store(unsigned id) {
    Batch input{};
    for (unsigned j=0; j<32; ++j) {
        input[j]={id,j,false,{}};
        for (auto& word:input[j].input.data) word=random_bits();
        input[j].input.check=random_bits()&4095;
    }
    auto out=burst(input);
    Page page{};
    for (unsigned j=0; j<32; ++j) {
        require(!out[j].flags.corrected && !out[j].flags.poison);
        require(out[j].word.data==input[j].input.data);
        page[j]=out[j].word;
    }
    return page;
}

static void flip(Word& w, unsigned bit) {
    if (bit<1024) w.data[bit/32]^=1u<<(bit%32);
    else w.check^=1u<<(bit-1024);
}

static void same(const Word& a, const Word& b) {
    require(a.data==b.data && a.check==b.check);
}

static Batch fetch(unsigned id, const Page& page) {
    Batch input{};
    for (unsigned j=0; j<32; ++j) input[j]={id,j,true,page[j]};
    return input;
}

int main() {
    burst({}); // Flush the pipeline, including both selector stages.
    unsigned swaps=0, wrong=0, clean=0, fixed=0, uncorrectable=0;
    for (unsigned test=0; test<16; ++test) {
        const unsigned a=page_id(test%8,test,test%4,(test*727)%1456,2*test);
        const Page p=store(a);
        auto in=fetch(a,p);
        for (auto& reply:burst(in)) {
            require(!reply.flags.corrected && !reply.flags.poison);
            same(reply.word,p[clean%32]);
            ++clean;
        }
        for (unsigned j=0; j<32; ++j) {
            // Include the dedicated check pins as well as ordinary data.
            flip(in[j].input,j<12 ? 1024+j : (test*137+j*31)%1024);
        }
        auto corrected=burst(in);
        for (unsigned j=0; j<32; ++j) {
            require(corrected[j].flags.corrected && !corrected[j].flags.poison);
            same(corrected[j].word,p[j]);
            ++fixed;
            flip(in[j].input,j<12 ? j : (test*137+j*31+1)%1024);
        }
        for (auto& reply:burst(in)) {
            require(!reply.flags.corrected && reply.flags.poison);
            ++uncorrectable;
        }
        for (unsigned x=0; x<32; ++x) for (unsigned y=x+1; y<32; ++y) {
            auto mixed=fetch(a,p);
            mixed[x].input=p[y];
            mixed[y].input=p[x];
            auto out=burst(mixed);
            for (unsigned j=0; j<32; ++j) {
                require(!out[j].flags.corrected);
                require(out[j].flags.poison==(j==x || j==y));
                same(out[j].word,mixed[j].input);
            }
            ++swaps;
        }
        // Serve a valid word and its stored checks at a different destination.
        for (unsigned i=0; i<128; ++i) {
            unsigned stack=random_bits()%8;
            unsigned port=random_bits()%16;
            unsigned plane=random_bits()%4;
            unsigned row=random_bits()%1456;
            unsigned b=page_id(stack,port,plane,row,random_bits()%32);
            if (a==b) b^=1u;
            auto out=burst(fetch(b,p));
            unsigned alarms=0;
            for (unsigned j=0; j<32; ++j) {
                require(!out[j].flags.corrected);
                same(out[j].word,p[j]);
                if (out[j].flags.poison && j<6) ++alarms;
            }
            require(alarms!=0);
            ++wrong;
        }
    }
    dut.final();
    require(clean==512 && fixed==512 && uncorrectable==512 && swaps==7936 && wrong==2048);
    std::printf("PASS %u clocks, %u clean, %u corrected, %u doubles, %u swaps, %u wrong pages\n",
                cycles,clean,fixed,uncorrectable,swaps,wrong);
}
