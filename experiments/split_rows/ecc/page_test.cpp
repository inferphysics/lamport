// Exhaust each input basis and both polarities for each selector.
// Compare with an independent description of the inverse permutation.
#include "Vpage_key.h"
#include <array>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

static const std::vector<std::vector<int>> groups{
    {8,17,25,26},{15,24},{2,10,11,19,20,28,29},
    {0,9,18,27},{5,13,14,22,23},{3,12,21}
};

static unsigned expected(unsigned page, unsigned beat) {
    unsigned code=0;
    unsigned k=0;
    for (const auto& g:groups)
        for (unsigned i=0; i<g.size(); ++i)
            code|=((page>>k++)&1u)<<g[(i+(beat&7u))%g.size()];
    for (int j : {6,1,4,7,16}) {
        code|=(beat&1u)<<j;
        beat>>=1;
    }
    return code;
}
int main() {
    Vpage_key dut;
    unsigned last=0, n=0;
    auto step=[&](unsigned p,unsigned b) {
        dut.page=p;
        dut.beat=b;
        dut.clk=0; dut.eval();
        dut.clk=1; dut.eval();
        if (n && dut.location!=last) std::abort();
        ++n;
        last=expected(p,b);
    };
    std::mt19937 rng(217);
    for (unsigned b=0;b<32;++b) {
        step(0,b); step(33554431,b);
        for (unsigned j=0;j<25;++j) {
            step(1u<<j,b);
            step(33554431u^(1u<<j),b);
        }
        for (unsigned i=0;i<1024;++i) step(rng()&33554431,b);
    }
    step(0,0);
    dut.final();
    std::printf("PASS %u page/beat permutations\n",n-1);
}
