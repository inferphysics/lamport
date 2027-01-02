// Build with Verilator --cc --exe --build --top-module dot_check.
// IEEE arithmetic is used only by the independent reference.
#include "Vdot_check.h"
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <random>

using U = std::uint64_t;
using I = std::int64_t;
constexpr U half = 1ULL << 49;
constexpr U mask = 2 * half - 1;
static Vdot_check dut;
static std::mt19937_64 rng(0x77cafe);
static U count = 0;
static U complete_count = 0;
static void require(bool ok, const char* test, U want, U got) {
    if (!ok) {
        std::fprintf(stderr, "cycle %llu %s expected %llx actual %llx\n",
                     (unsigned long long)count, test, (unsigned long long)want,
                     (unsigned long long)got);
        std::abort();
    }
}
static void expect(U a, U b, const char* name) { require(a == b, name, a, b); }
static int finite_code() {
    int x;
    do { x = int(rng() & 255); } while ((x & 127) == 127);
    return x;
}
static I ref8(int x) {
    // Read the fields as floating-point numbers. Scale by the subnormal unit.
    int e = (x >> 3) & 15;
    int m = x & 7;
    expect(0, (x & 127) == 127, "finite");
    double y = e ? std::ldexp(1.0 + m / 8., e - 7) : std::ldexp(m, -9);
    return std::llround(std::ldexp(x & 128 ? -y : y, 9));
}
static std::uint32_t rounded(U a, U b, int exponent) {
    U bits = (a + 2*b) & mask;
    I z = (bits & half) ? I(bits) - I(half * 2) : I(bits);
    float result = static_cast<float>(std::ldexp(static_cast<double>(z), exponent - 18));
    std::uint32_t word;
    std::memcpy(&word, &result, 4);
    return word;
}
static void tick() {
    dut.clk = 0; dut.eval();
    dut.clk = 1; dut.eval();
    ++count;
}
static U residue() { return (dut.aout + 2*dut.bout) & mask; }
static void run(int a, int b, bool shift=false, bool clear=false) {
    struct Job { I x; bool clear; bool drain; };
    static std::deque<Job> pipe;
    static std::deque<U> ref;
    static U sum = 0;
    dut.l = a; dut.u = b; dut.take = shift;
    bool zero = pipe.size()>=7 && pipe.front().clear;
    dut.dra = zero ? 0 : rng() & mask;
    dut.drb = zero ? 0 : rng() & 0x888888888888ULL;
    pipe.push_back({ref8(a) * ref8(b), clear, shift});
    int scale = int(rng() % 129) - 64;
    dut.scale = (unsigned)scale & 255;
    dut.fa = rng() & mask;
    dut.fb = rng() & (half-1);
    if (count % 17 == 0) {
        dut.fa = ((U(1)<<(count%50)) + ((count/17) % 5) - 2) & mask;
        dut.fb = 0;
    }
    ref.push_back(rounded(dut.fa, dut.fb, scale));
    tick();
    expect(a, dut.r, "east");
    expect(b, dut.d, "south");
    expect(shift, dut.new_take, "take");
    if (pipe.size() > 7) {
        auto job = pipe.front(); pipe.pop_front();
        if (job.drain) {
            if (job.clear) expect(0, dut.dra | dut.drb, "zero input");
            expect(dut.dra, dut.aout, "drain 1");
            expect(dut.drb, dut.bout, "drain 2");
            sum = (dut.dra + 2*dut.drb) & mask;
        } else {
            sum = (sum + U(job.x)) & mask;
        }
        expect(sum, residue(), "sum");
        ++complete_count;
    }
    if (ref.size() > 15) {
        expect(ref.front(),dut.fout,"round");
        ref.pop_front();
    }
}
static void tests() {
    // The first update must overwrite unknown state.
    run(0,0,true,true);
    for (int i=0;i<256;i++) for (int j=0;j<256;j++)
        if ((i&127) != 127 && (j&127) != 127) { run(0,0,true,true); run(i,j); }
    for (int sign : {126,254}) {
        run(0,0,true,true);
        for (int k=0;k<8192;++k) run(sign,126);
        run(0,0,true,true);
        for (int k=0;k<8192;++k) run(126,(k&1)?126:254);
    }
    for (int k : {1,2,3,8,64,128,1024,3584,8192}) {
        for (int n=0;n<8;++n) {
            run(0,0,true,true);
            for (int i=0;i<k;++i) run(finite_code(),finite_code());
            for (int i=0;i<64;++i) run(0,0,i%2==0);
        }
    }
    for (int k=0;k<150000;++k) run(finite_code(),finite_code(),k%271==0);
    for (int k=0;k<20;++k) run(0,0,true);
}
static U take_pair(int col) {
    U a=(col ? dut.xa1 : dut.xa0), b=(col ? dut.xb1 : dut.xb0);
    return (a + 2*b)&mask;
}
static void tile(int k, int gap) {
    std::array<std::array<int,8192>,2> x, y;
    U z[2][2] = {};
    for(int i=0;i<2;i++) for(int p=0;p<k;p++) {
        x[i][p]=finite_code();y[i][p]=finite_code();
    }
    for(int i=0;i<2;i++) for(int j=0;j<2;j++) for(int p=0;p<k;p++)
        z[i][j]=(z[i][j]+ref8(x[i][p])*ref8(y[j][p]))&mask;
    // First drive nonzero data, then clear both rows via the drain.
    for(int t=0;t<24;t++) {
        dut.p=dut.q=t<9 ? 0x3838:0;
        dut.move=(t==9 || t==10) ? 3:0;
        tick();
    }
    expect(0,take_pair(0) | take_pair(1),"primed zero");
    int prev_row=0, prev_col=0;
    int all=(k-1)*gap+1;
    for (int t=0;t<=all+7+2*2+4;t++) {
        dut.p=0;dut.q=0;dut.move=0;
        for(int i=0;i<2;i++){
            int u=t-i;
            if(u>=0 && u%gap==0 && u/gap<k) {
                dut.p |= x[i][u/gap]<<(8*i);
                dut.q |= y[i][u/gap]<<(8*i);
            }
        }
        if(t==all+1 || t==all+3) dut.move=3;
        int cur_row=dut.p,cur_col=dut.q;
        tick();
        if(t){expect(prev_row,dut.east,"east 2");expect(prev_col,dut.south,"south 2");}
        prev_row=cur_row;prev_col=cur_col;
        for (int j=0;j<2;j++) {
            if (t==all+7+j) expect(z[1][j],take_pair(j),"lower");
            if (t==all+7+j+1) expect(z[0][j],take_pair(j),"upper");
            if (t==all+7+j+2) expect(z[0][j],take_pair(j),"hold");
            if (t==all+7+j+3) expect(0,take_pair(j),"clear");
        }
    }
}
int main() {
    tests();
    for(int k:{1,2,31,63,64,128,1024,3584,8192}) for(int gap:{1,2,3}) tile(k,gap);
    std::printf("checked %llu lane cycles, %llu roundings and 27 two-by-two products\n",
                (unsigned long long)complete_count,(unsigned long long)(complete_count+7-15));
    dut.final();
}
