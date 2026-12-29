// Fold the 64 columns in time to keep simulator build and memory costs down.
// Replay the exact eastbound data from the previous 2-column strip.
#include "Vstrip.h"
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
using U=std::uint32_t;
using I=std::int64_t;
using Inputs=std::array<U,8>;
static Vstrip chip;
static std::mt19937_64 rng(119072);
static int samples=0;
static U draw() {
    U v;
    do {v=rng()&255;} while ((v&127)==127);
    return v;
}
static I real8(U code) {
    int e=(code>>3)&15;
    int f=code&7;
    I value=e ? (8+f)<<(e-1) : f;
    return code&128 ? -value : value;
}
static U to_bits(I sum,int scale){
    float f=std::ldexp(static_cast<double>(sum),scale-18);
    U result;
    std::memcpy(&result,&f,4);
    return result;
}
static void check(U want,U seen,int j,int row,int t) {
    if (want!=seen) {
        std::fprintf(stderr,"column %d row %d cycle %d expected %x got %x\n",j,row,t,want,seen);
        std::abort();
    }
}
struct Frame {
    Inputs data{};
    U first=0,shift=0;
};
static void test(int k,bool paths,bool gaps) {
    int n=paths ? 4:1;
    std::vector<std::vector<U>> a(32,std::vector<U>(k));
    std::vector<std::vector<U>> b(64*n,std::vector<U>(k));
    for (auto& r:a) for(auto& x:r) x=draw();
    for (auto& r:b) for(auto& x:r) x=draw();
    int sc[32];
    for(int i=0;i<32;i++) sc[i]=int(rng()%129)-64;
    int span=0;
    std::vector<int> at(k);
    for(int p=0;p<k;p++){
        if(gaps && p && p%64==0) span+=2*(rng()%105);
        at[p]=span++;
    }
    // All 32 results valid on or before the edge immediately preceding the first shift.
    const int base=(span+(paths?8:35)+7+1)&~1;
    const int last=base+63+62+30;
    std::vector<Frame> stream(last+1);
    for(int i=0;i<32;i++){
        int lag=(paths?i%8:i+i/8)+1;
        stream[lag].first |= 1u<<i;
        for(int p=0;p<k;p++)
            stream[lag+at[p]].data[i/4] |= a[i][p] << (8*(i%4));
    }
    for(int u=0;u<32;u++) stream[base-7+2*u].shift=0xffffffffu;
    chip.new_paths=paths;
    for (int c=0;c<64;c+=2) {
        I sums[2][32]={};
        std::vector<std::uint64_t> up(last+1,0);
        for(int j=0;j<2;j++)for(int i=0;i<32;i++){
            int path=paths?i/8:0;
            for(int p=0;p<k;p++) {
                U w=b[64*path+c+j][p];
                sums[j][i]+=real8(a[i][p])*real8(w);
                if(i==8*path) up[at[p]+c+j] |= std::uint64_t(w)<<(16*path+8*j);
            }
        }
        Frame previous{},wire{};
        for(int t=0;t<=last;t++) {
            chip.clk=chip.even_clk=chip.odd_clk=0;
            chip.top=up[t];
            chip.shift=stream[t].shift==0xffffffffu;
            chip.first=stream[t].first;
            for (int i=0;i<8;i++) chip.left[i]=stream[t].data[i];
            int edge=t-base-c;
            int row=31-(edge/2);
            chip.scale_even=chip.scale_odd=(row<0||row>=32) ? 0:(sc[row]&255);
            chip.eval();
            chip.clk=1;chip.even_clk=!(t&1);chip.odd_clk=t&1;
            chip.eval();
            Frame out;
            out.first=chip.next_first;out.shift=chip.next_shift;
            for(int i=0;i<8;i++) {
                out.data[i]=chip.east[i];
                if(t) check(previous.data[i],out.data[i],c,-1,t);
            }
            if(t) {
                check(previous.shift,out.shift,c,-2,t);
                check(previous.first,out.first,c,-3,t);
            } else out={};
            previous=stream[t];stream[t]=wire;wire=out;
            if (edge>=30 && edge<30+64) {
                int j=t&1;
                int i=31-(edge-30)/2;
                check(to_bits(sums[j][i],sc[i]),j?chip.odd_value:chip.even_value,c+j,i,t);
                samples++;
            }
        }
    }
    std::printf("checked %d outputs so far, k=%d, groups=%d, span=%d, last cycle=%d\n",
                samples,k,n,span,last);
}
int main(){
    for(int k:{128,1024,3584,8192})for(bool gaps:{false,true})test(k,false,gaps);
    for(int k:{1,128})for(bool gaps:{false,true})test(k,true,gaps);
    chip.final();
}
