// Fold the 64 columns in time to keep simulator build and memory costs down.
// Replay the exact eastbound data from the previous 2-column strip.
#include "Vstrip.h"
#include "Vrotate_ports.h"
#include "Vstagger.h"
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
static Vstrip chip("strip");
static Vrotate_ports turn("turn");
static Vstagger aligner("aligner");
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
    U shift=0;
};
using Word=std::array<U,4>;
using Top=std::array<std::uint64_t,32>;
using Matrix=std::vector<std::vector<U>>;

// Reuse one physical rotator in time for each byte, one alignment block for
// each eight-column group and one strip for each pair. Preserve edge order.
// The SRAM and long-haul registers contribute their specified fixed delays.
static std::vector<Top> steer(const Matrix& b,int n,int span,int last,
                              const std::vector<int>& at,bool second) {
    std::vector<Top> top(last+1);
    std::vector<int> pos(span+1,-1);
    for (int p=0;p<int(at.size());p++) pos[at[p]]=p;
    const int ticks=(span+1)/2;
    for (int path=0;path<n;path++) {
        // Dense waves of thirteen. For attention exercise both products.
        const int lane=n==1 ? 9 : (3+4*int(second)+4*path)%16;
        for (int slice=0;slice<8;slice++) {
            std::vector<Word> words(ticks);
            std::vector<bool> used(ticks);
            for (int byte=0;byte<16;byte++) {
                for (int t=0;t<ticks+3;t++) {
                    const int p=t<ticks ? pos[2*t] : -1;
                    const int i=t<ticks ? pos[2*t+byte/8] : -1;
                    const int offset=n==1 && p>=0 ? (1+13*(p/64))%16 : 0;
                    if (t<ticks) used[t]=p>=0;
                    // Unknown or unselected ports carry unrelated bytes.
                    for (int j=0;j<4;j++)
                        turn.data[j]=0x975b1123u*(t+4*j+byte+1);
                    turn.start=offset;
                    if (p>=0) {
                        int port=(lane+offset)%16;
                        int bit=8*(port%4);
                        U x=i<0 ? 0 : b[64*path+8*slice+byte%8][i];
                        turn.data[port/4]=(turn.data[port/4]&~(255u<<bit))|(x<<bit);
                    }
                    turn.clk=0;turn.eval();
                    turn.clk=1;turn.eval();
                    if (t>=3) {
                        U x=turn.result[lane/4]>>(8*(lane%4));
                        words[t-3][byte/4] |= (x&255)<<(8*(byte%4));
                    }
                }
            }
            // Slice s starts 4s ns later. The local pipe supplies the
            // other zero to seven edges. Flush stale values between uses.
            for (int u=-8;u<=last-8*slice;u++) {
                int t=u<0 ? -1 : u/2;
                bool ready=t>=0 && t<ticks;
                for (int j=0;j<4;j++) aligner.both[j]=ready ? words[t][j] : 0;
                aligner.used=ready && used[t];
                aligner.odd=u&1;
                aligner.clk=0;aligner.eval();
                aligner.clk=1;aligner.eval();
                if (u<0) continue;
                for (int j=0;j<4;j++) {
                    auto pair=(std::uint64_t(aligner.aligned)>>(16*j))&65535;
                    top[u+8*slice][4*slice+j] |= pair<<(16*path);
                }
            }
        }
    }
    return top;
}
// Disturb every accumulator and its pipeline first, then drive a
// column of zeros down the chain. Mirror the job change preamble.
// In a panel give the last column 63 more edges for propagation.
static void prime() {
    chip.scale_even=chip.scale_odd=0;
    for(int t=0;t<144;t++) {
        chip.clk=chip.even_clk=chip.odd_clk=0;
        chip.shift=t>=72 && t<104;
        chip.top=t<72 ? 0x3838383838383838ULL : 0;
        for(int i=0;i<8;i++)chip.left[i]=t<72 ? 0x38383838u : 0;
        chip.eval();
        chip.clk=1; chip.even_clk=!(t&1); chip.odd_clk=t&1;
        chip.eval();
    }
}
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
        for(int p=0;p<k;p++)
            stream[lag+at[p]].data[i/4] |= a[i][p] << (8*(i%4));
    }
    for(int u=0;u<32;u++) stream[base-7+2*u].shift=0xffffffffu;
    auto driven=steer(b,n,span,last,at,gaps);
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
        prime();
        Frame previous{},wire{};
        for(int t=0;t<=last;t++) {
            chip.clk=chip.even_clk=chip.odd_clk=0;
            chip.top=driven[t][c/2];
            check(U(up[t]),U(chip.top),c,-4,t);
            check(U(up[t]>>32),U(chip.top>>32),c,-5,t);
            chip.shift=stream[t].shift==0xffffffffu;
            for (int i=0;i<8;i++) chip.left[i]=stream[t].data[i];
            int edge=t-base-c;
            int row=31-(edge/2);
            chip.scale_even=chip.scale_odd=(row<0||row>=32) ? 0:(sc[row]&255);
            chip.eval();
            chip.clk=1;chip.even_clk=!(t&1);chip.odd_clk=t&1;
            chip.eval();
            Frame out;
            out.shift=chip.next_shift;
            for(int i=0;i<8;i++) {
                out.data[i]=chip.east[i];
                if(t) check(previous.data[i],out.data[i],c,-1,t);
            }
            if(t) {
                check(previous.shift,out.shift,c,-2,t);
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
// A second fixture streams overlapping waves through the same datapath.
// Capture the mask on the even output. The odd output completes each pair.
struct Tile {
    U cells[32][64]{};
    U valid[63]{}, selected[32]{};
    U oracle[32][64]{};
    void put(int cycle,int c,int row,U hand,U want) {
        const int t=cycle/2;
        if(t<0 || t>=63 || (cycle&1)!=(c&1))std::abort();
        int pair=c/2;
        check(31+pair-row,t,c,row,t);
        if(!(c&1)) {
            const U lane=1u<<pair;
            check(0,selected[t%32]&lane,c,row,t);
            selected[t%32]|=lane;
            valid[t]|=lane;
        }
        cells[t%32][c]=hand;
        oracle[row][c]=want;
    }
    int audit(int skew) const {
        int errors=0;
        for(int t=0;t<63;t++) {
            for(int i=0;i<32;i++)
                check(i<=t && t<i+32,(valid[t]>>i)&1,i,0,t);
        }
        for(int word=0;word<32;word++){
            check(~0u,selected[word],0,0,word);
            for(int c=0;c<64;c++){
                int row=(31+(c/2)*skew-word)&31;
                errors+=(cells[word][c]!=oracle[row][c]);
            }
        }
        return errors;
    }
};
struct Wave {
    int start, span, base, k;
    int scale[32]{};
};
static int mismatches;
static void consecutive(const std::vector<int>& depths, int gap, bool pauses) {
    int k=0;
    for(int d:depths)k+=d;
    Matrix a(32,std::vector<U>(k)), b(64,std::vector<U>(k));
    for(auto& r:a)for(auto& x:r)x=draw();
    for(auto& r:b)for(auto& x:r)x=draw();
    int cursor=0,p=0;
    std::vector<int> at(k);
    std::vector<Wave> waves;
    for(int depth:depths) {
        Wave w{};
        w.start=cursor;w.k=depth;
        for(auto &v:w.scale)v=int(rng()%129)-64;
        for(int x=0;x<depth;x++){
            if(pauses && x && x%64==0)cursor+=2*(rng()%105);
            at[p++]=cursor++;
        }
        w.span=cursor-w.start;
        w.base=(cursor+43)&~1;
        waves.push_back(w);
        cursor+=gap;
    }
    const int span=at.back()+1;
    const int last=waves.back().base+63+62+30;
    std::vector<Frame> stream(last+1);
    for(int i=0;i<32;i++) {
        int lag=1+i+i/8;
        for(int j=0;j<k;j++)stream[lag+at[j]].data[i/4] |= a[i][j] << (8*(i%4));
    }
    for(auto& w:waves)
        for(int u=0;u<32;u++)stream[w.base-7+2*u].shift=0xffffffffu;
    auto driven=steer(b,1,span,last,at,false);
    chip.new_paths=0;
    std::vector<Tile> tiles(waves.size());
    int bad=0,first_sample=samples;
    int overlap=0;
    for(int c=0;c<64;c+=2){
        std::vector<std::array<std::array<I,32>,2>> sums(waves.size());
        for(int j=0;j<2;j++) {
            int start=0;
            for(int m=0;m<int(waves.size());m++) {
                const Wave& w=waves[m];
                for(int r=start;r<start+w.k;r++) {
                    I val=real8(b[c+j][r]);
                    for(int i=0;i<32;i++)sums[m][j][i]+=real8(a[i][r])*val;
                }
                start+=w.k;
            }
        }
        prime();
        Frame previous{},wire{};
        int cap=0,reply=0,current=0;
        for(int t=0;t<=last;t++) {
            while(cap<int(waves.size()) && t>=waves[cap].base+c+64)cap++;
            while(reply<int(waves.size()) && t>=waves[reply].base+c+30+64)reply++;
            while(current<int(waves.size()) && t>=waves[current].start+waves[current].span)current++;
            chip.clk=chip.even_clk=chip.odd_clk=0;
            chip.top=driven[t][c/2];
            chip.shift=stream[t].shift==0xffffffffu;
            for(int i=0;i<8;i++)chip.left[i]=stream[t].data[i];
            int sample=cap<int(waves.size())?t-waves[cap].base-c:-1;
            chip.scale_even=chip.scale_odd=sample>=0?(waves[cap].scale[31-sample/2]&255):0;
            chip.eval();
            chip.clk=1;chip.even_clk=!(t&1);chip.odd_clk=t&1;
            chip.eval();
            Frame out;
            out.shift=chip.next_shift;
            for (int i=0;i<8;i++) {
                out.data[i]=chip.east[i];
                if(t)check(previous.data[i],out.data[i],c,-1,t);
            }
            if(t) {
                check(previous.shift,out.shift,c,-2,t);
            } else out={};
            previous=stream[t];stream[t]=wire;wire=out;
            const int done=reply<int(waves.size())?t-waves[reply].base-c-30:-1;
            if(done>=0){
                int j=t&1,i=31-done/2;
                U want=to_bits(sums[reply][j][i],waves[reply].scale[i]);
                U got=j?chip.odd_value:chip.even_value;
                if(current>reply && current<int(waves.size()) && t>=waves[current].start)overlap++;
                tiles[reply].put(done+c,c+j,i,got,want);
                if(want!=got){
                    if(gap>=98)check(want,got,c+j,i,t);
                    bad++;
                }
                samples++;
            }
        }
    }
    std::printf("gap=%d groups=%d K=%d stalls=%d checked=%d bad=%d during_next=%d\n",
        gap,int(depths.size()),k,int(pauses),samples-first_sample,bad,overlap);
    if(samples-first_sample!=int(waves.size())*2048)std::abort();
    if(gap<=96 && bad==0)std::abort();
    int wrong=0,flat=0;
    for(const auto &tile:tiles){
        wrong+=tile.audit(1);
        flat+=tile.audit(0);
    }
    if(wrong!=bad || flat<=bad)std::abort();
    std::printf("readback %d mismatches, unskewed control %d\n",wrong,flat);
    mismatches+=bad;
}
int main(){
    for(int k:{128,1024,3584,8192})for(bool gaps:{false,true})test(k,false,gaps);
    for(int k:{1,128})for(bool gaps:{false,true})test(k,true,gaps);
    int original = samples;
    rng.seed(119072);
    for(int gap:{104,100,98,96,94,92,80,72})consecutive({1024,1024,1024},gap,false);
    for(int gap:{104,98}) {
        consecutive({8192,8192},gap,false);
        consecutive({1024,1024,1024,3584,3584,8192},gap,true);
    }
    std::printf("overlap outputs %d, mismatches for short controls %d\n",samples-original,mismatches);
    chip.final();turn.final();aligner.final();
}
