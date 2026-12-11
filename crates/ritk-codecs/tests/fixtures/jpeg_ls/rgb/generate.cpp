#include <charls/charls.h>
#include <fstream>
#include <string>
#include <vector>
#include <cstdint>
static constexpr int W=13,H=9;
template<class T> void generate(int bits,int near,int ilv,const std::string &path,int offset=0){
    std::vector<T> samples(W*H*3);
    for (int y=0;y<H;++y) for(int x=0;x<W;++x) for(int c=0;c<3;++c){
        int p=y*W+x;
        int i=ilv==0 ? c*W*H+p : 3*p+c;
        samples[i]=x<4 && y<3 ? 0 : ((31*x+43*y+701*c+(x^y)*(c+1)*19)*(bits==16 ? 249 : 1)+offset)&((1<<bits)-1);
    }
    charls::jpegls_encoder enc;
    enc.frame_info({W,H,bits,3}).interleave_mode(static_cast<charls::interleave_mode>(ilv)).near_lossless(near);
    std::vector<uint8_t> encoded(enc.estimated_destination_size());
    enc.destination(encoded);
    encoded.resize(enc.encode(samples));
    std::ofstream(path+".jls",std::ios::binary).write(reinterpret_cast<const char*>(encoded.data()), encoded.size());
    std::vector<T> decoded(samples.size());
    charls::jpegls_decoder dec(encoded,true);
    dec.decode(decoded);
    std::ofstream raw(path+".rgb16le",std::ios::binary);
    for(int p=0;p<W*H;++p) for(int c=0;c<3;++c){
        unsigned v=decoded[ilv==0 ? c*W*H+p : 3*p+c];
        if(near==0 && v!=samples[ilv==0 ? c*W*H+p : 3*p+c]) throw 1;
        raw.put(v&255); raw.put(v>>8);
    }
}
int main(int argc,char** argv){
    if (argc != 2) return 1;
    for(int mode=0;mode<3;++mode){
        generate<uint8_t>(8,0,mode,std::string(argv[1])+"/rgb8-mode"+std::to_string(mode));
        generate<uint16_t>(12,2,mode,std::string(argv[1])+"/rgb12-near2-mode"+std::to_string(mode));
        generate<uint16_t>(16,0,mode,std::string(argv[1])+"/rgb16-mode"+std::to_string(mode));
    }
    generate<uint8_t>(8,0,2,std::string(argv[1])+"/rgb8-mode2-second",23);
    generate<uint8_t>(8,100,1,std::string(argv[1])+"/rgb8-near100-mode1");

}
