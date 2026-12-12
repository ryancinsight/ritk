#include <charls/jpegls_decoder.hpp>
#include <charls/jpegls_encoder.hpp>
#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

static constexpr uint32_t cols = 13, rows = 9;
static constexpr size_t n = cols * rows;

void generate(const std::string& base, charls::interleave_mode mode, bool singleton_first) {
    std::vector<uint8_t> pair(2*n), single(n), rgb(3*n);
    const size_t pair_first_channel = singleton_first ? 1 : 0;
    const size_t single_channel = singleton_first ? 0 : 2;
    for (size_t y=0; y<rows; ++y) for (size_t x=0; x<cols; ++x) {
        const size_t i=y*cols+x;
        for (size_t c=0; c<3; ++c) {
            const bool flat = (x<4 && y<3) || (c==2 && x<8 && y==4);
            rgb[3*i+c] = flat ? 0 : static_cast<uint8_t>(17*x+43*y+71*c+((x^y)*(c+1)*19));
        }
        pair[2*i] = rgb[3*i+pair_first_channel];
        pair[2*i+1] = rgb[3*i+pair_first_channel+1];
        single[i] = rgb[3*i+single_channel];
    }

    charls::jpegls_encoder encoder;
    encoder.frame_info({cols,rows,8,3});
    std::vector<uint8_t> encoded(encoder.estimated_destination_size());
    encoder.destination(encoded);
    auto paired_scan = [&] { return encoder.interleave_mode(mode).encode_components(pair,2); };
    auto singleton_scan = [&] {
        return encoder.interleave_mode(charls::interleave_mode::none).encode_components(single,1);
    };
    size_t size;
    if (singleton_first) { singleton_scan(); size=paired_scan(); }
    else { paired_scan(); size=singleton_scan(); }
    encoded.resize(size);

    // Decoder writes successive scan groups contiguously; the pair's samples
    // are pixel-interleaved, and the singleton's samples are a single plane.
    const auto both = charls::jpegls_decoder(encoded,true).decode<std::vector<uint8_t>>();
    const uint8_t* pair_out = both.data()+(singleton_first ? n : 0);
    const uint8_t* single_out = both.data()+(singleton_first ? 0 : 2*n);
    if (!std::equal(pair.begin(),pair.end(),pair_out) ||
        !std::equal(single.begin(),single.end(),single_out)) {
        throw std::runtime_error("independent CharLS decode did not match input");
    }
    {
        std::ofstream stream(base+".jls",std::ios::binary);
        stream.write(reinterpret_cast<const char*>(encoded.data()),encoded.size());
    }
    {
        std::ofstream oracle(base+".rgb16le",std::ios::binary);
        for (auto sample:rgb) { oracle.put(static_cast<char>(sample)); oracle.put(0); }
    }
}
int main(int argc,char** argv) {
    if (argc != 2) return 1;
    const std::string d=argv[1];
    for (auto setting : {charls::interleave_mode::line,charls::interleave_mode::sample}) {
        const std::string mode=setting==charls::interleave_mode::line ? "line" : "sample";
        generate(d+"/rgb8-mixed-"+mode+"-then-single",setting,false);
        generate(d+"/rgb8-mixed-single-then-"+mode,setting,true);
    }
}
