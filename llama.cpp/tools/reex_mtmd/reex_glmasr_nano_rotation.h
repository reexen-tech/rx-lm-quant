#pragma once

#include "llama.h"
#include <array>
#include <cmath>
#include <stdexcept>
#include <vector>

// The encoder remains in its original coordinates. Only valid projector
// output rows enter the learned residual basis of the paired text model.
struct glmasr_rotation {
    std::vector<float> signs, cosines, sines;
    static constexpr int width = 2048;
    void load(const llama_model * model) {
        if (!model) return;
        constexpr const char * key = "reex.glmasr.spin.r1";
        const int n = llama_model_meta_val_str(model, key, nullptr, 0);
        if (n < 0) return;
        std::array<char, 2+3*width+1> code{};
        if (n != int(code.size())-1 || llama_model_meta_val_str(model,key,code.data(),code.size()) != n ||
            code[0]!='H' || code[1]!='1' || llama_model_n_embd(model)!=width) {
            throw std::runtime_error("Invalid GLM-ASR SpinQuant R1 metadata");
        }
        for (int j=0; j<width; j++) {
            const char c=code[2+j];
            if (c!='+' && c!='-') throw std::runtime_error("Invalid GLM-ASR R1 sign");
            signs.push_back(c=='+' ? 1.f : -1.f);
        }
        for (int j=0; j<width/2; j++) {
            unsigned v=0;
            for (int t=0; t<4; t++) {
                const char c=code[2+width+4*j+t];
                if (c>='0' && c<='9') v=v*16+c-'0';
                else if (c>='a' && c<='f') v=v*16+c-'a'+10;
                else throw std::runtime_error("Invalid GLM-ASR R1 angle");
            }
            const double radians = v*(6.2831853071795864769/65536.0);
            cosines.push_back(float(std::cos(radians)));
            sines.push_back(float(std::sin(radians)));
        }
    }
    void apply(std::vector<float> & rows) const {
        if (signs.empty()) return;
        if (rows.size()%width) throw std::runtime_error("Mismatched GLM-ASR R1 width");
        const float scale=1.f/std::sqrt(float(width));
        for (size_t i=0; i<rows.size(); i+=width) {
            float * x=rows.data()+i;
            for (int j=0; j<width; j++) x[j]*=signs[j];
            for (int h=1; h<width; h*=2) {
                for (int j=0; j<width; j+=2*h) {
                    for (int l=j; l<j+h; l++) {
                        const float a=x[l], b=x[l+h];
                        x[l]=a+b;
                        x[l+h]=a-b;
                    }
                }
            }
            for (int j=0; j<width/2; j++) {
                const float a=x[j], b=x[j+width/2];
                x[j]=(a*cosines[j]-b*sines[j])*scale;
                x[j+width/2]=(a*sines[j]+b*cosines[j])*scale;
            }
        }
    }
};
