#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "llama.h"
#include "nlohmann/json.hpp"
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <vector>

using json = nlohmann::json;
namespace fs = std::filesystem;
using byte_buffer = std::vector<char>;
static constexpr int D = 128, H = 16, KV = 4, capacity = 8192;
static fs::path output;
static ggml_backend_t backend;

static byte_buffer read(const fs::path & path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error(path.string());
    return byte_buffer(std::istreambuf_iterator<char>(f), {});
}
static void write(const fs::path & path, const void * data, size_t size) {
    std::ofstream out(path, std::ios::binary);
    out.write(static_cast<const char *>(data), size);
    if (!out) throw std::runtime_error(path.string());
}
static void upload(ggml_tensor * t, const fs::path & path) {
    byte_buffer bytes = read(path);
    if (bytes.size() != ggml_nbytes(t)) throw std::runtime_error(path.string() + " size");
    ggml_backend_tensor_set(t, bytes.data(), 0, bytes.size());
}
static void dump(ggml_tensor * t, const fs::path & path) {
    byte_buffer bytes(ggml_nbytes(t));
    ggml_backend_tensor_get(t, bytes.data(), 0, bytes.size());
    write(path, bytes.data(), bytes.size());
}
static void compute(ggml_cgraph * g) {
    if (ggml_backend_graph_compute(backend, g) != GGML_STATUS_SUCCESS) throw std::runtime_error("compute");
    ggml_backend_synchronize(backend);
}
static void maps() {
    std::ifstream f("/proc/self/maps");
    std::ofstream(output / "maps.txt") << f.rdbuf();
}
static void sage(const json & steps, const fs::path & inputs, std::string negative) {
    auto * base = ggml_init({1024*1024, nullptr, true});
    auto * keys = ggml_new_tensor_3d(base, GGML_TYPE_Q8_0, D, KV, capacity);
    auto * values = ggml_new_tensor_3d(base, GGML_TYPE_F16, capacity, D, KV);
    auto primary = ggml_backend_alloc_ctx_tensors(base, backend);
    for (auto & step : steps) {
        int nk=step.at("nk"), nq=step.at("nq"), epoch=step.at("epoch"), layer=step.at("layer");
        std::string name=step.at("name");
        auto dir=inputs/name;
        auto * ctx = ggml_init({1024*1024, nullptr, true});
        auto * k = ggml_view_3d(ctx, keys, D,nk,KV,keys->nb[2],keys->nb[1],0);
        auto * v = ggml_view_3d(ctx, values, nk,D,KV,values->nb[1],values->nb[2],0);
        auto * q0 = ggml_new_tensor_3d(ctx,GGML_TYPE_F32,D,H,nq);
        auto * q = ggml_permute(ctx,q0,0,2,1,3);
        auto * p = ggml_new_tensor_3d(ctx,GGML_TYPE_F32,nk,nq,H);
        auto * m = ggml_new_tensor_2d(ctx,GGML_TYPE_F32,nk,nq);
        auto * qk=ggml_mul_mat(ctx,k,q);
        auto * pv=ggml_mul_mat(ctx,v,p);
        for (auto * t : {qk,pv}) {
            t->op_params[1] = t==qk ? 0x5245514b : 0x52455056;
            float scale=1.f/std::sqrt(float(D));
            std::memcpy(&t->op_params[2],&scale,4);
            t->op_params[4]=epoch;
            t->op_params[6]=negative=="layout" && t==pv ? 0 : 2;
            t->op_params[7]=layer+1;
            t->src[2]=m;
        }
        auto * graph=ggml_new_graph(ctx);
        ggml_build_forward_expand(graph,qk);
        ggml_build_forward_expand(graph,pv);
        auto buf=ggml_backend_alloc_ctx_tensors(ctx,backend);
        auto kb=read(dir/"k.q8"), vb=read(dir/"v.f16");
        GGML_ASSERT(kb.size()==size_t(nk)*keys->nb[2] && vb.size()==size_t(nk)*2*D*KV);
        ggml_backend_tensor_set(keys,kb.data(),0,kb.size());
        for(int row=0;row<D*KV;++row)
            ggml_backend_tensor_set(values,vb.data()+row*nk*2,row*capacity*2,nk*2);
        upload(q0,dir/"q.f32"); upload(p,dir/"p.f32"); upload(m,dir/"mask.f32");
        std::cerr<<"SUBMIT "<<name<<" epoch="<<epoch<<" layer="<<layer<<" k="<<k->data
                 <<" v="<<v->data<<" K/Q/V strides ";
        for(auto * t : {k,q,v}) for(size_t s : t->nb) std::cerr<<s<<" ";
        std::cerr<<std::endl;
        compute(graph);
        dump(qk,output/(name+".qk")); dump(pv,output/(name+".pv"));
        ggml_backend_buffer_free(buf); ggml_free(ctx);
    }
    ggml_backend_buffer_free(primary); ggml_free(base);
}

static void gemm(int k,int rows,int n,int channels,int stride) {
    auto * ctx=ggml_init({1024*1024,nullptr,true});
    auto * w = channels ? ggml_new_tensor_3d(ctx,GGML_TYPE_BF16,3,channels,rows)
                       : ggml_new_tensor_2d(ctx,GGML_TYPE_BF16,k,rows);
    auto * x = channels ? ggml_new_tensor_2d(ctx,GGML_TYPE_F32,n*stride,channels)
                       : ggml_new_tensor_2d(ctx,GGML_TYPE_F32,k,n);
    ggml_tensor * a = x;
    ggml_tensor * weight = w;
    if(channels) {
        auto * col=ggml_im2col(ctx,w,x,stride,0,1,0,1,0,false,GGML_TYPE_F32);
        a=ggml_reshape_2d(ctx,col,k,n);
        weight=ggml_reshape_2d(ctx,w,k,rows);
    }
    auto * dot=ggml_mul_mat(ctx,weight,a);
    auto * boundary=ggml_cast(ctx,ggml_cast(ctx,dot,GGML_TYPE_BF16),GGML_TYPE_F32);
    auto * graph=ggml_new_graph(ctx);
    ggml_build_forward_expand(graph,boundary);
    auto buf=ggml_backend_alloc_ctx_tensors(ctx,backend);
    // Dot = 1 + 63/256. Each small add ties or rounds down in sequential BF16.
    std::vector<uint16_t> weights(k*rows,0);
    for(int i=0;i<64;++i) weights[i] = i==0 ? 0x3f80 : 0x3b80;
    std::vector<float> input(ggml_nelements(x),1.f);
    ggml_backend_tensor_set(w,weights.data(),0,ggml_nbytes(w));
    ggml_backend_tensor_set(x,input.data(),0,ggml_nbytes(x));
    compute(graph);
    dump(dot,output/"dot.f32"); dump(boundary,output/"boundary.f32");
    dump(w,output/"w.bf16"); dump(x,output/"x.f32");
    ggml_backend_buffer_free(buf); ggml_free(ctx);
}
static void model(const char * file) {
    llama_backend_init();
    auto mp=llama_model_default_params(); mp.n_gpu_layers=99;
    auto * mdl=llama_model_load_from_file(file,mp); GGML_ASSERT(mdl);
    auto cp=llama_context_default_params(); cp.n_ctx=512; cp.n_batch=128; cp.n_ubatch=128;
    cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.cb_eval=[](ggml_tensor * t, bool ask, void *) {
        if (ask && t->op==GGML_OP_MUL_MAT && (t->op_params[1]==0x5245514b || t->op_params[1]==0x52455056)) {
            const uint64_t epoch=uint32_t(t->op_params[4]) | (uint64_t(uint32_t(t->op_params[5]))<<32);
            std::cerr<<"META "<<(t->op_params[1]==0x5245514b ? "K" : "V")<<" layer="<<t->op_params[7]-1
                     <<" epoch="<<epoch<<" data="<<t->src[0]->data<<" nk="
                     <<(t->op_params[1]==0x5245514b ? t->src[0]->ne[1] : t->src[0]->ne[0])<<"\n";
        }
        return false;
    };
    auto * ctx=llama_init_from_model(mdl,cp); GGML_ASSERT(ctx);
    for(int phase=0;phase<3;++phase) {
        if(phase) llama_memory_clear(llama_get_memory(ctx),true);
        for(int chunk=0;chunk<2;++chunk) {
            std::cerr<<"PHASE "<<phase<<" "<<chunk<<std::endl;
            std::vector<llama_token> tokens(32);
            for(int i=0;i<32;++i) tokens[i]=1000+(phase==1?357:0)+i+32*chunk;
            auto batch=llama_batch_get_one(tokens.data(),32);
            GGML_ASSERT(llama_decode(ctx,batch)==0);
            const auto stem=std::to_string(phase)+"-"+std::to_string(chunk);
            write(output/(stem+".tokens"),tokens.data(),tokens.size()*sizeof(llama_token));
            write(output/(stem+".logits"),llama_get_logits_ith(ctx,-1),
                  sizeof(float)*llama_vocab_n_tokens(llama_model_get_vocab(mdl)));
        }
    }
    maps(); llama_free(ctx); llama_model_free(mdl); llama_backend_free();
}
int main(int argc,char ** argv) {
    if(argc<4) return 2;
    output=argv[1]; fs::create_directories(output);
    backend=ggml_backend_cuda_init(0); GGML_ASSERT(backend);
    std::string task=argv[2];
    if(task=="sage") {
        fs::path plan=argv[3]; std::ifstream f(plan);
        sage(json::parse(f),plan.parent_path(),argc>4?argv[4]:"");
    } else if(task=="gemm" && argc==8) {
        gemm(std::stoi(argv[3]),std::stoi(argv[4]),std::stoi(argv[5]),std::stoi(argv[6]),std::stoi(argv[7]));
    } else if(task=="model") model(argv[3]);
    else return 2;
    maps(); ggml_backend_free(backend);
}

