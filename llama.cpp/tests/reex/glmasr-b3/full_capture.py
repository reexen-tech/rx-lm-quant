"""Inject readback only into the diagnostic translation unit for the four bounded fixtures."""
def instrument(source):
    start=source.index('constexpr int REEX_SAGE_MAX_D')
    source=source[:start]+r'''
// Bounds match inputs/numeric.json; this DSO is for this suite only.
constexpr int OBS_Q=128, OBS_K=131, OBS_D=128, OBS_H=16, OBS_KV=4;
__device__ int8_t obs_q[OBS_H][OBS_Q][OBS_D],obs_k[OBS_KV][OBS_K][OBS_D],
    obs_p[OBS_H][OBS_Q][OBS_K],obs_v[OBS_KV][OBS_K][OBS_D];
__device__ int32_t obs_qdot[OBS_H][OBS_Q][OBS_K];
__device__ int32_t obs_pdot[OBS_H][OBS_Q][9][OBS_D];
__device__ float obs_ps[OBS_H][OBS_Q][3],obs_vs[OBS_KV][3][OBS_D];
static int probe_step=0;
template<typename T> void obs_file(const char *name,const T &data) {
    char file[1024];
    snprintf(file,sizeof(file),"%s/%d.%s",getenv("B3_CODES"),probe_step,name);
    FILE *out=fopen(file,"wb");
    if (!out || fwrite(&data,1,sizeof(data),out)!=sizeof(data) || fclose(out)) abort();
}
#define OBS_COPY(symbol) do { static decltype(symbol) host; CUDA_CHECK(cudaMemcpyFromSymbol(&host,symbol,sizeof(host))); obs_file(#symbol,host); } while(0)
''' +source[start:]
    def before(mark,extra,count=1):
        nonlocal source
        assert source.count(mark)==count,mark
        source=source.replace(mark,extra+'\n'+mark)
    before('        const int32_t acc = reex_sage_dot_i8(q8, k8, D);',
        '        if (t==0) for(int d=0;d<D;++d) obs_q[head][q_idx][d]=q8[d];\n'
        '        if(q_idx==0 && head%GQA==0) for(int d=0;d<D;++d) obs_k[kv_head][t][d]=k8[d];')
    before('        if(head==0 && q_idx==0 && t==0) printf("OBS qdot 0 %d\\n",acc);',
           '        obs_qdot[head][q_idx][t]=acc;')
    mark='                acc += int32_t(reex_sage_quant_u7('
    before(mark,r'''
                if(c==0) obs_p[head][q_idx][t]=reex_sage_quant_u7(*reinterpret_cast<const float *>(p_ptr+t*p_nb0),ps);
                if(q_idx==0 && head%GQA==0) obs_v[kv_head][t][c]=reex_sage_quant_s8(v,vs);''')
    for mark,extra in [
        ('        out[d] = reex_sage_quant_s8(q[d], qs);','        obs_q[head][q_idx][d]=reex_sage_quant_s8(q[d],qs);'),
        ('        out[d] = reex_sage_quant_s8(kw[d], ks);','        obs_k[kv_head][t][d]=reex_sage_quant_s8(kw[d],ks);'),
        ('        out[c] = reex_sage_quant_s8(reex_sage_load_v','        obs_v[kv_head][t][c]=reex_sage_quant_s8(reex_sage_load_v(v_ptr,v_type,v_nb0,v_nb1,t,c,v_fa_layout),vs[c]);'),
        ('            out[t] = reex_sage_quant_u7','            obs_p[head][q_idx][t]=reex_sage_quant_u7(*reinterpret_cast<const float *>(p_ptr+t*p_nb0),ps);')]:
        before(mark,extra)
    before('            if(head==0 && q_idx==0 && t==0) printf("OBS qdot',
           '            obs_qdot[head][q_idx][t]=acc[qi][ki];',2)
    mark='p8[qi][g * REEX_SAGE_TC_TILE + ki] = reex_sage_quant_u7(p_tile[qi][ki], p_scale[qi][g]);'
    # Only ktile is dispatched here.
    idx=source.index('__global__ void reex_sage_full_pv_tc64_ktile_kernel')
    head,tail=source[:idx],source[idx:]
    assert tail.count(mark)==1
    source=head+tail.replace(mark,mark+'''
            if(q0+qi<NQ && t0_blk+g*16+ki<NK)
                obs_p[head][q0+qi][t0_blk+g*16+ki]=p8[qi][g*16+ki];''')
    before('            outv += float(acc) * ps * vs;', '''
            obs_pdot[head][q_idx][t0/64][c]=acc;
            if(c==0) obs_ps[head][q_idx][t0/64]=ps;
            if(q_idx==0 && head%GQA==0) obs_vs[kv_head][t0/64][c]=vs;''')
    for function,start,ps in [('reex_sage_full_pv_tc_kernel','t0','p_scale[qi]'),
                              ('reex_sage_full_pv_tc64_ktile_kernel','t_base','p_scale[qi][g]')]:
        idx=source.index('__global__ void '+function+'(')
        mark='fout[qi][ci] += float(acc[qi][ci]) * '+ps+' * v_scale[ci];'
        pos=source.index(mark,idx)
        snippet=f'''if(q0+qi<NQ && c0+ci<DV && {start}<NK) {{
                    obs_pdot[head][q0+qi][{start}/16][c0+ci]=acc[qi][ci];
                    if(c0+ci==0 && {start}%64==0) obs_ps[head][q0+qi][{start}/64]={ps};
                    if(q0+qi==0 && head%GQA==0 && {start}%64==0) obs_vs[kv_head][{start}/64][c0+ci]=v_scale[ci];
                }}\n                '''
        source=source[:pos]+snippet+source[pos:]
    for tag,step in [('QK','OBS_COPY(obs_q); OBS_COPY(obs_k); OBS_COPY(obs_qdot);'),
                     ('PV','OBS_COPY(obs_p); OBS_COPY(obs_v); OBS_COPY(obs_pdot); OBS_COPY(obs_ps); OBS_COPY(obs_vs); ++probe_step;')]:
        idx=source.index('    if (tag == REEX_SAGE_MM_TAG_'+tag+')')
        end=source.index('        return true;',idx)
        source=source[:end]+'        CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));\n        '+step+'\n'+source[end:]
    return source

