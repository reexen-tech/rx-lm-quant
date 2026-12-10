"""Build a measurement-only copy of one TU; no installed library is altered."""
import json
import shlex
import sys
from drive import RUN, SRC, docker, record

cu='llama.cpp/ggml/src/ggml-cuda/reex'
source=(SRC/cu/'reex_sage_full_mm.cu').read_text()
def before(marker, extra, count=1):
    global source
    assert source.count(marker)==count,marker
    source=source.replace(marker,extra+'\n'+marker)

before('        const int32_t acc = reex_sage_dot_i8(q8, k8, D);',r'''
        if (head==0 && q_idx==0 && t==0) {
            for(int d=0; d<D; ++d)
                printf("OBS lane %d %d %d %08x\n",d,int(q8[d]),int(k8[d]),__float_as_uint(k_mean[d]));
            printf("OBS scale 0 %08x %08x\n",__float_as_uint(q_scale),__float_as_uint(k_scale));
        }''')
before('        char * out = reinterpret_cast<char *>(dst_data) + batch * dst_nb3 + head * dst_nb2 + q_idx * dst_nb1 + t * dst_nb0;\n        *reinterpret_cast<float *>(out) = float(acc) *',r'''
        if(head==0 && q_idx==0 && t==0) printf("OBS qdot 0 %d\n",acc);''')
before('            outv += float(acc) * ps * vs;',r'''
            if(head==0 && q_idx==0 && c==0) {
                printf("OBS pdot %d %d %08x %08x\n", t0,acc,__float_as_uint(ps),__float_as_uint(vs));
                for(int t=t0;t<t1;++t) {
                    float prob=*reinterpret_cast<const float *>(p_ptr+t*p_nb0);
                    float vv=reex_sage_load_v(v_ptr,v_type,v_nb0,v_nb1,t,c,v_fa_layout);
                    printf("OBS pv %d %d %d\n",t,int(reex_sage_quant_u7(prob,ps)),int(reex_sage_quant_s8(vv,vs)));
                }
            }''')
before('        out[d] = reex_sage_quant_s8(q[d], qs);',r'''
        if(head==0 && q_idx==0) printf("OBS q %d %d %08x\n",d,int(reex_sage_quant_s8(q[d],qs)),__float_as_uint(mean[d]));
        if(head==0 && q_idx==0 && d==0) printf("OBS qsc 0 %08x %08x\n",__float_as_uint(qs),__float_as_uint(qdot));''')
before('        out[d] = reex_sage_quant_s8(kw[d], ks);',r'''
        if(kv_head==0 && t==0) printf("OBS k %d %d %08x\n",d,int(reex_sage_quant_s8(kw[d],ks)),__float_as_uint(ks));''')
before('            *reinterpret_cast<float *>(out) = float(acc[qi][ki]) * qsc[qi] * ksc[ki]',r'''
            if(head==0 && q_idx==0 && t==0) printf("OBS qdot 0 %d\n",acc[qi][ki]);''',2)
for expr,cond,start,pc,ps in [
('p_scale[qi] * v_scale[ci]','q0==0 && c0==0','t0','p8[0][j]','p_scale[0]'),
('p_scale[qi][g] * v_scale[ci]','q0==0 && c0==0','t_base','p8[0][g*16+j]','p_scale[0][g]')]:
    mark='fout[qi][ci] += float(acc[qi][ci]) * '+expr+';'
    extra=r'''if(head==0 && COND && qi==0 && ci==0 && START<NK) {
                    printf("OBS pdot %d %d %08x %08x\n",START,acc[0][0],__float_as_uint(PS),__float_as_uint(v_scale[0]));
                    for(int j=0;j<16 && START+j<NK;++j)
                        printf("OBS pv %d %d %d\n",START+j,int(PC),int(v8[j][0]));
                }'''.replace('COND',cond).replace('START',start).replace('PS',ps).replace('PC',pc)
    # Only the ktile and TC16 entries are used by the numeric fixtures.
    if start=='t_base':
        idx=source.index('__global__ void reex_sage_full_pv_tc64_ktile_kernel')
        tail=source[idx:]
        assert tail.count(mark)==1
        source=source[:idx]+tail.replace(mark,extra+'\n'+mark)
    else:
        start16=source.index('__global__ void reex_sage_full_pv_tc_kernel')
        end16=source.index('__global__ void reex_sage_full_qk_tc64_kernel')
        body=source[start16:end16]
        assert body.count(mark)==1
        source=source[:start16]+body.replace(mark,extra+'\n'+mark)+source[end16:]
for slot,align in [('kslot','1'),('slot','p_block')]:
    mark=f't_off = prefix > 0 ? reex_sage_t_off({slot}.packed_nk, prefix, force, n_batch, sage_swa, 1, {align}) : 0;'
    assert source.count(mark)==1
    source=source.replace(mark,mark+f'\n                fprintf(stderr,"STATE {slot} layer=%d epoch=%llu previous=%d prefix=%d start=%d nk=%d force=%d\\n",sage_layer,(unsigned long long)node_epoch,{slot}.packed_nk,prefix,t_off,NK,force);')
if len(sys.argv)>2:
    from full_capture import instrument
    source=instrument(source)
directory='build-on02' if len(sys.argv)>2 else 'build-on'
sourcefile=RUN/('observed'+sys.argv[1]+'.cu')
sourcefile.write_text(source)
db=json.loads((RUN/directory/'compile_commands.json').read_text())
command=shlex.split(next(c['command'] for c in db if c['file'].endswith('reex_sage_full_mm.cu')))
args=command[:command.index('-c')]
record('build-observer'+sys.argv[1],docker()+args+['-I/src/'+cu,'-shared',sourcefile.name,
       '-L/run/b3/'+directory+'/bin','-lggml-cuda','-lggml-base','-o','observed'+sys.argv[1]+'.so'])

