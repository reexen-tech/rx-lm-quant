"""One real development waveform. No evaluation/holdout selection."""
import json
import sys
from drive import RUN, ARCHIVE, FIX, LIB, docker, record

attempt=sys.argv[1]
name='audio-real-'+attempt
lib='/run/b3/build-on02/bin' if attempt=='03' else LIB
if attempt=='03':
    record('compile-audio-03',docker()+['cmake','--build','/run/b3/build-on02','--target','reex-glmasr-nano-asr-probe','-j','22'])
out=RUN/name
out.mkdir()
old='glm-asr-nano-g02-lut-20261111'
selection=json.loads((ARCHIVE/old/'inputs-01/controls6.json').read_text())
sample=selection['samples'][0].copy()
for key in ('audio_file','pcm_f32'):
    sample[key]=sample[key].replace('/workspace/runs/','/archive/')
selection['samples']=[sample]
(out/'input.json').write_text(json.dumps(selection,indent=2))
env={'LD_LIBRARY_PATH':'/run/b3/build-on02/bin:'+lib+':/prof/targets/x86_64-linux/lib',
     'LD_PRELOAD':'/archive/'+FIX+'/kernel_trace.so','CUBLAS_LOGINFO_DBG':'1',
     'CUBLAS_LOGDEST_DBG':'/run/b3/'+name+'/cublas.log',
     'G02_KERNEL_TRACE':'/run/b3/'+name+'/kernels.jsonl','LD_DEBUG':'libs',
     'LD_DEBUG_OUTPUT':'/run/b3/'+name+'/loader','LLAMA_REEX_SAGE_A8W8':'1',
     'LLAMA_REEX_SAGE_GROUP':'64','LLAMA_REEX_SAGE_TRACE':'1','NVIDIA_TF32_OVERRIDE':'0',
     'CUBLAS_WORKSPACE_CONFIG':':4096:8','GGML_CUDA_DISABLE_GRAPHS':'1'}
pair='/archive/glm-asr-nano-m1-r1-r2-20261102/bf16-pair-corrected-01/glm-asr-nano-'
record(name,docker(True,env)+[lib+'/reex-glmasr-nano-asr-probe',pair+'text-bf16.gguf',
       pair+'audio-bf16.gguf',name+'/input.json',name+'/result','gpu','--input-mode','pcm',
       '--kv-type','f16','--n-ctx','512','--max-new-tokens','2','--group','product'],gpu=True)

