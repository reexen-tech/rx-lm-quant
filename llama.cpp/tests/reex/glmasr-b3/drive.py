"""Use immutable images, read-only historical artifacts and the shared serial GPU locks."""
import argparse
import datetime
import fcntl
import hashlib
import json
import os
from contextlib import ExitStack
from pathlib import Path
import subprocess
import sys

FIX = 'glm-asr-nano-g02-ir001-policy-fix-20261111'
BUILD = 'sha256:3132fd4ef1f24ebe26ae50e59323678e0884403927d7183479289e4a9e4f3200'
IMAGE = 'sha256:fea140e6b0600ad6bf3c0b9238a71869f15282ddced033324c406682ce387fc3'
LIB = '/archive/'+FIX+'/build-lut-on-02/bin'
TEST = '/src/llama.cpp/tests/reex/glmasr-b3'
SRC = Path(__file__).resolve().parents[4]
REPO = Path(os.environ.get('B3_MAIN',SRC.parent/'rx-lm-quant'))
RUN = Path(os.environ['B3_RUN']).resolve()
ARCHIVE = (REPO/'runs'/FIX).resolve().parent

def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def record(name, args, expected=0, reason=None, gpu=False):
    log = RUN/'logs'/(name+'.log')
    log.parent.mkdir(exist_ok=True)
    with ExitStack() as stack:
        if gpu:
            for path in [REPO/'runs/glm-asr-nano-m5-20261106/gpu.lock',
                         REPO/'runs/glm-asr-nano-text-logits-20261109/gpu.lock', RUN/'gpu.lock']:
                stream=stack.enter_context(path.open('a' if path.parent==RUN else 'r'))
                fcntl.flock(stream,fcntl.LOCK_EX)
        start=datetime.datetime.now(datetime.timezone.utc).isoformat()
        with log.open('xb') as f:
            p=subprocess.run(args,stdout=f,stderr=subprocess.STDOUT)
    ok=p.returncode==expected and (not reason or reason in log.read_text(errors='replace'))
    row=dict(name=name,argv=args,exit=p.returncode,expected=expected,reason=reason,ok=ok,
             started=start,log_sha256=sha(log),shared_gpu_locks=gpu)
    with (RUN/'commands.jsonl').open('a') as f:
        f.write(json.dumps(row)+'\n')
    print(name,p.returncode,ok,flush=True)
    if not ok: raise SystemExit(1)

def docker(gpu=False,env=None):
    args=['docker','run','--rm','--init','--network','none','--ulimit','core=0:0',
          '--user',f'{os.getuid()}:{os.getgid()}','-v',str(SRC)+':/src:ro',
          '-v',str(ARCHIVE)+':/archive:ro','-v',str(RUN)+':/run/b3:rw',
          '-v','/usr/local/cuda-13.0:/prof:ro','-w','/run/b3']
    if gpu: args+=['--gpus','device=0']
    for key,val in (env or {}).items():
        if val is not None: args+=['-e',key+'='+val]
    return args+[IMAGE if gpu else BUILD]

def main():
    cmd=sys.argv[1]
    suffix=os.environ.get('B3_ATTEMPT','')
    lib=os.environ.get('B3_LIB',LIB)
    if cmd=='build':
        record('build-probe'+suffix,docker()+['g++','-std=c++17','-O2',TEST+'/probe.cpp',
              '-I/src/llama.cpp/ggml/include','-I/src/llama.cpp/include','-I/src/llama.cpp/vendor',
              '-L'+lib,'-Wl,--allow-shlib-undefined','-lggml','-lggml-cuda','-lggml-base','-lllama','-o','probe'+suffix])
        return
    if cmd=='vectors':
        record('vectors'+suffix,[sys.executable,str(Path(__file__).with_name('vectors.py')),str(RUN/'inputs')])
        return
    if cmd=='fresh':
        mode=sys.argv[2]
        flags=json.loads((ARCHIVE/FIX/'build-lut-on-02-identity/manifest.json').read_text())['flags']
        flags['REEX_SAGE_A8W8']='ON' if mode=='on' else 'OFF'
        directory='/run/b3/build-'+mode+suffix
        record('configure-'+mode+suffix,docker()+['cmake','-S','/src/llama.cpp','-B',directory,'-G','Ninja',
              *['-D'+k+'='+str(v) for k,v in flags.items()]])
        record('compile-'+mode+suffix,docker()+['cmake','--build',directory,'--target','llama','ggml-cuda','-j','22'])
        return
    name,task,*args=sys.argv[1:]
    out='/run/b3/'+name
    env={'LLAMA_REEX_SAGE_A8W8':'1','LLAMA_REEX_SAGE_TRACE':'1','LLAMA_REEX_SAGE_GROUP':'64',
         'NVIDIA_TF32_OVERRIDE':'0','GGML_CUDA_DISABLE_GRAPHS':'1',
         'LD_LIBRARY_PATH':lib+':/prof/targets/x86_64-linux/lib',
         'LD_PRELOAD':'/archive/'+FIX+'/kernel_trace.so','G02_KERNEL_TRACE':out+'/kernels.jsonl'}
    env.update(json.loads(os.environ.get('B3_ENV','{}')))
    (RUN/name).mkdir()
    reason='prefill PV V layout was not stamped' if args[-1]=='layout' else None
    record(name,docker(True,env)+['./'+os.environ.get('B3_PROBE','probe'),out,task,*args],
           expected=134 if reason else 0,reason=reason,gpu=True)

if __name__=='__main__': main()

