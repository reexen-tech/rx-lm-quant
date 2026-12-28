"""Independent NumPy formulation, without production code or device helpers."""
import json
import re
import sys
from pathlib import Path
import numpy as np

F = np.float32
def quotient(x,y,reciprocal):
    return x*(F(1)/y) if reciprocal else x/y
def scale(x,axis,reciprocal):
    return np.maximum(quotient(np.max(np.abs(x),axis=axis,keepdims=True),F(127),reciprocal),np.finfo(F).tiny)
def codes(x,s,lo,reciprocal):
    return np.rint(quotient(x,s,reciprocal)).clip(lo,127).astype('i1')
def bits(x):
    return int(F(x).view('u4'))
def metrics(got,ref):
    got=np.ascontiguousarray(got,dtype='f4')
    ref=np.ascontiguousarray(ref,dtype='f4')
    if got.shape!=ref.shape or not np.isfinite(got).all() or not np.isfinite(ref).all():
        raise ValueError('invalid shape or nonfinite result')
    mismatch=got.view('u4')!=ref.view('u4')
    def ordered(x):
        i=x.view('i4').astype('i8')
        return np.where(i<0,-(i+2**31),i)
    ulp=np.abs(ordered(got)-ordered(ref))
    delta=got.astype('f8')-ref.astype('f8')
    out=dict(values=got.size,mismatches=int(mismatch.sum()),max_ulp=int(ulp.max()),
             maxabs=float(np.max(np.abs(delta))),relative_l2=float(np.linalg.norm(delta.ravel())/
             max(np.linalg.norm(ref.astype('f8').ravel()),np.finfo(float).tiny)),first=None)
    if mismatch.any():
        idx=tuple(np.argwhere(mismatch)[0])
        out['first']=dict(index=list(map(int,idx)),actual=float(got[idx]),expected=float(ref[idx]),ulp=int(ulp[idx]))
    return out
def reference(root,step,tc,reciprocal=False):
    nq,nk=step['nq'],step['nk']
    path=root/step['name']
    dtype=np.dtype([('scale','<f2'),('code','i1',(32,))])
    primary=np.fromfile(path/'k.q8',dtype).reshape(nk,4,4)
    k=(primary['code']*primary['scale'].astype('f4')[...,None]).reshape(nk,4,128).transpose(1,0,2)
    q=np.fromfile(path/'q.f32','<f4').reshape(nq,16,128).transpose(1,0,2)*F(1/np.sqrt(128))
    v=np.fromfile(path/'v.f16','<f2').reshape(4,128,nk).transpose(0,2,1).astype('f4')
    p=np.fromfile(path/'p.f32','<f4').reshape(16,nq,nk)
    mask=np.fromfile(path/'mask.f32','<f4').reshape(nq,nk)[-1]
    keep=np.isfinite(mask)&(mask>F(-1e20))
    mean=np.zeros((4,128),'f4')
    for t in np.flatnonzero(keep): mean+=k[:,t,:]
    mean=quotient(mean,F(max(1,keep.sum())),reciprocal)
    kg=k if tc else k-mean[:,None,:]
    ks,qs=scale(kg,2,reciprocal),scale(q,2,reciprocal)
    ki,qi=codes(kg,ks,-127,reciprocal),codes(q,qs,-127,reciprocal)
    heads=np.arange(16)//4
    dots=qi.astype('i4')@ki[heads].transpose(0,2,1).astype('i4')
    qscaled=dots.astype('f4')*qs
    partial=q*mean[heads,None,:]
    for width in (64,32,16,8,4,2,1):
        partial=partial[:,:,:width]+partial[:,:,width:]
    correction=partial
    # Reference separate RN mul/sub. A fused multiply/subtract can differ.
    qk=qscaled*ks[heads,:,0][:,None,:] - (correction if tc else F(0))
    if reciprocal and tc:
        qk=(qscaled.astype('f8')*ks[heads,:,0][:,None,:]-correction).astype('f4')
    pv=np.zeros((16,nq,128),'f4')
    pi=np.zeros_like(p,dtype='i1')
    vi=np.zeros_like(v,dtype='i1')
    obs={}
    def add(kind,i,*args): obs[f'{kind}/{i}']=list(map(int,args))
    for d in range(128):
        if tc:
            add('q',d,qi[0,0,d],bits(mean[0,d]))
            add('k',d,ki[0,0,d],bits(ks[0,0,0]))
        else: add('lane',d,qi[0,0,d],ki[0,0,d],bits(mean[0,d]))
    if tc: add('qsc',0,bits(qs[0,0,0]),bits(correction[0,0,0]))
    else: add('scale',0,bits(qs[0,0,0]),bits(ks[0,0,0]))
    add('qdot',0,dots[0,0,0])
    for start in range(0,nk,64):
        end=min(nk,start+64)
        sl=slice(start,end)
        ps=scale(p[:,:,sl],2,reciprocal)
        vs=scale(np.where(keep[sl][None,:,None],v[:,sl,:],F(0)),1,reciprocal)
        pi[:,:,sl]=codes(p[:,:,sl],ps,0,reciprocal)
        vi[:,sl,:]=codes(v[:,sl,:],vs,-127,reciprocal)
        tile=np.zeros_like(pv)
        width=16 if tc else 64
        for t in range(start,end,width):
            s=slice(t,min(end,t+width))
            dot=pi[:,:,s].astype('i4')@vi[heads,s,:].astype('i4')
            add('pdot',t,dot[0,0,0],bits(ps[0,0,0]),bits(vs[0,0,0]))
            value=dot.astype('f4')*ps*vs[heads]
            accum=tile if tc and nq>=64 else pv
            if reciprocal:
                accum[:]=((dot.astype('f4')*ps).astype('f8')*vs[heads]+accum).astype('f4')
            else: accum+=value
        if tc and nq>=64: pv+=tile
    for t in range(nk): add('pv',t,pi[0,0,t],vi[0,t,0])
    return dict(qk=qk,pv=pv,qi=qi,ki=ki,pi=pi,vi=vi,mean=mean,qs=qs,ks=ks,
                correction=correction,qk_int32=dots),obs

def read_observations(log):
    result={}
    for line in log.read_text().splitlines():
        if line.startswith('SUBMIT '):
            current=result.setdefault(line.split()[1],{})
        elif line.startswith('OBS '):
            _,kind,i,*data=line.split()
            fmt={'q':[10,16],'k':[10,16],'lane':[10,10,16],'scale':[16,16],
                 'qsc':[16,16],'pdot':[10,16,16],'qdot':[10],'pv':[10,10]}[kind]
            assert len(data)==len(fmt)
            key=f'{kind}/{i}'
            assert key not in current
            current[key]=[int(x,b) for x,b in zip(data,fmt)]
    return result

def main():
    run=Path(sys.argv[1]); out=run/sys.argv[2]; out.mkdir()
    observed=read_observations(run/'logs/observed-numeric.log')
    result={}
    for step in json.loads((run/'inputs/numeric.json').read_text()):
        name=step['name']; tc=step['nq']>=16
        reciprocal=len(sys.argv)>3 and sys.argv[3]=='reciprocal'
        ref,expected=reference(run/'inputs',step,tc,reciprocal)
        other,_=reference(run/'inputs',step,not tc)
        np.savez_compressed(out/(name+'.npz'),**ref,alternate_qk=other['qk'])
        row={}
        for op in ('qk','pv'):
            got=np.fromfile(run/'green-numeric'/(name+'.'+op),'f4').reshape(ref[op].shape)
            row[op]=metrics(got,ref[op])
            if op=='qk': row['other_grid']=metrics(got,other['qk'])
        sample=observed[name]
        assert sample.keys()==expected.keys(),(name,expected.keys()-sample.keys(),sample.keys()-expected.keys())
        (out/(name+'-stages.json')).write_text(json.dumps(dict(actual=sample,reference=expected)))
        diffs=[dict(stage=k,actual=sample[k],reference=v) for k,v in expected.items() if sample[k]!=v]
        row.update(sample_rows=len(sample),sample_diffs=diffs)
        result[name]=row
    (out/'comparisons.json').write_text(json.dumps(result,indent=2))

if __name__=='__main__': main()

