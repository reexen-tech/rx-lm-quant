"""Validate actual readback against independent codes and retain the first differing coordinate."""
import json
from pathlib import Path
import sys
import numpy as np
from oracle import reference, metrics

run=Path(sys.argv[1])
def save(name,data):
    (run/name).write_text(json.dumps(data,indent=2)+'\n')

def integers(got,ref):
    assert got.shape==ref.shape
    neq=got!=ref
    sample=None
    if neq.any():
        idx=tuple(np.argwhere(neq)[0])
        sample=dict(index=list(map(int,idx)),actual=int(got[idx]),reference=int(ref[idx]))
    return dict(values=got.size, unequal=int(neq.sum()),first=sample)

packed={}
for i,step in enumerate(json.loads((run/'inputs/numeric.json').read_text())):
    name=step['name']; nq=step['nq']; nk=step['nk']
    ref,_=reference(run/'inputs',step,nq>=16)
    alt,_=reference(run/'inputs',step,nq>=16,True)
    d=run/'full-codes'
    stages={}
    for var,key,shape in [('q','qi',(16,128,128)),('k','ki',(4,131,128)),
                          ('p','pi',(16,128,131)),('v','vi',(4,131,128)),
                          ('qdot','qk_int32',(16,128,131))]:
        target=ref[key]
        payload=np.fromfile(d/(str(i)+'.obs_'+var),'i4' if var=='qdot' else 'i1').reshape(shape)
        got=payload[tuple(slice(x) for x in target.shape)]
        stages[var]=dict(rn=integers(got,target),reciprocal=integers(got,alt[key]))
    # Pull actual captured bytes through an independent integer MMA/dp4a equivalent.
    q=np.fromfile(d/f'{i}.obs_q','i1').reshape(16,128,128)[:,:nq,:].astype('i4')
    k=np.fromfile(d/f'{i}.obs_k','i1').reshape(4,131,128)[:,:nk,:].astype('i4')
    dot=np.fromfile(d/f'{i}.obs_qdot','i4').reshape(16,128,131)[:,:nq,:nk]
    stages['integer_dot_from_measured_codes']=integers(dot,q@k[np.arange(16)//4].transpose(0,2,1))
    assert stages['integer_dot_from_measured_codes']['unequal']==0
    for op in ['qk','pv']:
        orig=(run/'final-numeric'/(name+'.'+op)).read_bytes()
        assert (d/(name+'.'+op)).read_bytes()==orig
    packed[name]=stages
save('integer-comparison.json',packed)

cases={'text-decode':(2048,2048,1,0,1),'text-small':(2048,2048,12,0,1),
       'text-prefill':(2048,2048,128,0,1),'encoder':(1280,5120,65,0,1),
       'projector1':(5120,4096,17,0,1),'projector2':(4096,2048,17,0,1),
       'conv1':(384,1280,129,128,1),'conv2':(3840,1280,65,1280,2)}
def bf(x):
    a=np.asarray(x,dtype='f4').view('u4')
    return ((a+np.uint32(32767)+((a>>16)&1))&np.uint32(0xffff0000)).view('f4')
data={}
for name,(k,m,n,ch,stride) in cases.items():
    d=run/name
    weight=(np.fromfile(d/'w.bf16','<u2').astype('u4')<<16).view('f4').reshape(m,k)
    assert not weight[1:].any() and not weight[0,64:].any()
    x=np.fromfile(d/'x.f32','f4')
    if ch:
        frames=x.reshape(ch,-1)
        padded=np.pad(frames,((0,0),(1,1)))
        columns=np.lib.stride_tricks.sliding_window_view(padded,3,axis=1)[:,::stride,:]
        x=columns.transpose(1,0,2).reshape(n,k)
    else: x=x.reshape(n,k)
    terms=x[:,:64]*weight[0,:64]
    expected=terms.sum(1,dtype='f8').astype('f4')
    seq=np.zeros((n,65),'f4'); wide=seq.copy()
    for j in range(64):
        seq[:,j+1]=bf(seq[:,j]+terms[:,j])
        wide[:,j+1]=wide[:,j]+terms[:,j]
    observed=np.fromfile(d/'dot.f32','f4').reshape(n,m)
    boundary=np.fromfile(d/'boundary.f32','f4').reshape(n,m)
    assert not observed[:,1:].any() and not boundary[:,1:].any()
    assert np.array_equal(expected,observed[:,0]) and np.array_equal(bf(expected),boundary[:,0])
    idx=min(1,n-1)
    mismatch=np.where(seq[idx]!=wide[idx])[0]
    assert len(mismatch)
    data[name]=dict(k=k,m=m,n=n,channel=ch,stride=stride,index=[idx,0],
        wide_prefix=wide[idx].tolist(),bf16_prefix=seq[idx].tolist(),first_step=int(mismatch[0]),
        observed=float(observed[idx,0]),boundary=float(boundary[idx,0]),sequential_bf16=float(seq[idx,-1]),
        all_raw_and_boundary_bits_checked=2*n*m)
save('gemm-comparison.json',data)

