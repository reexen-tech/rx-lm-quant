"""Deterministic physical primary KV, causal probabilities and mask fixtures."""
import json
import sys
from pathlib import Path
import numpy as np

def generate(root):
    root.mkdir()
    steps = []
    def case(name, nq, nk, valid, seed=0, epoch=1, layer=0, hole=False):
        path = root / name
        path.mkdir()
        steps.append(dict(name=name, nq=nq, nk=nk, valid=valid, seed=seed,
                          epoch=epoch, layer=layer, hole=hole))
        t,h,d = np.ogrid[:nk,:4,:128]
        # Large DC component and independent small modulation expose the two grids.
        code = ((d*7+h*9+seed*13)%71+25+(t*3+d*5+seed)%11-5).astype('i1')
        code = np.where(d%3==1,-code,code).astype('i1')
        scale = (1+((d[:,:,::32]//32+h+t+seed)%4))/64
        blocks = np.zeros((nk,4,4), dtype=[('scale','<f2'),('code','i1',(32,))])
        blocks['scale'] = scale
        blocks['code'] = code.reshape(nk,4,4,32)
        blocks[valid:] = 0
        blocks.tofile(path/'k.q8')
        v = (((t*7+d*3+h*9+seed*13)%113-56)*(1+(t%5))/64).astype('<f2')
        v[valid:]=0
        v.transpose(1,2,0).tofile(path/'v.f16')
        q,h,d=np.ogrid[:nq,:16,:128]
        (((d*19+h*13+q*3)%101-50)/32).astype('<f4').tofile(path/'q.f32')
        pos=np.arange(nk)
        end=np.maximum(1,valid-nq+np.arange(nq)+1)
        keep=pos[None,:] < end[:,None]
        if hole: keep[:,3]=False
        np.where(keep,0,-np.inf).astype('<f4').tofile(path/'mask.f32')
        h,q,t=np.ogrid[:16,:nq,:nk]
        p=((h*13+t*7+q*3)%97+1)*keep[None,:,:]
        (p / p.sum(axis=2,keepdims=True)).astype('<f4').tofile(path/'p.f32')
    case('decode',1,67,65)
    case('boundary15',15,67,65,hole=True)
    case('boundary16',16,67,65,hole=True)
    case('bulk',128,131,121,epoch=2)
    case('cold',16,65,65,epoch=3)
    case('repeat',16,65,65,epoch=3)
    case('append',16,66,66,epoch=3)
    case('epoch',16,66,66,1,4)
    case('layer1',16,66,66,2,4,1)
    case('return',16,66,66,3,4,0)
    case('padded',16,256,32,4,5)
    case('grow',16,256,48,4,5)
    # Same layer identity after eviction must NOT rely on stale primary data.
    # Use enough distinct layer keys for the production default 48 slots.
    (root/'numeric.json').write_text(json.dumps(steps[:4],indent=2))
    (root/'cache.json').write_text(json.dumps(steps[4:8]+steps[10:],indent=2))
    (root/'eviction.json').write_text(json.dumps([steps[7],steps[8],steps[9]],indent=2))
    (root/'negative.json').write_text(json.dumps([steps[2]]))
    (root/'steps.json').write_text(json.dumps(steps,indent=2))

if __name__=='__main__':
    generate(Path(sys.argv[1]))

