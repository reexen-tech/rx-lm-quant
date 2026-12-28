"""Fit orthogonal residual rotations with Q4 STE on paired ASR inputs."""
import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F
from safetensors.torch import load_file

from .capture_text import load_source
from .spin import WIDTH, deserialize, encode, givens


@torch.no_grad()
def fold(lm, head, r):
    for layer in lm.layers:
        a, m = layer.self_attn, layer.mlp
        for norm, group in ((layer.input_layernorm,(a.q_proj,a.k_proj,a.v_proj)),
                            (layer.post_attention_layernorm,(m.gate_proj,m.up_proj))):
            for mod in group:
                mod.weight.copy_((mod.weight*norm.weight) @ r)
            norm.weight.fill_(1)
        for mod in (a.o_proj, m.down_proj):
            mod.weight.copy_(r.T @ mod.weight)
    head.weight.copy_((head.weight * lm.norm.weight) @ r)
    lm.norm.weight.fill_(1)
    lm.embed_tokens.weight.copy_(lm.embed_tokens.weight @ r)


class STE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weight):
        groups = weight.float().reshape(-1,64)
        d = groups.gather(1,groups.abs().argmax(dim=1,keepdim=True)) / -8
        inv = torch.where(d != 0,d.reciprocal(),0.)
        w = (groups*inv).round().clamp(-8,7)*d.bfloat16().float()
        return w.reshape_as(weight).to(weight.dtype)

    @staticmethod
    def backward(ctx, grad):
        return grad


def fit(args):
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision('highest')
    args.out.mkdir(exist_ok=True,parents=True)
    records=json.loads((args.grams/"manifest.json").read_text())
    inputs=load_file(str(args.grams/"inputs.safetensors"))
    _, model=load_source(args.hf,"cuda")
    lm=model.model.language_model.float()
    head=model.lm_head.float()
    device=model.device
    signs=torch.randint(0,2,(WIDTH,),device=device)*2-1
    zero=torch.zeros(WIDTH//2,device=device)
    had=encode(signs,zero)
    rand=encode(signs,(torch.rand_like(zero)-0.5)*6.283185307179586)
    r=deserialize(had,device)

    def batch(indices):
        xs,ys,positions,mask=[],[],[],[]
        width=max(len(inputs[f"{i}.tokens"]) for i in indices)
        for i in indices:
            x=inputs[f"{i}.embeds"].float()
            ids=inputs[f"{i}.tokens"]
            length=records['target_lengths'][i]
            xs.append(F.pad(x,(0,0,0,width-len(x))))
            ys.append(ids[-length:])
            pos=torch.arange(width)
            positions.append((pos>=len(x)-length-1)&(pos<len(x)-1))
            mask.append((pos<len(x)) & (F.pad(ids,(0,width-len(x)))!=59260))
        return [v.to(device) for v in (torch.stack(xs),torch.cat(ys),torch.stack(positions),torch.stack(mask))]

    @torch.no_grad()
    def exact(x, selector):
        h=lm(inputs_embeds=x,use_cache=False).last_hidden_state
        return head(h[selector])
    x,_,selector,_=batch([0,1])
    ref=exact(x,selector)
    fold(lm,head,r)
    rot=exact(x@r,selector)
    report={"fp32_max_abs":(ref-rot).abs().max().item(),
            "fp32_relative":((ref-rot).norm()/ref.norm()).item(),
            "fp32_top1":(ref.argmax(-1)==rot.argmax(-1)).float().mean().item(),
            "seed":args.seed,"steps":args.steps,"basis":"signed Sylvester + 1024 Givens angles"}
    print(report,flush=True)
    if report["fp32_relative"]>0.001:
        raise RuntimeError("rotated floating point control diverged")
    lm.bfloat16()
    head.bfloat16()
    theta=torch.nn.Parameter(zero.clone())
    optim=torch.optim.Adam([theta],lr=args.lr)
    def transform(w, turns, output=False):
        z=w.T if output else w
        y=givens(z,turns)
        return STE.apply(y.T.contiguous() if output else y)
    def loss(ids, angles):
        x,y,p,token_mask=batch(ids)
        # The audio encoder is frozen. Only text embeddings are fake-quantized.
        angles=angles.bfloat16()
        x=givens((x@r).bfloat16(), angles)
        x=torch.where(token_mask[:,:,None],STE.apply(x),x)
        params={}
        for name,w in lm.named_parameters():
            if w.ndim==2 and not name.startswith('embed_tokens'):
                params[name]=transform(w,angles,name.endswith(('o_proj.weight','down_proj.weight')))
        h=torch.func.functional_call(lm,params,(),dict(inputs_embeds=x,use_cache=False)).last_hidden_state
        logits=F.linear(h[p],transform(head.weight,angles))
        return F.cross_entropy(logits.float(),y)
    def decode_angle(descriptor):
        import numpy as np
        turns=np.frombuffer(bytes.fromhex(descriptor[2+WIDTH:]),dtype='>i2')
        return torch.tensor(turns.astype('float32'),device=device)*(6.283185307179586/65536)
    valid=list(range(records['rows']-args.batch,records['rows']))
    order=torch.randperm(records['rows']-args.batch).tolist()
    candidates={'hadamard':had,'random':rand}
    for step in range(args.steps):
        ids=[order[(step*args.batch+j)%len(order)] for j in range(args.batch)]
        optim.zero_grad(set_to_none=True)
        ce=loss(ids,theta)
        ce.backward()
        torch.nn.utils.clip_grad_norm_([theta],1.,error_if_nonfinite=True)
        optim.step()
        print(step,round(ce.item(),5),round(theta.abs().mean().item(),6),flush=True)
        if (step+1)%8==0 or step==args.steps-1:
            candidates[f"learned-{step+1}"]=encode(signs,theta.detach())
    with torch.no_grad():
        report["validation_ce"]={key:loss(valid,decode_angle(v)).item() for key,v in candidates.items()}
    # Pick among learned checkpoints; fixed and randomized variants are controls.
    chosen=min((key for key in candidates if key.startswith("learned-")),key=report["validation_ce"].get)
    report["chosen"]=chosen
    for key,desc in {**candidates,'spin':candidates[chosen]}.items():
        (args.out/(key+'.r1')).write_text(desc+"\n")
    (args.out/'fit.json').write_text(json.dumps(report,indent=2))
    print(report,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('hf','grams','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--seed',type=int,default=108)
    p.add_argument('--steps',type=int,default=32)
    p.add_argument('--lr',type=float,default=0.008)
    p.add_argument('--batch',type=int,default=8)
    fit(p.parse_args())
