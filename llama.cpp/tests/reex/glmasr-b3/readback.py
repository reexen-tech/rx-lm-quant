"""Recalculate the numeric and cache acceptance facts from the raw submission."""
import collections
import json
from pathlib import Path
import re
import sys
import numpy as np
from oracle import metrics

run=Path(sys.argv[1])
def read(name): return json.loads((run/name).read_text())
def save(name,val): (run/name).write_text(json.dumps(val,indent=2)+'\n')
def compare(a,b,pattern,match=True):
    paths=sorted((run/a).glob(pattern))
    assert paths
    items={}
    for path in paths:
        values=np.fromfile(path,'<f4'); reference=np.fromfile(run/b/path.name,'<f4')
        m=metrics(values,reference)
        if match: assert m['mismatches']==0,(a,b,path)
        items[path.name]=m
    return items
cache={}
for a,b,ext in [
    ('red-cache','red-force','*'),('final-cache','final-force','*'),
    ('final-cache','observed-cache','*'),('final-hash','final-force','*'),
    ('final-evict','final-evict-force','*'),('final-evict','observed-evict','*'),
    ('product-clear','product-clear-force','.logits'),('product-meta','product-meta-force','.logits'),
    ('product-clear','product-meta','.logits'),('product-clear','product-graphs','.logits'),
    ('product-graphs','product-graphs-force','.logits'),('product-build-off','product-runtime-off','.logits')]:
    row={}
    for suffix in (['.qk','.pv'] if ext=='*' else [ext]):
        row.update(compare(a,b,'*'+suffix,a!='red-cache'))
    cache[a+' vs '+b]=row
assert all(cache['red-cache vs red-force'][x]['mismatches']>0 for x in ('grow.pv','grow.qk'))
for op in ('qk','pv'):
    vals=lambda name: (run/'final-cache'/(name+'.'+op)).read_bytes()
    assert vals('cold')==vals('repeat') and vals('append')!=vals('epoch')
for chunk in (0,1):
    logits=lambda phase:(run/'product-clear'/f'{phase}-{chunk}.logits').read_bytes()
    assert logits(0)==logits(2) and logits(0)!=logits(1)
meta=collections.defaultdict(list)
for line in (run/'logs/product-meta.log').read_text().splitlines():
    if line.startswith('PHASE'): phase=line
    if line.startswith('META '): meta[phase].append(line)
epochs=[]
for phase,rows in meta.items():
    epoch={int(re.search(r'epoch=(\d+)',s)[1]) for s in rows}
    assert len(epoch)==1 and len(set(rows))==56
    epochs.append(epoch.pop())
assert epochs[0]==epochs[1] and epochs[2]==epochs[3] and epochs[4]==epochs[5] and len(set(epochs))==3
assert len({tuple(s.split('data=')[1] for s in r) for r in meta.values()})==1
save('cache-states.json',dict(metrics=cache,real_epochs=epochs,real_metadata=meta,
    decisions={n:[l for l in (run/'logs'/(n+'.log')).read_text().splitlines() if l.startswith(('SUBMIT','STATE'))]
               for n in ('observed-cache','observed-evict')}))

pv={}
for i,step in enumerate(read('inputs/numeric.json')):
    nq,nk=step['nq'],step['nk']
    width=16 if nq>=16 else 64
    name=step['name']
    root=run/'full-pv'
    def arr(s,t,shape):
        return np.fromfile(root/f'{i}.obs_{s}',t).reshape(shape)
    p=arr('p','i1',(16,128,131))[:,:nq,:nk]
    v=arr('v','i1',(4,131,128))[:,:nk,:]
    ips=arr('pdot','<i4',(16,128,9,128))
    ps=arr('ps','<f4',(16,128,3))
    vs=arr('vs','<f4',(4,3,128))
    outputs=np.zeros((16,nq,128),'f4')
    num=0
    for start in range(0,nk,width):
        if start%64==0: partial=np.zeros_like(outputs)
        stop=min(start+width,nk)
        heads=np.arange(16)//4
        dots=p[:,:,start:stop].astype('i4')@v[heads,start:stop,:].astype('i4')
        assert np.array_equal(ips[:,:nq,start//width],dots)
        num+=dots.size
        accum=partial if nq>=64 else outputs
        accum[:]=((dots.astype('f4')*ps[:,:nq,start//64,None]).astype('f8')*vs[heads,None,start//64,:]+accum).astype('f4')
        if nq>=64 and (stop%64==0 or stop==nk): outputs+=partial
    got=np.fromfile(root/(name+'.pv'),'<f4').reshape(outputs.shape)
    assert (root/(name+'.pv')).read_bytes()==(run/'final-numeric'/(name+'.pv')).read_bytes()
    pv[name]=dict(actual_integer_partials=num,integer_mismatches=0,
                  f32_rescale_from_measured_codes_and_scales=metrics(got,outputs))
save('pv-partials.json',pv)
calls=collections.Counter()
for call in (run/'audio-real-03/cublas.log').read_text().split('I! cuBLAS')[1:]:
    func=call.splitlines()[0]
    if 'gemm' not in func.lower(): continue
    fields=dict(re.findall(r'^i!  (\w+): type=.*?; val=(.*)$',call,re.M))
    calls[tuple([func.split('cublasStatus_t ')[-1].split('(')[0]]+
                [fields.get(k,'') for k in ('m','n','k','batchCount','Atype','Btype','Ctype','computeType')])]+=1
save('cublas-shapes.json',[dict(zip(('api','m','n','k','batch','A','B','C','compute'),row),count=n) for row,n in calls.items()])
trace={}
for path in sorted(run.glob('*/kernels.jsonl')):
    rows=list(map(json.loads,path.read_text().splitlines()))
    events=[r for r in rows if r['kind']=='kernel' and r['completed']]
    sums=[r for r in rows if r['kind']=='trace_summary']
    if sums:
        assert len(sums)==1 and not any(sums[0][k] for k in ('dropped_records','incomplete_kernel_records','api_errors','host_errors'))
    trace[path.parent.name]=dict(completed=len(events),summary=sums,graph_sage=sum(bool(e['graph_id']) and 'reex_sage_full_' in e['name'] for e in events),
                                 names=dict(collections.Counter(e['name'] for e in events)))
save('kernel-inventory.json',trace)
assert trace['product-graphs']['graph_sage']>0
assert trace['product-build-off']['graph_sage']==0
save('result-facts.json',dict(base='02d2d277025e3f0709f365f0b9607ecf0c20c17d',review='PENDING',
    scope='G04 padded full-mm fix and scoped B0/G03/G04 software measurement',
    red_grow={x:cache['red-cache vs red-force'][x]['mismatches'] for x in ('grow.qk','grow.pv')},
    green_cache_files=len(cache['final-cache vs final-force']),green_cache_mismatches=0,
    real_clear_epochs=epochs, real_reset_logit_files=6,graph_sage_events=trace['product-graphs']['graph_sage'],
    g07_shapes='cublas-shapes.json',g07_vectors='gemm-comparison.json',g03_integer='integer-comparison.json',
    g03_pv=pv,hardware_arithmetic='SPEC_PENDING',hardware_parity='UNVERIFIED',quality_approved=False,
    B4=False,M8=False,holdout=False))

