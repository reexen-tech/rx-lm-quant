"""Resolve paths actually mapped or initialized, inside the matching CUDA runtime image."""
import hashlib
import json
import re
import sys
from pathlib import Path

if len(sys.argv)>1 and sys.argv[1]=='inside':
    root=Path('/run/b3')
    rows={}
    for name in json.loads((root/'runtime-paths.json').read_text()):
        path=Path(name)
        if path.is_file():
            with path.open('rb') as f:
                h=hashlib.sha256()
                for b in iter(lambda:f.read(2**20),b''): h.update(b)
            rows[name]=dict(path=str(path.resolve()),bytes=path.stat().st_size,sha256=h.hexdigest())
        else: raise FileNotFoundError(name)
    (root/'loaded-sha256.json').write_text(json.dumps(rows,indent=2))
else:
    from drive import RUN, SRC, ARCHIVE, docker, record, sha
    observed={}
    for path in sorted(RUN.glob('*/maps.txt')):
        names=set()
        for line in path.read_text().splitlines():
            parts=line.split(None,5)
            if len(parts)==6 and parts[5].startswith('/') and ('x' in parts[1] or '.so' in parts[5]):
                if not parts[5].endswith(' (deleted)'):
                    names.add(parts[5])
        observed[path.parent.name]=sorted(names)
    for path in sorted(RUN.glob('audio-real-*/loader.*')):
        names=set(re.findall(r'calling init: (/\S+)',path.read_text()))
        exe='/run/b3/build-on02/bin' if path.parent.name=='audio-real-03' else '/archive/glm-asr-nano-g02-ir001-policy-fix-20261111/build-lut-on-02/bin'
        names.add(exe+'/reex-glmasr-nano-asr-probe')
        observed[path.parent.name]=sorted(names)
    (RUN/'runtime-mappings.json').write_text(json.dumps(observed,indent=2))
    (RUN/'runtime-paths.json').write_text(json.dumps(sorted(set().union(*map(set,observed.values())))))
    record('runtime-hash'+sys.argv[1],docker(True)+['python3','/src/llama.cpp/tests/reex/glmasr-b3/identity.py','inside'],gpu=True)

