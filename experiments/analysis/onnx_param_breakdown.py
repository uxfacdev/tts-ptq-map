#!/usr/bin/env python
"""Lane 3: where Supertonic's parameters live (Conv kernel sizes vs MatMul), i.e."""
import onnx, numpy as np, sys
from collections import Counter, defaultdict
root = sys.argv[1] if len(sys.argv) > 1 else "$HOME/.cache/supertonic3/onnx"
for f in ['vector_estimator', 'text_encoder', 'vocoder', 'duration_predictor']:
    m = onnx.load(f'{root}/{f}.onnx')
    init = {t.name: t for t in m.graph.initializer}
    tot = sum(int(np.prod(t.dims)) for t in m.graph.initializer if t.data_type == 1)
    byk = defaultdict(int); cnt = Counter()
    for n in m.graph.node:
        if n.op_type == 'Conv' and n.input[1] in init:
            w = init[n.input[1]]; ks = 'x'.join(map(str, w.dims[2:]))
            g = next((a.i for a in n.attribute if a.name == 'group'), 1)
            key = f"Conv k{ks} " + ('depthwise' if g > 1 else 'dense'); byk[key] += int(np.prod(w.dims)); cnt[key] += 1
        elif n.op_type == 'MatMul' and n.input[1] in init:
            byk['MatMul'] += int(np.prod(init[n.input[1]].dims)); cnt['MatMul'] += 1
    print(f, 'float params', tot)
    for k, v in sorted(byk.items(), key=lambda kv: -kv[1])[:6]:
        print(f"   {k:24s} nodes {cnt[k]:3d}  params {v:10d}  {v/tot*100:5.1f}%")
