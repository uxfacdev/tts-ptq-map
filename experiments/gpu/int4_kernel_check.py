#!/usr/bin/env python
"""Lane 3 kernel check: which torchao int4 weight-only packing formats run on this card (RTX PRO 6000, sm_120, torch 2.13 cu130, torchao 0.18)."""
import torch, time, copy, inspect
from torchao.quantization import quantize_, Int4WeightOnlyConfig, Int8WeightOnlyConfig
print("torch", torch.__version__, "torchao", __import__("torchao").__version__, torch.cuda.get_device_name(0), flush=True)
print("Int4WeightOnlyConfig params:", list(inspect.signature(Int4WeightOnlyConfig).parameters), flush=True)
torch.manual_seed(0)
m = torch.nn.Sequential(torch.nn.Linear(2048, 6144, bias=False), torch.nn.Linear(6144, 2048, bias=False)).cuda().bfloat16()
x = torch.randn(64, 2048, device="cuda", dtype=torch.bfloat16)
ref = m(x)
def bench(q):
    torch.cuda.synchronize(); t=time.time()
    for _ in range(50): q(x)
    torch.cuda.synchronize(); return (time.time()-t)/50*1e3
cfgs=[("int8 wo", Int8WeightOnlyConfig())]
for fmt in ["plain", "tile_packed_to_4d", "preshuffled", "marlin_sparse", "opaque", "plain_int32"]:
    try:
        cfgs.append((f"int4 wo g128 {fmt}", Int4WeightOnlyConfig(group_size=128, int4_packing_format=fmt)))
    except Exception as e:
        print(f"{fmt}: config FAIL {e}", flush=True)
for name, cfg in cfgs:
    q = copy.deepcopy(m)
    try:
        quantize_(q, cfg)
        y = q(x)
        err = (y.float() - ref.float()).abs().mean().item() / ref.float().abs().mean().item()
        print(f"{name}: OK rel.err {err:.4f}  {bench(q):.3f} ms/call  weight {type(q[0].weight).__name__}", flush=True)
    except Exception as e:
        print(f"{name}: FAIL {type(e).__name__}: {str(e)[:200]}", flush=True)
print(f"bf16: {bench(m):.3f} ms/call")
