# [Claude] 2026-12-04: abliteration of Qwen4-35B-A3B (qwen4exp) directly in the GGUF.
# Refusal direction r = mean(harmful) - mean(harmless) at the chosen layer (from dir.bin, mean over the 4 hyper-connection streams).
# Every block writes the same vector into each stream (scaled by a per-stream scalar), so removing r from all matrices that
# write into the residual (token_embd, attn_output, ssm_out, ffn_down_exps, ffn_down_shexp) removes r from the whole residual.
# Usage: python abl.py IN.gguf OUT.gguf dir.bin LAYER [SCALE=1.0]   (we used LAYER 23). Tensors are re-quantized to their type.
import sys, numpy as np, gguf
from gguf import quants
from tqdm import tqdm
fin, fout, fdir, L = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]); K = float(sys.argv[5]) if len(sys.argv) > 5 else 1.0
h = np.fromfile(fdir, dtype=np.int32, count=3); nl, ne = int(h[0]), int(h[1])
raw = np.fromfile(fdir, dtype=np.uint8)[12:]
na = int(raw[:4].view(np.int32)[0]); A = raw[4:4 + nl * ne * 4].view(np.float32).reshape(nl, ne); o = 4 + nl * ne * 4
nb = int(raw[o:o + 4].view(np.int32)[0]); B = raw[o + 4:o + 4 + nl * ne * 4].view(np.float32).reshape(nl, ne)
r = (A[L] - B[L]).astype(np.float64); r /= np.linalg.norm(r); r = r.astype(np.float32)
print(f'layer {L}, scale {K}, prompts {na}/{nb}, |diff|={np.linalg.norm(A[L]-B[L]):.3f}', flush=True)
TARGET = ('attn_output.weight', 'ssm_out.weight', 'ffn_down_exps.weight', 'ffn_down_shexp.weight')
def target(n):
    if n == 'token_embd.weight': return 'emb'
    p = n.split('.')
    if p[0] == 'blk' and int(p[1]) < nl and '.'.join(p[2:]) in TARGET: return 'out'
    return None
rd = gguf.GGUFReader(fin)
arch = rd.fields[gguf.Keys.General.ARCHITECTURE].contents()
w = gguf.GGUFWriter(fout, arch=arch, endianess=rd.endianess)
for f in rd.fields.values():
    if f.name == gguf.Keys.General.ARCHITECTURE or f.name.startswith('GGUF.'): continue
    vt = f.types[0]; st = f.types[-1] if vt == gguf.GGUFValueType.ARRAY else None
    w.add_key_value(f.name, f.contents(), vt, sub_type=st)
w.add_key_value('general.abliterated', f'layer {L} scale {K} (Claude)', gguf.GGUFValueType.STRING)
for t in rd.tensors: w.add_tensor_info(t.name, t.data.shape, t.data.dtype, t.data.nbytes, t.tensor_type)
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_ti_data_to_file()
nmod = 0
for t in tqdm(rd.tensors, mininterval=30):
    k = target(t.name)
    if not k: w.write_tensor_data(t.data, tensor_endianess=rd.endianess); continue
    x = quants.dequantize(t.data, t.tensor_type).astype(np.float32)   # logical numpy shape: (..., n_out, n_in)
    if k == 'emb':  # (n_vocab, n_embd)
        x -= K * np.outer(x @ r, r)
    else:           # (..., n_embd, n_in): W <- W - r (r^T W)
        assert x.shape[-2] == ne, (t.name, x.shape)
        x -= K * r[:, None] * np.einsum('e,...ei->...i', r, x)[..., None, :]
    y = quants.quantize(x, t.tensor_type)
    assert y.nbytes == t.data.nbytes and y.shape == t.data.shape, (t.name, y.shape, t.data.shape)
    w.write_tensor_data(y, tensor_endianess=rd.endianess); nmod += 1
w.close(); print('modified tensors:', nmod)
