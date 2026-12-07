# [Claude] 2026-12-07 (idea from mistral.rs: fuse small projections that share the same input). RESULT: no gain (65.1 vs 65.4 t/s).
# Rewrites the Qwen 27B GGUF without re-quantization (Q8_0 bytes are concatenated along rows):
#   GDN layers:        attn_qkv + attn_gate  -> attn_qkv_gate   ;  ssm_beta + ssm_alpha -> ssm_beta_alpha
#   attention layers:  attn_q + attn_k + attn_v -> attn_qkv       (including the MTP layer)
# llama.cpp already knows these names for qwen35, including per-segment splitting with -sm tensor.
# Usage: repack_fuse_q8.py IN.gguf OUT.gguf   (set GGUF_PY to llama.cpp's gguf-py if the pip package is older)
import sys, numpy as np
sys.path.insert(0, __import__('os').environ.get('GGUF_PY', ''))
import gguf
from tqdm import tqdm

src, dst = sys.argv[1], sys.argv[2]
r = gguf.GGUFReader(src)
arch = r.fields['general.architecture'].contents()
w = gguf.GGUFWriter(dst, arch, endianess=r.endianess)
for f in r.fields.values():
    if f.name == gguf.Keys.General.ARCHITECTURE or f.name.startswith('GGUF.'):
        continue
    vt = f.types[0]; st = f.types[-1] if vt == gguf.GGUFValueType.ARRAY else None
    w.add_key_value(f.name, f.contents(), vt, sub_type=st)

T = {t.name: t for t in r.tensors}
groups = []  # (new name, [source names])
for n in T:
    if n.endswith('.attn_qkv.weight') and n.replace('attn_qkv', 'attn_gate') in T:
        groups.append((n.replace('attn_qkv', 'attn_qkv_gate'), [n, n.replace('attn_qkv', 'attn_gate')]))
    if n.endswith('.ssm_beta.weight'):
        groups.append((n.replace('ssm_beta', 'ssm_beta_alpha'), [n, n.replace('ssm_beta', 'ssm_alpha')]))
    if n.endswith('.attn_q.weight'):
        groups.append((n.replace('attn_q', 'attn_qkv'), [n, n.replace('attn_q', 'attn_k'), n.replace('attn_q', 'attn_v')]))
consumed = {s for _, ss in groups for s in ss}
first = {ss[0]: (nn, ss) for nn, ss in groups}

out = []  # (name, data getter, type, shape, dtype, bytes)
for t in r.tensors:
    if t.name in first:
        nn, ss = first[t.name]
        parts = [T[s] for s in ss]
        assert len({p.tensor_type for p in parts}) == 1 and len({p.data.shape[1:] for p in parts}) == 1, nn
        out.append((nn, (lambda ps=parts: np.concatenate([p.data for p in ps], axis=0)), parts[0].tensor_type,
                    (sum(p.data.shape[0] for p in parts),) + tuple(parts[0].data.shape[1:]), parts[0].data.dtype, sum(p.n_bytes for p in parts)))
    elif t.name not in consumed:
        out.append((t.name, (lambda tt=t: tt.data), t.tensor_type, t.data.shape, t.data.dtype, t.n_bytes))

print(f'fused groups: {len(groups)}; tensors {len(r.tensors)} -> {len(out)}')
for nn, _, tt, sh, dt, nb in out:
    w.add_tensor_info(nn, sh, dt, nb, tt)
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_ti_data_to_file()
bar = tqdm(total=sum(o[5] for o in out), unit='B', unit_scale=True, mininterval=30)
for nn, get, *_ , nb in out:
    w.write_tensor_data(get(), tensor_endianess=r.endianess); bar.update(nb)
w.close()
print('done')
