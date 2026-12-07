# [Claude] 2026-12-04: merges the MTP head (the ggml-org mtp-*.gguf sidecar, blk.40) into the main GGUF, like Unsloth's files:
# block_count 41, nextn_predict_layers 1, compress_ratios / recurrent_layers from the sidecar; main tensors untouched (byte copies).
# Usage: python mtp_merge.py MAIN.gguf MTP.gguf OUT.gguf
import sys, gguf
from tqdm import tqdm
A = gguf.GGUFReader(sys.argv[1]); B = gguf.GGUFReader(sys.argv[2])
arch = A.fields[gguf.Keys.General.ARCHITECTURE].contents()
TAKE = {f'{arch}.block_count', f'{arch}.attention.compress_ratios', f'{arch}.attention.recurrent_layers', f'{arch}.nextn_predict_layers'}
w = gguf.GGUFWriter(sys.argv[3], arch=arch, endianess=A.endianess)
def add(f):
    vt = f.types[0]; st = f.types[-1] if vt == gguf.GGUFValueType.ARRAY else None
    w.add_key_value(f.name, f.contents(), vt, sub_type=st)
for f in A.fields.values():
    if f.name == gguf.Keys.General.ARCHITECTURE or f.name.startswith('GGUF.') or f.name in TAKE: continue
    add(f)
for k in sorted(TAKE): add(B.fields[k])
names = {t.name for t in A.tensors}
extra = [t for t in B.tensors if t.name not in names]
T = list(A.tensors) + extra
for t in T: w.add_tensor_info(t.name, t.data.shape, t.data.dtype, t.data.nbytes, t.tensor_type)
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_ti_data_to_file()
for t in tqdm(T, mininterval=30): w.write_tensor_data(t.data, tensor_endianess=A.endianess)
w.close(); print('tensors:', len(A.tensors), '+', len(extra), 'from MTP')
