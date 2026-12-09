# Fuse per-layer projection weights that share the same input into single tensors
# that llama.cpp's qwen35 loader understands natively:
#   linear-attn layers: attn_qkv + attn_gate -> attn_qkv_gate ; ssm_beta + ssm_alpha -> ssm_beta_alpha
#   full-attn layers:   attn_q + attn_k + attn_v -> attn_qkv
# Pure byte concatenation of row-major quantized rows => numerically identical weights.
import sys, re
import numpy as np
import gguf

src, dst = sys.argv[1], sys.argv[2]
r = gguf.GGUFReader(src)
arch = r.fields[gguf.Keys.General.ARCHITECTURE].contents()
w = gguf.GGUFWriter(dst, arch, endianess=r.endianess)

for f in r.fields.values():
    if f.name == gguf.Keys.General.ARCHITECTURE or f.name.startswith('GGUF.'):
        continue
    vt = f.types[0]
    st = f.types[-1] if vt == gguf.GGUFValueType.ARRAY else None
    w.add_key_value(f.name, f.contents(), vt, sub_type=st)

T = {t.name: t for t in r.tensors}
groups = []  # (new_name, [parts])
consumed = set()
layers = sorted({int(m.group(1)) for n in T for m in [re.match(r'blk\.(\d+)\.', n)] if m})
for il in layers:
    p = f'blk.{il}.'
    if p + 'attn_qkv.weight' in T and p + 'attn_gate.weight' in T:
        groups.append((p + 'attn_qkv_gate.weight', [p + 'attn_qkv.weight', p + 'attn_gate.weight']))
    if p + 'ssm_beta.weight' in T and p + 'ssm_alpha.weight' in T:
        groups.append((p + 'ssm_beta_alpha.weight', [p + 'ssm_beta.weight', p + 'ssm_alpha.weight']))
    if all(p + f'attn_{x}.weight' in T for x in 'qkv'):
        groups.append((p + 'attn_qkv.weight', [p + f'attn_{x}.weight' for x in 'qkv']))

fused = {}
for new, parts in groups:
    ts = [T[n] for n in parts]
    if len({t.tensor_type for t in ts}) != 1 or len({int(t.shape[0]) for t in ts}) != 1:
        print("skip (mixed types):", new, [t.tensor_type.name for t in ts])
        continue
    fused[new] = ts
    consumed.update(parts)

out = []  # (name, tensor_type, data_or_list)
emitted = set()
for t in r.tensors:
    if t.name in consumed:
        # emit fused tensor at position of its first part
        for new, ts in fused.items():
            if ts[0].name == t.name and new not in emitted:
                out.append((new, ts[0].tensor_type, [x.data for x in ts]))
                emitted.add(new)
        continue
    out.append((t.name, t.tensor_type, [t.data]))

for name, tt, datas in out:
    shape = (sum(d.shape[0] for d in datas),) + tuple(datas[0].shape[1:])
    nbytes = sum(d.nbytes for d in datas)
    w.add_tensor_info(name, shape, datas[0].dtype, nbytes, tt)

w.write_header_to_file()
w.write_kv_data_to_file()
w.write_ti_data_to_file()
for name, tt, datas in out:
    w.write_tensor_data(np.concatenate(datas, axis=0) if len(datas) > 1 else datas[0], tensor_endianess=r.endianess)
w.close()
print(f"fused {len(fused)} groups, {len(out)} tensors written")
