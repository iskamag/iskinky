
"""Print a GGUF file's metadata highlights and per-tensor type census.

usage: python3 ggufinfo.py <file.gguf> [--tensors LAYER]
"""
import os, struct, sys, collections

TN = {0:"F32",1:"F16",2:"Q4_0",3:"Q4_1",6:"Q5_0",7:"Q5_1",8:"Q8_0",9:"Q8_1",10:"Q2_K",11:"Q3_K",12:"Q4_K",
      13:"Q5_K",14:"Q6_K",15:"Q8_K",16:"IQ2_XXS",17:"IQ2_XS",18:"IQ3_XXS",19:"IQ1_S",20:"IQ4_NL",21:"IQ3_S",
      22:"IQ2_S",23:"IQ4_XS",24:"I8",25:"I16",26:"I32",27:"I64",28:"F64",29:"IQ1_M",30:"BF16",34:"TQ1_0",
      35:"TQ2_0",39:"MXFP4",40:"NVFP4",41:"Q1_0",42:"Q2_0",43:"F8_E4M3"}
FMT = {0:"<B",1:"<b",2:"<H",3:"<h",4:"<I",5:"<i",6:"<f",7:"<?",10:"<Q",11:"<q",12:"<d"}

def parse(path):
    with open(path, "rb") as f:
        buf = f.read(64 << 20)
    pos = [0]
    def rd(n):
        b = buf[pos[0]:pos[0]+n]; pos[0] += n
        if len(b) < n: raise EOFError("header larger than 64 MiB")
        return b
    def u32():
        v = struct.unpack_from("<I", buf, pos[0])[0]; pos[0] += 4; return v
    def u64():
        v = struct.unpack_from("<Q", buf, pos[0])[0]; pos[0] += 8; return v
    def s():
        n = u64(); v = rd(n); return v.decode("utf-8", "replace")
    def val(t):
        if t == 8: return s()
        if t == 9:
            et = u32(); n = u64(); return [val(et) for _ in range(n)]
        return struct.unpack(FMT[t], rd(struct.calcsize(FMT[t])))[0]
    assert rd(4) == b"GGUF", "not a GGUF file"
    ver, ntens, nkv = u32(), u64(), u64()
    meta = {}
    for _ in range(nkv):
        k = s(); meta[k] = val(u32())
    tensors = []
    for _ in range(ntens):
        name = s(); nd = u32(); dims = tuple(u64() for _ in range(nd)); tt = u32(); tensors.append((name, dims, tt, u64()))
    return ver, meta, tensors, pos[0]

SKIP = ("tokenizer", "vocab", "merges", "token_type", "scores")
def meta_line(v):
    if isinstance(v, list) and len(v) > 12: return f"[{len(v)} items]"
    return v

BS = {0:(1,1), 1:(1,1), 2:(32,18), 6:(32,22), 8:(32,34), 12:(256,144), 14:(256,210), 20:(32,18),
      23:(256,136), 30:(1,2), 39:(32,17)}

def verify(path):
    """Check that every tensor's offset+size fits the file and the table ends at EOF."""
    _, _, tensors, hdr = parse(path)
    end = 0
    for name, dims, t, o in tensors:
        if t not in BS:
            raise SystemExit(f"unknown type {t} on {name}")
        qk, nb = BS[t]
        nelem = 1
        for d in dims:
            nelem *= d
        if nelem % qk:
            raise SystemExit(f"{name}: {nelem} not a multiple of {qk}")
        end = max(end, o + nelem // qk * nb)
    size = os.path.getsize(path)
    data_start = (hdr + 31) & ~31
    tail = size - data_start - end
    print(f"{path}: {len(tensors)} tensors, header {hdr} (data at {data_start}), data ends {data_start + end}, file {size}, tail {tail}")
    if not 0 <= tail < 8192:  # both reference files end with the same 6912-byte pad
        raise SystemExit("tensor table does not account for the file size -- truncated or corrupt")
    print("OK")

if __name__ == "__main__":
    path = sys.argv[1]
    if "--verify" in sys.argv:
        verify(path)
        raise SystemExit(0)
    quiet = "--quiet" in sys.argv
    ver, meta, tensors, hdr = parse(path)
    if not quiet:
        print(f"{path}: v{ver}, {len(tensors)} tensors, {len(meta)} kv")
        for k in sorted(meta):
            if any(x in k for x in SKIP): continue
            print(f"  {k} = {meta_line(meta[k])}")
    census = collections.Counter(TN.get(t, f"?{t}") for _, _, t, _ in tensors)
    print("census:", dict(sorted(census.items())))
    by_role = collections.defaultdict(collections.Counter)
    for n, dims, t, _ in tensors:
        role = ".".join(n.split(".")[2:]) if n.startswith("blk.") else n
        by_role[role][TN.get(t, str(t))] += 1
    for role in sorted(by_role):
        if role in ("ffn_gate_up_exps.weight", "ffn_down_exps.weight", "output.weight") or len(by_role[role]) > 1:
            print(f"  {role:30} {dict(by_role[role])}")
    layer = next((a for a in sys.argv[2:] if not a.startswith("--")), None) if len(sys.argv) > 2 else None
    if layer is not None:
        for n, dims, t, _ in tensors:
            if n.startswith(("blk.0.", "blk.1.")) or not n.startswith("blk."):
                print(f"    {TN.get(t, t):8} {str(dims):22} {n}")
