"""races.py LOG... : group RACE lines by kernel, conflict type and code offset"""
import sys, collections
for f in sys.argv[1:]:
    c = collections.Counter(); siz = {}
    for l in open(f, errors="replace"):
        if l.startswith("RACE"):
            d = dict(x.split("=", 1) for x in l.split() if "=" in x); b = int(d["code_base"], 16)
            c[(d["kernel"][:60], d["type"], d["conflict"], "same wave" if d["wave"] == d["producer_wave"] else "other wave")] += 1
            siz.setdefault((d["kernel"][:60], d["type"], d["conflict"]), set()).add((hex(int(d["producer_pc"], 16) - b), hex(int(d["consumer_pc"], 16) - b)))
    for k, v in c.most_common(): print(f"{f.split('/')[-1][:-4]:70} {v:5} {' '.join(k)}  code pairs={len(siz[k[:3]])} e.g. {sorted(siz[k[:3]])[0]}")
