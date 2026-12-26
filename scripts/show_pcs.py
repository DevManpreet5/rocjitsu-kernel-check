"""show_pcs.py FILE.dis PRODUCER CONSUMER : instructions between two code offsets that matter for memory order."""
import re, sys
R=[(int(m[2],16),m[1].strip()) for m in (re.match(r'\s+(.*?)\s*// 0*([0-9A-F]+):',l) for l in open(sys.argv[1])) if m]
a,b=(int(x,16) for x in sys.argv[2:4]); lo,hi=min(a,b),max(a,b)
for p,i in R:
    if lo<=p<=hi:
        if p in(a,b) or re.search(r'ds_|lds|waitcnt|barrier|branch|m0',i): print(('P>' if p==a else 'C>' if p==b else '  '),hex(p),i[:120])
