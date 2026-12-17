"""Run from the repository root with a separate rerun directory as argument."""
import json,csv,math
from pathlib import Path
def read(p):
 if p.suffix=='.csv':
  with p.open() as f:return list(csv.DictReader(x for x in f if not x.startswith('#')))
 if p.suffix=='.jsonl':return {a['key']:a for a in map(json.loads,p.read_text().splitlines())}
 d=json.loads(p.read_text())
 return d.get('data',d)
def visit(a,b,lab='',stats=None):
 if isinstance(a,dict) and isinstance(b,dict):
  for k in a.keys()|b.keys():
   if k not in ['seconds','time_s','elapsed_s','runtime_s','wall_s','provenance']: visit(a.get(k),b.get(k),lab+'.'+k,stats)
 elif isinstance(a,list) and isinstance(b,list):
  if len(a)!=len(b):stats['diff'].append((lab,len(a),len(b)))
  for i,(x,y) in enumerate(zip(a,b)):visit(x,y,lab+'[%d]'%i,stats)
 elif a!=b:
  try:
   x,y=float(a),float(b)
   if x==y or (math.isnan(x) and math.isnan(y)):return
   stats['drift']+=1
   if math.isclose(x,y,rel_tol=1.e-6,abs_tol=1.e-9):return
  except:pass
  stats['diff'].append((lab,str(a)[:60],str(b)[:60]))
import sys
d=Path(sys.argv[1])/'results'
failed=False
for entry in Path('verification/compose_comparison.txt').read_text().splitlines():
 p=d/entry.split()[0]
 src=Path('results')/p.name
 a,b=read(src),read(p)
 st=dict(drift=0,diff=[])
 visit(a,b,stats=st)
 print(p.name,len(a),len(b),st['drift'],len(st['diff']),str(st['diff'][:1])[:145])
 failed |= bool(st['diff'])
sys.exit(int(failed))
