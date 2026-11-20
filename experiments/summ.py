import json,glob,sys,collections
d=collections.defaultdict(list)
for f in glob.glob(f'experiments/results/{sys.argv[1]}-*.json'):
  r=json.load(open(f)); d[r['name'].rsplit('-s',1)[0]].append((round(r['val_nll'],4),r['params'],int(r['seconds'])))
for k,v in sorted(d.items(), key=lambda kv: sum(x[0] for x in kv[1])/len(kv[1])): print(f"{k:28s} {sum(x[0] for x in v)/len(v):.4f}  n={len(v)} {[x[0] for x in v]} p={v[0][1]} {v[0][2]}s")
