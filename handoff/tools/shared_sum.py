import os; HERE=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); ROOT=os.path.dirname(HERE)
import json,subprocess,sys,statistics as st
S,M=sys.argv[1:3]; runs=[]; texts=[]
for n in sys.argv[3:]:
    try: R=json.load(open(f'{S}/measure-out/shared/{n}.json'))
    except OSError: print(n,'has no results'); continue
    for r in R:
        for p in r['w']:
            during=[x for x in p if r['asked']<=x[0]<=r['first']]; before=[x for x in p if x[0]<r['asked']][10:]
            runs.append((n,r,p,before,during)); texts+=[''.join(x for _,x in before) or ' ',''.join(x for _,x in during) or ' ']
q=subprocess.run([ROOT+'/target/release/pulsar','tokenize','-m',M],input=json.dumps(texts),capture_output=True,text=True); assert q.returncode==0,q.stderr
T=[len(json.loads(l)) for l in q.stdout.splitlines() if l.strip()]; assert len(T)==len(texts)
G={}
for i,(n,r,p,b,d) in enumerate(runs):
    span=r['first']-r['asked']; t=[r['asked']]+[x[0] for x in d]+[r['first']]; gaps=[y-x for x,y in zip(t,t[1:])]
    g=G.setdefault((n,r['writers']),{'read':{},'bef':[],'dur':[],'gaps':[],'max':[]}); g['read'][r['rep']]=span
    if len(b)>5: g['bef'].append(T[2*i]/(b[-1][0]-b[0][0]))
    g['dur'].append(T[2*i+1]/span); g['gaps']+=gaps; g['max'].append(max(gaps))
print(f"{'server':14}{'writing':>8}{'prompt read, s (runs)':>26}{'each before':>12}{'each during':>12}{'pause median':>13}{'95 %':>7}{'longest':>8}")
for (n,k),g in G.items():
    q=sorted(g['gaps']); rd=list(g['read'].values())
    print(f"{n:14}{k:8}{st.mean(rd):10.1f} ({', '.join(f'{x:.1f}' for x in rd)})".ljust(48)+f"{st.mean(g['bef']):12.1f}{st.mean(g['dur']):12.1f}{st.median(q):13.2f}{q[int(.95*(len(q)-1))]:7.2f}{max(g['max']):8.2f}")
# the writers' texts must not depend on the step
same=bad=0; ref={}
for n,r,p,_,_ in runs:
    k=(r['writers'],r['w'].index(p)); x=''.join(s for _,s in p); y=ref.setdefault(k[1],x); m=min(len(x),len(y)); ok=x[:m]==y[:m]; same+=ok; bad+=not ok
    if len(x)>len(y) and ok: ref[k[1]]=x
print(f"writers' texts the same as far as both go: {same} of {same+bad}")
