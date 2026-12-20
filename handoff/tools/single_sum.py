# tokens/s by prompt from the servers' own logs, and the answers against those without drafts
import json,re,sys,statistics as st
O=sys.argv[1]+'/measure-out/'; ref={a['name']:a['text'] for a in json.load(open(O+'par/plain.json')) if a['run']=='1 at once'}
names=list(dict.fromkeys(a['name'] for a in json.load(open(O+'par/plain.json')))); sp={}; tot={}; dr={}; more={}
for n in ('mtp-1','dflash-1','dflash-2','mtp-2'):
    k=n.split('-')[0]; L=[m for m in (re.search(r'^prompt (\d+) .*read (\d+) in ([\d.]+) s.*wrote (\d+) in ([\d.]+) s.*drafts (\d+)/(\d+)',l) for l in open(O+f'single/serve-{n}.txt')) if m]
    assert len(L)==19,(n,len(L))   # hello, 8 prompts twice, the long one and its follow-up
    for i,m in enumerate(L[1:17]): sp.setdefault((names[i%8],k),[]).append((int(m[4])-1)/float(m[5])); tot.setdefault(k,[]).append((int(m[4])-1,float(m[5])))
    dr.setdefault(k,[]).extend((int(m[6]),int(m[7])) for m in L[1:17]); more.setdefault(k,[]).append((float(L[17][3]),(int(L[18][4])-1)/float(L[18][5])))
    A=json.load(open(O+f'single/{n}.json')); d=[a['name'] for a in A if a['text']!=ref[a['name']]]; print(f"  {n}: {len(A)-len(d)} of {len(A)} answers as without drafts {d or ''}")
print(f"{'prompt':10}{'MTP':>20}{'with DFlash2':>20}{'change':>9}")
for x in names:
    a,b=sp[x,'mtp'],sp[x,'dflash']; print(f"{x:10}{st.mean(a):8.1f} ({min(a):.1f}-{max(a):.1f}){st.mean(b):8.1f} ({min(b):.1f}-{max(b):.1f}){100*(st.mean(b)/st.mean(a)-1):+8.1f} %")
for k in ('mtp','dflash'):
    t=tot[k]; print(f"{k}: all {sum(x for x,_ in t)/sum(y for _,y in t):.1f} tok/s; drafts that stood {sum(a for a,_ in dr[k])} of {sum(b for _,b in dr[k])}; prompt of 8160 read in {[x for x,_ in more[k]]} s, follow-up written at {[round(y,1) for _,y in more[k]]} tok/s")
