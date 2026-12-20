# longpar_ask.py PORT INPUTS CTX full|brief OUT.json : long prompts with two requests at once; exits 1 when something is wrong
import json,re,sys,time,threading,http.client,statistics
port,inp,CTX,mode,out=int(sys.argv[1]),json.load(open(sys.argv[2])),int(sys.argv[3]),sys.argv[4],sys.argv[5]; bad=0; log=[]
U=lambda s:{'role':'user','content':s}
def wrong(*a):
    global bad
    bad=1; print('    WRONG:',*a,flush=True)
def ask(m,n,ev=None):
    a={'status':None,'text':'','p':[],'t':time.time()}
    try:
        c=http.client.HTTPConnection('127.0.0.1',port,timeout=1500)
        c.request('POST','/v1/chat/completions',json.dumps({'messages':m,'temperature':0,'max_tokens':n,'reasoning_effort':'none','stream':True,'stream_options':{'include_usage':True}}),{'Content-Type':'application/json'})
        r=c.getresponse(); a['status']=r.status
        if r.status!=200: a['text']=r.read().decode()[:300]; return a
        for l in r:
            if not l.startswith(b'data: {'): continue
            d=json.loads(l[6:])
            if 'error' in d: a['status']='error in stream'; a['text']=str(d)[:300]; return a
            u=d.get('usage')
            if u: a.update(prompt=u['prompt_tokens'],made=u['completion_tokens'],cached=u['prompt_tokens_details']['cached_tokens'])
            for x in d['choices']:
                a['finish']=x.get('finish_reason') or a.get('finish'); s=x['delta'].get('content')
                if s: a['p'].append((time.time(),len(s))); a['text']+=s
                if ev and len(a['p'])>=40: ev.set()
        c.close()
        if not a['p'] or not a.get('made'): a['status']='no answer'
    except Exception as x: a['status']=repr(x)
    finally:
        if ev: ev.set()
    return a
def together(jobs):
    res=[None]*len(jobs)
    def go(i): res[i]=ask(*jobs[i])
    T=[threading.Thread(target=go,args=(i,)) for i in range(len(jobs))]; [t.start() for t in T]; [t.join() for t in T]; return res
def show(n,a):
    log.append({'name':n,**a})
    if a['status']!=200: wrong(n,a['status'],a['text'][:200]); return False
    f,l=a['p'][0][0],a['p'][-1][0]
    print(f"  {n}: prompt {a['prompt']}, cached {a['cached']}, first text {f-a['t']:.2f} s, {a['made']} tokens at {(a['made']-1)/max(l-f,1e-9):.1f} tok/s, finish {a['finish']}",flush=True); return True
def total(rs):
    if all(a['status']==200 for a in rs):
        read=sum(a['prompt']-a['cached'] for a in rs); t0=min(a['t'] for a in rs); f=max(a['p'][0][0] for a in rs); l=max(a['p'][-1][0] for a in rs)
        print(f"    both: {read} tokens read by {f-t0:.1f} s ({read/(f-t0):.0f} tok/s in all), everything done after {l-t0:.1f} s",flush=True)
def facts(n,a):
    g=[w for w,c in inp['answer'].items() if f'{w}: {c}' in a['text'].lower()]; print(f'    {n}: facts found {len(g)} of 5',flush=True)
    if len(g)<5: wrong(n,repr(a['text'][:200]))
size={'8k':8160,'16k':16368,'32k':32741,'60k':59990}
K=max((k for k in size if size[k]+700<=CTX),key=size.get); doc=inp[K]['content']
P={x:[U(f'Copy {x}.\n\n'+doc)] for x in 'AB'}; SUM=U('Now summarise the document in about 200 words.')
show('warm-up',ask([U('Say hello.')],20))
print(f'-- two prompts of {K} at once',flush=True)
first=together([(P[x],120) for x in 'AB']); ok=True
for x,a in zip('AB',first):
    ok&=show(x,a)
    if a['status']==200:
        facts(x,a)
        if a['cached']>1000: wrong(x,'was not read in full')
total(first)
if ok:
    print('-- their follow-ups at once',flush=True)
    F={x:P[x]+[{'role':'assistant','content':a['text']},SUM] for x,a in zip('AB',first)}
    fol=together([(F[x],256) for x in 'AB'])
    for x,a in zip('AB',fol):
        if show(x,a):
            print('     ',repr(a['text'][:110]))
            if a['cached']<size[K]*.95: wrong('the follow-up read the conversation again')
    if all(a['status']==200 for a in fol):
        s=min(a['p'][0][0] for a in fol); l=max(a['p'][-1][0] for a in fol); print(f"    both: {sum(a['made']-1 for a in fol)/(l-s):.1f} tok/s written in all")
if mode=='full':
    print('-- the same alone',flush=True)
    for a in together([(([U('Write one sentence about rivers.')]),40),(([U('Write one sentence about mountains.')]),40)]): show('something else first',a)
    for i,x in enumerate('AB'):
        a=ask(P[x],120)
        if show(x,a):
            facts(x,a)
            if a['cached']>1000: wrong(x,'was not read in full')
            print('    word for word as with two at once:',a['text']==first[i]['text'])
            if ok and a['text']==first[i]['text']:
                b=ask(F[x],256)
                if show(x+' follow-up',b):
                    t,u=b['text'],fol[i]['text']; n=next((j for j,(p,q) in enumerate(zip(t,u)) if p!=q),min(len(t),len(u)))
                    print(f'    word for word as with two at once: {t==u}'+('' if t==u else f' (same for {n} of {len(t)} characters)'))
    print(f'-- a prompt of {K} arrives while another request writes',flush=True)
    ev=threading.Event(); box=[]
    w=threading.Thread(target=lambda: box.append(ask([U('Write a very long and detailed novel chapter, at least 5000 words, about a lighthouse keeper in a storm.')],1500,ev))); w.start(); ev.wait()
    L=ask([U('Copy C.\n\n'+doc)],120); w.join(); W=box[0]
    if show('long prompt',L): facts('long prompt',L)
    if show('writer',W) and L['status']==200:
        t0,t1=L['t'],L['p'][0][0]; p=W['p']
        if p[-1][0]<t1: wrong('the writer ended before the prompt was read')
        t1=min(t1,p[-1][0]); per=W['made']/sum(c for _,c in p)
        rate=lambda a,b: sum(c for t,c in p if a<t<=b)*per/max(b-a,1e-9)
        gap=[b[0]-a[0] for a,b in zip(p,p[1:]) if b[0]>t0 and a[0]<t1 and b[0]-a[0]>.02]   # pieces of one pass come together
        print(f'    writer: about {rate(p[0][0],t0):.0f} tok/s before, {rate(t0,t1):.1f} while the prompt is read; pauses then usually {statistics.median(gap):.2f} s, longest {max(gap):.2f} s')
    print('-- both up to the limit at once',flush=True)
    base=inp['over']['content']; base=base[:base.rindex('\n\nThe document above')]; end='\n\nWrite a detailed essay of 2000 words about this document.'
    make=lambda x,n: [U(f'Copy {x}.\n\n'+base[:n]+end)]
    n=len(base); cnt=None
    for _ in range(6):     # a refusal names the count and costs nothing
        a=ask(make('D',n),1)
        m=re.search(r'prompt has (\d+) tokens',a['text'])
        if a['status']!=400 or not m: break
        cnt,used=int(m[1]),n
        if cnt<CTX*1.02: break
        n=int(n*CTX*1.008/cnt)
    if not cnt: wrong('a prompt over the limit was not refused',a['status'],a['text'][:200])
    else:
        print(f'    refused: {cnt} tokens with a context of {CTX}')
        n=used-int((cnt-CTX+250)*used/cnt)
        rs=together([(make(x,n),3000) for x in 'DE']+[(make('F',len(base)),5)])
        for x,a in zip('DE',rs):
            if show(x,a):
                print(f"    prompt and answer: {a['prompt']+a['made']} of {CTX}")
                if a['finish']=='length' and a['prompt']+a['made']!=CTX: wrong('stopped away from the limit')
                if a['finish']!='length': print('    it ended by itself before the limit')
        total(rs[:2])
        if rs[2]['status']!=400: wrong('too long a prompt beside them was not refused',rs[2]['status'])
        else: print('    a prompt that is too long beside them: refused')
    show('a short request after that',ask([U('Say hello.')],20))
json.dump(log,open(out,'w')); sys.exit(bad)
