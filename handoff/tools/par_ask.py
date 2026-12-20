import os; HERE=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); ROOT=os.path.dirname(HERE)
# par_ask.py PORT OUT.json [extra] : the same 8 requests one, two and four at a time, twice; `extra`: late arrivals, a client that leaves, a follow-up
import json,sys,time,threading,http.client
port,out=int(sys.argv[1]),sys.argv[2]; extra='extra' in sys.argv; R=ROOT+'/'; bad=0
src=open(R+'src/sample.rs').read(); inp=json.load(open(HERE+'/measure-out/long/inputs.json'))
Q={'lru':'Write a Python class for an LRU cache with get and put, then a set of unit tests for it.',
'rename':'Rename the struct Sampler to TokenPicker in this file and give back the whole file:\n\n'+src,
'wall':'用中文详细介绍一下长城的历史。','story':'Write a short story about a lighthouse keeper who finds a bottle with a letter in it.',
'sql':'Design a SQL schema for a library with members, books, copies and loans. Give the CREATE TABLE statements and five example queries.',
'tcp':'Explain in detail how TCP congestion control works, from slow start to fast recovery.',
'json':'Write a JSON array of 12 fictional employees with id, name, department, email and salary.',
'rust':'Write a Rust function that parses an INI file into nested maps, with error handling and comments.'}
names=list(Q); U=lambda s:[{'role':'user','content':s}]
def ask(m,n=256,leave=None,delay=0):
    time.sleep(delay); c=http.client.HTTPConnection('127.0.0.1',port,timeout=600); t=time.time()
    c.request('POST','/v1/chat/completions',json.dumps({'messages':m,'temperature':0,'max_tokens':n,'reasoning_effort':'none','stream':True,'stream_options':{'include_usage':True}}),{'Content-Type':'application/json'})
    r=c.getresponse(); a={'status':r.status,'text':'','first':None,'last':None,'t':t,'pieces':0}
    if r.status!=200: a['text']=r.read().decode()[:300]; return a
    for l in r:
        if not l.startswith(b'data: {'): continue
        d=json.loads(l[6:])
        if 'error' in d: a['status']='error in stream'; a['text']=str(d)[:300]; return a
        if d.get('usage'): a['made']=d['usage']['completion_tokens']; a['prompt']=d['usage']['prompt_tokens']
        for x in d['choices']:
            s=x['delta'].get('content')
            if s: a['last']=time.time(); a['first']=a['first'] or a['last']; a['text']+=s; a['pieces']+=1
        if leave and a['pieces']>=leave: c.close(); r.close(); a['left']=True; return a
    c.close()
    if not a.get('made') or not a['text']: a['status']='no answer'
    return a
def together(jobs):
    res=[None]*len(jobs)
    def go(i):
        try: res[i]=ask(**jobs[i])
        except Exception as x: res[i]={'status':repr(x),'text':''}
    T=[threading.Thread(target=go,args=(i,)) for i in range(len(jobs))]; [t.start() for t in T]; [t.join() for t in T]; return res
ans=[]   # kind of run, name, answer
def note(kind,name,a):
    global bad
    if a['status']!=200: print('  FAILED',kind,name,a['status'],a['text'][:200]); bad=1
    ans.append({'run':kind,'name':name,'content':None,'text':a['text'],'prompt':a.get('prompt')})
together([{'m':U('Say hello.'),'n':64}])
rate={}
for rnd,k in enumerate((1,2,4,4,2,1)):
    made=busy=0; each=[]
    for i in range(0,8,k):
        g=names[i:i+k]; rs=together([{'m':U(Q[x])} for x in g])
        for x,a in zip(g,rs): note(f'{k} at once',x,a)
        rs=[a for a in rs if a['status']==200]
        if len(rs)<k: continue
        # tokens over the time from the first text of any to the last text of all
        made+=sum(a['made']-1 for a in rs); busy+=max(a['last'] for a in rs)-min(a['first'] for a in rs); each+=[(a['made']-1)/(a['last']-a['first']) for a in rs]
    if busy: rate.setdefault(k,[]).append(made/busy); print(f'  {k} at once: {made/busy:6.1f} tok/s in all, {sum(each)/len(each):5.1f} for each (slowest {min(each):.1f})',flush=True)
if extra:
    # six for four places, a long prompt among them, arriving while others write; one client leaves in the middle
    long=inp['8k']['content']
    jobs=[{'m':U(Q['lru'])},{'m':U(Q['story']),'delay':.5},{'m':U(long),'n':120,'delay':1.5},{'m':U(Q['tcp']),'leave':20,'delay':.2},{'m':U(Q['json']),'delay':2},{'m':U(Q['rust']),'delay':2.5}]
    rs=together(jobs)
    for x,a in zip(('lru','story',None,None,'json','rust'),rs):
        if x: note('late arrivals',x,a)
    got=[w for w,c in inp['answer'].items() if f'{w}: {c}' in rs[2]['text'].lower()]
    print(f"  late arrivals: statuses {[a['status'] for a in rs]}, one client left: {rs[3].get('left',False)}; facts found in the long prompt: {len(got)} of 5")
    if rs[2]['status']!=200 or len(got)<5 or not rs[3].get('left'): bad=1
    f=together([{'m':U(Q[x])+[{'role':'assistant','content':next(a['text'] for a in ans if a['run']=='1 at once' and a['name']==x)},{'role':'user','content':'Thanks. Say in one sentence what you just wrote.'}],'n':80} for x in ('lru','story','sql','json')])
    for a in f:
        print('    follow-up:',a['status'],repr(a['text'][:110])); bad|=a['status']!=200
for a in ans: a['content']=Q[a['name']]
json.dump(ans,open(out,'w'))
for kind in ('1 at once','2 at once','4 at once','late arrivals'):
    one={x:next(a['text'] for a in ans if a['run']=='1 at once' and a['name']==x) for x in names}; s=[a for a in ans if a['run']==kind]
    if s: print(f"  {kind}: {sum(a['text']==one[a['name']] for a in s)} of {len(s)} answers word for word as alone")
sys.exit(bad)
