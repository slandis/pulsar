import os; HERE=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); ROOT=os.path.dirname(HERE)
# shared_ask.py PORT OUT WRITERS... : a long prompt arrives while WRITERS others write; twice each. Raw times go to OUT, tokens are counted later
import json,sys,time,threading,http.client
port,out=int(sys.argv[1]),sys.argv[2]; inp=json.load(open(HERE+'/measure-out/long/inputs.json')); bad=0
W=['Write a very long and detailed novel chapter, at least 5000 words, about a lighthouse keeper in a storm.',
'Write a very long and thorough textbook chapter, at least 5000 words, on how operating systems manage memory.',
'Write a very long and detailed history, at least 5000 words, of sea trade from antiquity to the container ship.']
class Ask(threading.Thread):
    def __init__(s,text,n): super().__init__(daemon=True); s.text,s.n=text,n; s.p=[]; s.stop=False; s.err=None; s.done=False; s.ready=threading.Event(); s.t0=0
    def run(s):
        try:
            c=http.client.HTTPConnection('127.0.0.1',port,timeout=600); s.t0=time.time()
            c.request('POST','/v1/chat/completions',json.dumps({'messages':[{'role':'user','content':s.text}],'temperature':0,'max_tokens':s.n,'reasoning_effort':'none','stream':True}),{'Content-Type':'application/json'})
            r=c.getresponse()
            if r.status!=200: s.err=r.read().decode()[:200]; return
            for l in r:
                if not l.startswith(b'data: {'): continue
                d=json.loads(l[6:])
                if 'error' in d: s.err=str(d)[:200]; return
                for x in d['choices']:
                    if x['delta'].get('content'): s.p.append((time.time(),x['delta']['content']))
                if len(s.p)>=60: s.ready.set()
                if s.stop: r.close(); c.close(); return
            s.done=True
        except Exception as x: s.err=repr(x)
        finally: s.ready.set()
w=Ask('Say hello.',20); w.start(); w.join()
res=[]
for k in map(int,sys.argv[3:]):
    for rep in (1,2):
        ws=[Ask(q,6000) for q in W[:k]]; [w.start() for w in ws]; [w.ready.wait() for w in ws]
        L=Ask(f'Copy {rep} for {k} readers.\n\n'+inp['8k']['content'],80); L.start(); L.join()
        early=[w.done for w in ws]
        for w in ws: w.stop=True
        for w in ws: w.join(60)
        err=[w.err for w in ws+[L] if w.err]; txt=''.join(x for _,x in L.p)
        got=sum(f'{a}: {b}' in txt.lower() for a,b in inp['answer'].items())
        if err or any(early) or got<5 or not L.p: print('  WRONG',k,rep,err,'writers ended early:',early,'facts',got,repr(txt[:100])); bad=1; continue
        res.append({'writers':k,'rep':rep,'asked':L.t0,'first':L.p[0][0],'w':[w.p for w in ws]})
        print(f'  {k} writing, run {rep}: long prompt read after {L.p[0][0]-L.t0:.1f} s',flush=True)
json.dump(res,open(out,'w')); sys.exit(bad)
