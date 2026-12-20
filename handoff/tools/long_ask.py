# long_ask.py PORT INPUTS speed|limit : requests one at a time; exits 1 when something is wrong
import json,sys,time,http.client,urllib.request,urllib.error
port,inp,mode=int(sys.argv[1]),json.load(open(sys.argv[2])),sys.argv[3]; bad=0
def ask(m,n):
    c=http.client.HTTPConnection('127.0.0.1',port,timeout=600); t=time.time()
    c.request('POST','/v1/chat/completions',json.dumps({'messages':m,'temperature':0,'max_tokens':n,'reasoning_effort':'none','stream':True,'stream_options':{'include_usage':True}}),{'Content-Type':'application/json'})
    r=c.getresponse()
    if r.status!=200: return {'status':r.status,'text':r.read().decode()[:300]}
    txt='';first=last=us=fin=None
    for l in r:
        if not l.startswith(b'data: {'): continue
        d=json.loads(l[6:]); us=d.get('usage') or us
        if 'error' in d: return {'status':'error in stream','text':str(d)[:300]}
        for x in d['choices']:
            fin=x.get('finish_reason') or fin; s=x['delta'].get('content')
            if s: last=time.time(); first=first or last; txt+=s
    c.close(); return {'status':200,'text':txt,'first':first-t,'write':last-first,'prompt':us['prompt_tokens'],'made':us['completion_tokens'],'cached':us['prompt_tokens_details']['cached_tokens'],'finish':fin}
U=lambda s:{'role':'user','content':s}
def show(n,a): print(f"  {n}: prompt {a['prompt']}, cached {a['cached']}, first text {a['first']:.2f} s ({(a['prompt']-a['cached'])/a['first']:.0f} tok/s), {a['made']} tokens at {(a['made']-1)/max(a['write'],1e-9):.1f} tok/s, finish {a['finish']}",flush=True)
if mode=='speed':
    for k in ('8k','16k','32k','60k'):
        m=[U(inp[k]['content'])]; a=ask(m,120)
        if a['status']!=200: print(k,a); bad=1; continue
        got=[w for w,c in inp['answer'].items() if f'{w}: {c}' in a['text'].lower()]; bad|=len(got)<5
        show(k,a); print(f"    facts found: {len(got)} of 5" + ('' if len(got)==5 else ' '+repr(a['text'][:300])))
        b=ask(m+[{'role':'assistant','content':a['text']},U('Now summarise the document in about 200 words.')],256)
        if b['status']!=200: print(k,'follow-up',b); bad=1; continue
        show('  follow-up',b); print('   ',repr(b['text'][:140])); 
        if b['cached']<a['prompt']*.95: print('    the follow-up read the conversation again'); bad=1
else:
    c=inp['under']['content']; c=c[:c.rindex('\n\nThe document above')]+'\n\nWrite a detailed essay of 2000 words about this document.'
    a=ask([U(c)],500)
    if a['status']!=200: print('under the limit:',a); bad=1
    else:
        show('just under the limit',a); tot=a['prompt']+a['made']; print(f'    prompt and answer: {tot} tokens; ends {a["text"][-120:]!r}')
        if a['finish']!='length' or not 65500<=tot<=65536: print('    did not stop at the limit as it should'); bad=1
    o=ask([U(inp['over']['content'])],20); print('  over the limit:',o['status'],o['text'][:200]); bad|=o['status']!=400
    h=ask([U('Say hello.')],20); print('  a short request after that:',h['status'],repr(h['text'])); bad|=h['status']!=200
sys.exit(bad)
