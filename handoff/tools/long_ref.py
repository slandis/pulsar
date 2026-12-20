import json,sys,time,urllib.request
port,O=sys.argv[1:3]; p=json.load(open(O+'/ref_prompt.json')); t=time.time()
r=json.load(urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{port}/completion',json.dumps({'prompt':p,'n_predict':96,'temperature':0,'top_k':1,'cache_prompt':False,'return_tokens':True}).encode(),{'Content-Type':'application/json'}),timeout=5400))
assert r['tokens']; json.dump({'60k':{'prompt':p,'tokens':r['tokens']}},open(O+'/ref60k.json','w')); print(f"reference: {len(p)} tokens read, {len(r['tokens'])} written in {time.time()-t:.0f} s: {r['content'][:200]!r}")
