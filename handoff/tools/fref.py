import os; HERE=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); ROOT=os.path.dirname(HERE)
# greedy reference streams from llama-server on the CPU: token ids of prompt and answer, and the top logprobs
import json,sys,time,urllib.request
port,out=sys.argv[1:3]
def post(p,b): return json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}{p}",json.dumps(b).encode(),{"Content-Type":"application/json"}),timeout=3000))
doc=open(ROOT+"/src/bench_doc.txt").read(); src=open(ROOT+"/src/sample.rs").read(); readme=open(ROOT+"/README.md").read()
chat=lambda q:f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
P=[("plain","The lighthouse keeper opened the bottle and found",48),("code",chat("Write a Python class for an LRU cache with get and put."),96),("chinese",chat("用中文介绍一下长城的历史。"),64),
("rename",chat("Rename the struct Sampler to TokenPicker in this file and give back the whole file:\n\n"+src),96),("long",chat("Summarize this document:\n\n"+readme+"\n\n"+doc),64)]
res=[]
for name,text,n in P:
    toks=post("/tokenize",{"content":text,"add_special":False,"parse_special":True})["tokens"]; t=time.time()
    r=post("/completion",{"prompt":toks,"n_predict":n,"temperature":0,"top_k":1,"n_probs":5,"cache_prompt":False,"return_tokens":True,"ignore_eos":True})
    res.append({"name":name,"text":text,"prompt":toks,"answer":r["tokens"],"probs":[[(q["id"],q["logprob"]) for q in (p.get("top_logprobs") or p.get("top_probs") or [])] for p in r.get("completion_probabilities",[])]})
    print(name,len(toks),"->",len(r["tokens"]),f"{time.time()-t:.0f} s",repr(r["content"][:160]),flush=True); json.dump(res,open(out,"w"))
