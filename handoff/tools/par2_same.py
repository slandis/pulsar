# every answer of the two-card servers against the one three cards gave alone, without drafts
import json,sys
S=sys.argv[1]; ref={a['name']:a['text'] for a in json.load(open(S+'/measure-out/par/plain.json')) if a['run']=='1 at once'}
for n in sys.argv[2:]:
    try: A=json.load(open(f'{S}/measure-out/par2/{n}.json'))
    except OSError: print(f'  {n}: no answers'); continue
    for k in dict.fromkeys(a['run'] for a in A):
        g=[a for a in A if a['run']==k]; d=[a for a in g if a['text']!=ref[a['name']]]
        print(f"  {n}, {k}: {len(g)-len(d)} of {len(g)} answers as on three cards")
        for a in d[:4]:
            x,y=a['text'],ref[a['name']]; i=next((i for i,(p,q) in enumerate(zip(x,y)) if p!=q),min(len(x),len(y))); print(f"     {a['name']} parts at character {i} of {len(y)}: {x[max(0,i-30):i+30]!r} | {y[max(0,i-30):i+30]!r}")
