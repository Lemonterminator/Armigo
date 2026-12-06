import json, sys, numpy as np
from pathlib import Path
from grasp_trace import grasp
R=Path(sys.argv[1]); MJ=[Path(p) for p in sys.argv[2:]]
names={"B":"act-clean-lr1e-4-best-vote-alarm-r50-fp32","r1":"act-r1-iter-0060-vote-alarm-r50-fp32","r2":"act-r2-iter-0040-vote-alarm-r50-fp32"}
def sc(c):
    if not (c/"episode.json").exists(): return None
    g=grasp(c)
    if g is None: return None
    z=np.load(c/"branch-0"/"actions.npz"); i=g["start"]+(g["close_rel"] or g["frames"]-1)
    return z["state_f64"][i], z["action_f64"][i], json.loads((c/"episode.json").read_text())["result"]["lifted"]
def mjcase(n,s):
    for m in MJ:
        if (m/n/s/"episode.json").exists(): return m/n/s
    return MJ[0]/n/s
rows=[]
for a,n in names.items():
    for c in sorted((R/f"{n}-isaaccpu").glob("case-*")):
        s=c.name; xi=sc(c); xs=sc(R/"scripted-vote-alarm-isaaccpu"/s); xm=sc(mjcase(n,s))
        if not (xi and xs and xm): continue
        si,ai,li=xi; ss,_,ls=xs; sm,am,lm=xm
        rows.append((a,s,li,ls,lm, si[4]-ss[4], ai[1]-si[1], sm[4]-ss[4], am[1]-sm[1]))
blocked=[r for r in rows if r[6]>0.05]
print("n",len(rows),"blocked(isaac lift cmd-state>0.05):",len(blocked),"lifted among them",sum(r[2] for r in blocked),"; mujoco blocked:",sum(r[8]>0.05 for r in rows))
for r in blocked: print(r[0],r[1],"isaac",r[2],"script",r[3],"mj",r[4],"roll-vs-script %.3f (mj %.3f)"%(r[5],r[7]),"lifterr %.3f"%r[6])
ok=[r for r in rows if r[6]<=0.05]
print("|roll-script|: blocked med %.3f, others med %.3f"%(np.median([abs(r[5]) for r in blocked]) if blocked else -1,np.median([abs(r[5]) for r in ok])))
fails=[r for r in rows if not r[2] and r[3]]
print("isaac fail & script ok:",len(fails),"of which blocked",sum(r[6]>0.05 for r in fails))
