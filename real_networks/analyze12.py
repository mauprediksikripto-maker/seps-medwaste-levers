import json,glob,numpy as np,pandas as pd
CLS={"metro":("Lampung","urban"),"bandarlampung":("Lampung","urban"),"lampungselatan":("Lampung","peri-urban"),"pesawaran":("Lampung","rural"),
"lampungtimur":("Lampung","rural"),"sleman":("DI Yogyakarta","peri-urban"),"sleman_mix":("DI Yogyakarta","peri-urban"),"yogyakarta":("DI Yogyakarta","urban"),
"gunungkidul":("DI Yogyakarta","rural"),"gunungkidul_mix":("DI Yogyakarta","rural"),"palangkaraya":("Kalimantan Tengah","urban-sparse"),"kapuas":("Kalimantan Tengah","remote"),
"kupang":("Nusa Tenggara Timur","urban"),"sumbatimur":("Nusa Tenggara Timur","remote-island")}
meta=[];rows=[]
for p in sorted(glob.glob("data/*/instance_osm.json")):
    reg=p.split("/")[1]; d=json.load(open(p)); D=np.array(d["D_km"]); D=(D+D.T)/2; N=len(d["kinds"])
    nn=np.where(np.eye(N+1,dtype=bool),np.inf,D)[1:,1:].min(1)
    k=pd.Series(d["kinds"]).value_counts()
    meta.append(dict(region=reg,prov=CLS[reg][0],cls=CLS[reg][1],N=N,area_km2=round(d.get("area_km2") or 0),
        dens=round(100*N/(d.get("area_km2") or 1),2),median_nn_km=round(float(np.median(nn)),2),mean_depot_km=round(float(D[0,1:].mean()),1),
        **{f"n_{t}":int(k.get(t,0)) for t in ("RI","RJ","KL","PM")}))
    rp=f"data/{reg}/results.jsonl"
    try:
        for l in open(rp):
            r=json.loads(l); r["region"]=reg; rows.append(r)
    except FileNotFoundError: pass
meta=pd.DataFrame(meta).set_index("region")
df=pd.DataFrame(rows).drop_duplicates(["region","job_key","scenario"],keep="last")
df["rk"]=df.region+"|"+df.job_key
ref=df[df.scenario=="compliant_3day"].set_index("rk")
df["save"]=100-df.km_month/df.rk.map(ref.km_month)*100
lev=["dfc","truep","report0.8","report0.95","freezers25_random","freezers25_detour","freezers50_random","freezers50_detour"]
out={}
for st in ("sched","iid"):
    d=df[(df.structure==st)&df.scenario.isin(lev)]
    m=d.groupby(["region","scenario"]).save.mean().unstack()[lev].round(1)
    late=(d.groupby(["region","scenario"]).late.max().unstack()[lev]*100).round(2)
    w=d.pivot_table(index=["region","seed"],columns="scenario",values="save")
    win=(w.freezers25_detour>w["report0.95"]).groupby("region").agg(["sum","count"])
    tgt=(w.freezers25_detour>w.freezers25_random).groupby("region").sum()
    m["F25det>R95"]=win["sum"].astype(str)+"/"+win["count"].astype(str); m["det>rand"]=tgt
    m=meta.join(m,how="inner").sort_values("dens",ascending=False)
    out[st]=m; print(f"\n=== {st} ==="); print(m.drop(columns=["prov"]).to_string())
    print("max late% per lever:",late.max().to_dict())
    print("n jobs per region:",d.groupby("region").seed.nunique().to_dict())
meta.to_csv("regions_meta12.csv"); out["sched"].to_csv("lever_by_region_sched.csv"); out["iid"].to_csv("lever_by_region_iid.csv")
df.to_csv("multi12_long.csv",index=False)
