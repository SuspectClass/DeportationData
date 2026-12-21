import json, datetime as dt
import pandas as pd
D="/Users/sgifford/Documents/DeportationData/data/yip"
CITY={"KAEX":"Alexandria, LA","KMKE":"Milwaukee, WI","KBUF":"Buffalo, NY","KYNG":"Youngstown, OH","KCAK":"Akron, OH","KMIA":"Miami, FL","KOPF":"Miami, FL","KSCE":"State College, PA","KBWI":"Baltimore, MD","KMDT":"Harrisburg, PA","KTYS":"Knoxville, TN","KCRW":"Charleston, WV","KIAD":"Washington, DC","KDCA":"Washington, DC","KOMA":"Omaha, NE","KEWR":"Newark, NJ","KGRK":"Killeen, TX","KILE":"Killeen, TX","KHRL":"Harlingen, TX","KIND":"Indianapolis, IN","KOKC":"Oklahoma City, OK","KDEN":"Denver, CO","KRIC":"Richmond, VA","KMSP":"Minneapolis, MN","KELP":"El Paso, TX","KABQ":"Albuquerque, NM","KYIP":"Ypsilanti, MI"}
seg=pd.read_csv(D+"/yip_outbound_route_segments_by_day_2026.csv")
m=pd.read_csv("/private/tmp/claude-501/s/346495369280/scratchpad/faa/ex/MASTER.txt",dtype=str,skipinitialspace=True,index_col=False)
m.columns=[c.strip() for c in m.columns]
m["hex"]=m["MODE S CODE HEX"].str.strip().str.lower(); m["reg"]="N"+m["N-NUMBER"].str.strip()
ref=pd.read_csv("/private/tmp/claude-501/s/346495369280/scratchpad/faa/ex/ACFTREF.txt",dtype=str,skipinitialspace=True,index_col=False)
ref.columns=[c.strip() for c in ref.columns]
m=m.merge(ref[["CODE","MFR","MODEL","NO-SEATS"]],left_on="MFR MDL CODE",right_on="CODE",how="left")
fa=m.set_index("hex")[["reg","NAME","MFR","MODEL","NO-SEATS"]]
def load(day,kind):
    p=f"{D}/opensky/KYIP_{day}_{kind}.json"
    try: return json.load(open(p))["flights"]
    except FileNotFoundError: return None
def t(x): return dt.datetime.fromtimestamp(x,dt.UTC).strftime("%H:%M")
rows=[]
for day,g in seg.groupby("date"):
    arr,dep=load(day,"arrival"),load(day,"departure")
    if arr is None or dep is None: continue
    for _,r in g.iterrows():
        cands=[]
        for a in arr:
            o=CITY.get(a.get("estDepartureAirport") or "")
            if o!=r.previous_city: continue
            ds=[d for d in dep if d["icao24"]==a["icao24"] and d["firstSeen"]>=a["firstSeen"]]
            d=min(ds,key=lambda x:x["firstSeen"]) if ds else None
            cands.append((a,d))
        for a,d in cands or [(None,None)]:
            f=fa.loc[a["icao24"]] if a is not None and a["icao24"] in fa.index else None
            rows.append(dict(date=day,previous_city=r.previous_city,next_city=r.next_city,hex=a and a["icao24"],callsign=a and a.get("callsign"),
              arr_from=a and a.get("estDepartureAirport"),arr_time=a and t(a["lastSeen"]),dep_to=d and d.get("estArrivalAirport"),dep_callsign=d and d.get("callsign"),dep_time=d and t(d["firstSeen"]),
              reg=None if f is None else f.reg,owner=None if f is None else f.NAME,model=None if f is None else f"{f.MFR} {f.MODEL}",seats=None if f is None else f["NO-SEATS"]))
out=pd.DataFrame(rows); out.to_csv("/private/tmp/claude-501/s/346495369280/scratchpad/match/candidates.csv",index=False)
n=out.groupby(["date","previous_city","next_city"]).hex.apply(lambda s:s.notna().sum()).rename("n_cand").reset_index()
print("segments with cached days:",len(n),"| with >=1 candidate:",(n.n_cand>=1).sum(),"| exactly 1:",(n.n_cand==1).sum(),"| 0:",(n.n_cand==0).sum())
print(n.n_cand.value_counts().sort_index().to_dict())
