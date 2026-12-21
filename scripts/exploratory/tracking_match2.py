import json, os, datetime as dt
import pandas as pd
D="/Users/sgifford/Documents/DeportationData/data/yip"
F="/private/tmp/claude-501/s/346495369280/scratchpad/faa/ex"
exec(open("/private/tmp/claude-501/s/346495369280/scratchpad/match/match.py").read().split("seg=pd.read_csv")[0].split("import pandas as pd")[1])  # CITY map
seg=pd.read_csv(D+"/yip_outbound_route_segments_by_day_2026.csv")
m=pd.read_csv(F+"/MASTER.txt",dtype=str,skipinitialspace=True,index_col=False); m.columns=[c.strip() for c in m.columns]
ref=pd.read_csv(F+"/ACFTREF.txt",dtype=str,skipinitialspace=True,index_col=False); ref.columns=[c.strip() for c in ref.columns]
m["hex"]=m["MODE S CODE HEX"].str.strip().str.lower()
m=m.merge(ref[["CODE","MFR","MODEL","NO-SEATS"]],left_on="MFR MDL CODE",right_on="CODE",how="left")
m["seats"]=pd.to_numeric(m["NO-SEATS"],errors="coerce")
fa=m.drop_duplicates("hex").set_index("hex")[["NAME","MFR","MODEL","seats"]]
def load(day,kind):
    try: return json.load(open(f"{D}/opensky/KYIP_{day}_{kind}.json"))["flights"]
    except FileNotFoundError: return None
def tm(x): return dt.datetime.fromtimestamp(x,dt.UTC)
days=sorted({f.split("_")[1] for f in os.listdir(D+"/opensky")})
days=[d for d in days if load(d,"arrival") is not None and load(d,"departure") is not None]
rot=[]
for day in days:
    arr,dep=load(day,"arrival"),load(day,"departure")
    for a in arr:
        h=a["icao24"]
        if h not in fa.index or not (fa.loc[h,"seats"]>=40): continue
        ds=[d for d in dep if d["icao24"]==h and 0<=d["firstSeen"]-a["lastSeen"]<=6*3600+1800]
        if not ds: continue
        d=min(ds,key=lambda x:x["firstSeen"])
        rot.append(dict(date=day,hex=h,callsign=(a.get("callsign") or "").strip(),dep_callsign=(d.get("callsign") or "").strip(),arr_from=a.get("estDepartureAirport"),dep_to=d.get("estArrivalAirport"),
            arr=tm(a["lastSeen"]).strftime("%H:%M"),dep=tm(d["firstSeen"]).strftime("%H:%M"),owner=fa.loc[h,"NAME"],model=fa.loc[h,"MODEL"],seats=fa.loc[h,"seats"]))
r=pd.DataFrame(rot); r["op"]=r.callsign.str[:3]
r.to_csv(S_:= "/private/tmp/claude-501/s/346495369280/scratchpad/match/rotations.csv",index=False)
print("days:",len(days),"airliner rotations:",len(r))
print(r.groupby("op").size().sort_values(ascending=False).head(15).to_dict())
sg=seg[seg.date.isin(days)]
print("segments in cached days:",len(sg),"| days with a segment:",sg.date.nunique())
per_day=r.groupby("date").size()
print("rotations per segment-day:",pd.Series([per_day.get(d,0) for d in sg.date]).describe()[["mean","50%","max"]].to_dict())
