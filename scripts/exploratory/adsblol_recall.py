import duckdb, json, os, datetime as dt
D="/Users/sgifford/Documents/DeportationData/data/yip/opensky"
con=duckdb.connect(); con.sql("install httpfs; load httpfs;")
days=sorted({f.split("_")[1] for f in os.listdir(D) if f.endswith("_arrival.json")})
ICE=("AWI","TYS","LYM","BBQ")
tot=hit=0; miss=[]; nofile=[]
for d in days:
    y,m,dd=d.split("-")
    # OpenSky local-day arrivals can spill into the next UTC day; check this and the next UTC day's file
    a=json.load(open(f"{D}/KYIP_{d}_arrival.json"))["flights"]
    want={(x["icao24"],(x.get("callsign") or "").strip()) for x in a if (x.get("callsign") or "").strip()[:3] in ICE}
    if not want: continue
    seen=set()
    for off in (0,1):
        dd2=dt.date.fromisoformat(d)+dt.timedelta(days=off)
        url=f"https://data.source.coop/root-geospatial/flight-tracks/quadkey_z8=03022320/year={dd2.year}/month={dd2.month}/day={dd2.day}/flights-{dd2.isoformat()}.parquet"
        try:
            rows=con.sql(f"select distinct lower(icao) from read_parquet('{url}') where abs(geometry[1].x+83.5304)<0.05 and abs(geometry[1].y-42.2379)<0.05 and start_height_agl_ft<500").fetchall()
            seen|={r[0] for r in rows}
        except Exception:
            nofile.append(str(dd2)); 
    for h,c in want:
        tot+=1
        if h in seen: hit+=1
        else: miss.append((d,h,c))
print("ICE-operator arrivals checked:",tot,"| found in adsb.lol parquet near KYIP:",hit,f"({hit/tot:.0%})")
print("missing files:",sorted(set(nofile)))
print("misses:",miss[:40])
