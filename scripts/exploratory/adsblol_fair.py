import duckdb, json, os, datetime as dt, random
D="/Users/sgifford/Documents/DeportationData/data/yip"
con=duckdb.connect(); con.sql("install httpfs; load httpfs;")
con.sql("""create table faa as select lower(trim("MODE S CODE HEX")) hex, trim(NAME) || case when regexp_matches('N'||trim("N-NUMBER"),'^N[0-9]{2,3}AW$') then ' CSI AVIATION (AW REG)' else '' end name from read_csv('/private/tmp/claude-501/s/346495369280/scratchpad/faa/ex/MASTER.txt', header=true, all_varchar=true, strict_mode=false, ignore_errors=true)""")
PAT="CSI AVIATION|EASTERN AIR EXPRESS|EASTERN 737|CBG LLC"   # owner rule, chosen after seeing the ADS-B Exchange days
ice=lambda hexes:{h for (h,n) in con.sql("select hex,name from faa").fetchall() if h in hexes and n and __import__("re").search(PAT,n)}
allice={h for (h,n) in con.sql("select hex,name from faa").fetchall() if n and __import__("re").search(PAT,n)}
print("ICE-owner aircraft in FAA file:",len(allice))
def parquet_ice(day):
    out=set()
    for off in (0,1):
        d=day+dt.timedelta(days=off)
        url=f"https://data.source.coop/root-geospatial/flight-tracks/quadkey_z8=03022320/year={d.year}/month={d.month}/day={d.day}/flights-{d.isoformat()}.parquet"
        try:
            rows=con.sql(f"select distinct lower(icao) from read_parquet('{url}') where abs(geometry[1].x+83.5304)<0.05 and abs(geometry[1].y-42.2379)<0.05 and start_height_agl_ft<500").fetchall()
            out|={r[0] for r in rows}&allice
        except Exception: pass
    return out
def opensky_ice(day):
    a=json.load(open(f"{D}/opensky/KYIP_{day}_arrival.json"))["flights"]
    return {x["icao24"].lower() for x in a}&allice
days=sorted({f.split("_")[1] for f in os.listdir(D+"/opensky") if f.endswith("_arrival.json")})
P=O=B=n=0; nonO=[]; nonP=[]
for d in days:
    day=dt.date.fromisoformat(d); p=parquet_ice(day); o=opensky_ice(d); n+=1
    P+=bool(p); O+=bool(o); B+=bool(p or o)
    if not o: nonO.append(d)
    if not p: nonP.append(d)
print(f"flight days checked: {n}\n  OpenSky shows an ICE-owner aircraft: {O} ({O/n:.0%})\n  Parquet shows one:                   {P} ({P/n:.0%})\n  either:                              {B} ({B/n:.0%})")
print("OpenSky none:",nonO); print("Parquet none:",nonP)
# false-positive check on days with no listed flight (Parquet only; OpenSky controls not fetched yet)
seg=__import__("csv").DictReader(open(D+"/yip_outbound_route_segments_by_day_2026.csv")); fd={r["date"] for r in seg}
random.seed(1); quiet=[dt.date(2026,1,1)+dt.timedelta(i) for i in range(0,300)]; quiet=[q for q in quiet if q.isoformat() not in fd]
quiet=random.sample(quiet,30); fp=[(q.isoformat(),sorted(parquet_ice(q))) for q in quiet]
print("\nno-flight days with an ICE-owner aircraft near KYIP (Parquet):",sum(bool(x[1]) for x in fp),"of",len(fp)); print([x for x in fp if x[1]])
