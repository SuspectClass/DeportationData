import duckdb, json, datetime as dt
M="/private/tmp/claude-501/s/346495369280/scratchpad/match"
con=duckdb.connect(); con.sql("install httpfs; load httpfs;")
con.sql("""create table faa as select lower(trim("MODE S CODE HEX")) hex, trim(NAME) name, trim("MFR MDL CODE") mdl, trim("N-NUMBER") nn from read_csv('/private/tmp/claude-501/s/346495369280/scratchpad/faa/ex/MASTER.txt',header=true,all_varchar=true,strict_mode=false,ignore_errors=true)""")
con.sql("""create table ref as select trim(CODE) code, trim(MODEL) model, try_cast(trim("NO-SEATS") as int) seats from read_csv('/private/tmp/claude-501/s/346495369280/scratchpad/faa/ex/ACFTREF.txt',header=true,all_varchar=true,strict_mode=false,ignore_errors=true)""")
con.sql("create table air as select f.hex, f.name, r.model, r.seats from faa f join ref r on f.mdl=r.code where r.seats>=40")
d=json.load(open(M+"/lag2.json")); fl=set(l.split(",")[0] for l in open("/Users/sgifford/Documents/DeportationData/data/yip/yip_outbound_route_segments_by_day_2026.csv"))
empty=[x["day"] for x in d if not x["cands"] and x["day"]>="2026-05-01" and x["day"] in fl and x["n"]>=8]
print("empty test days:",len(empty))
tot={}
for day in empty[:14]:
    t=dt.date.fromisoformat(day); url=f"https://data.source.coop/root-geospatial/flight-tracks/quadkey_z8=03022320/year={t.year}/month={t.month}/day={t.day}/flights-{t.isoformat()}.parquet"
    try:
        r=con.sql(f"""select a.name, a.model, count(distinct p.icao) from read_parquet('{url}') p join air a on lower(p.icao)=a.hex
          where abs(p.geometry[1].x+83.5304)<0.04 and abs(p.geometry[1].y-42.2379)<0.04 and p.start_height_agl_ft<=100 group by 1,2""").fetchall()
    except Exception as e: r=[("(no file)",str(e)[:40],0)]
    for n,m,c in r: tot.setdefault((n,m),set()).add(day)
for (n,m),ds in sorted(tot.items(),key=lambda kv:-len(kv[1]))[:16]: print(len(ds),"days |",n[:42],"|",m)
