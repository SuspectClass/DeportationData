import duckdb, datetime as dt
M="/private/tmp/claude-501/s/346495369280/scratchpad/match"
con=duckdb.connect(); con.sql("install httpfs; load httpfs;")
con.sql("""create table faa as select lower(trim("MODE S CODE HEX")) hex, trim(NAME) name, trim("MFR MDL CODE") mdl
  from read_csv('/private/tmp/claude-501/s/346495369280/scratchpad/faa/ex/MASTER.txt',header=true,all_varchar=true,strict_mode=false,ignore_errors=true)""")
con.sql("create table ref as select trim(CODE) code, try_cast(trim(\"NO-SEATS\") as int) seats, trim(MODEL) model from read_csv('/private/tmp/claude-501/s/346495369280/scratchpad/faa/ex/ACFTREF.txt',header=true,all_varchar=true,strict_mode=false,ignore_errors=true)")
con.sql("create table ice as select f.hex, f.name, r.model, r.seats from faa f join ref r on f.mdl=r.code where r.seats>=40")
con.sql(f"""create table tr as select * from read_csv('{M}/transfer_times.csv',header=true)""")
days=con.sql("""select day, count(*) n from tr group by day having count(*)>=8 order by day""").fetchall()
print("batch days in detention window:",len(days))
rows=[]
for day,n in days:
    d=dt.date.fromisoformat(str(day)); url=f"https://data.source.coop/root-geospatial/flight-tracks/quadkey_z8=03022320/year={d.year}/month={d.month}/day={d.day}/flights-{d.isoformat()}.parquet"
    try:
        r=con.sql(f"""select icao, any_value(r), min(start_t), max(start_t), count(*), any_value(i.name), any_value(i.model) from read_parquet('{url}')
           join ice i on lower(icao)=i.hex where abs(geometry[1].x+83.5304)<0.04 and abs(geometry[1].y-42.2379)<0.04 and start_height_agl_ft<=100 group by icao""").fetchall()
    except Exception: r=[]
    bo=con.sql(f"select epoch(median(bo)) , epoch(min(bo)), epoch(max(bo)), mode(from_fac), mode(to_fac) from tr where day='{day}'").fetchall()[0]
    rows.append((str(day),n,bo,r))
import json
out=[]
for day,n,bo,r in rows:
    cands=[dict(icao=x[0],reg=x[1],first=str(x[2]),last=str(x[3]),npts=x[4],owner=x[5],model=x[6]) for x in r if x[4]>=5]
    out.append(dict(day=day,n=n,bo_med=bo[0],bo_min=bo[1],bo_max=bo[2],from_fac=bo[3],to_fac=bo[4],cands=cands))
json.dump(out,open(M+"/lag4.json","w"))
print("done",len(out))
