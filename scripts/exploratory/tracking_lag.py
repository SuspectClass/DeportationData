import duckdb, datetime as dt
M="/private/tmp/claude-501/s/346495369280/scratchpad/match"
con=duckdb.connect(); con.sql("install httpfs; load httpfs;")
con.sql("""create table faa as select lower(trim("MODE S CODE HEX")) hex, trim(NAME) || case when regexp_matches('N'||trim("N-NUMBER"),'^N[0-9]{2,3}AW$') then ' CSI AVIATION (AW REG)' else '' end name
  from read_csv('/private/tmp/claude-501/s/346495369280/scratchpad/faa/ex/MASTER.txt',header=true,all_varchar=true,strict_mode=false,ignore_errors=true)""")
con.sql("create table ice as select hex from faa where regexp_matches(name,'CSI AVIATION|EASTERN AIR EXPRESS|EASTERN 737|CBG LLC')")
con.sql(f"""create table tr as select * from read_csv('{M}/transfer_times.csv',header=true)""")
days=con.sql("""select day, count(*) n from tr group by day having count(*)>=20 order by day""").fetchall()
print("batch days in detention window:",len(days))
rows=[]
for day,n in days:
    d=dt.date.fromisoformat(str(day)); url=f"https://data.source.coop/root-geospatial/flight-tracks/quadkey_z8=03022320/year={d.year}/month={d.month}/day={d.day}/flights-{d.isoformat()}.parquet"
    try:
        r=con.sql(f"""select icao, any_value(r), min(start_t), max(start_t), count(*) from read_parquet('{url}')
           where lower(icao) in (select hex from ice) and abs(geometry[1].x+83.5304)<0.04 and abs(geometry[1].y-42.2379)<0.04 and start_height_agl_ft<=100 group by icao""").fetchall()
    except Exception: r=[]
    bo=con.sql(f"select epoch(median(bo)) , epoch(min(bo)), epoch(max(bo)), mode(from_fac), mode(to_fac) from tr where day='{day}'").fetchall()[0]
    rows.append((str(day),n,bo,r))
import json
out=[]
for day,n,bo,r in rows:
    cands=[dict(icao=x[0],reg=x[1],first=str(x[2]),last=str(x[3]),npts=x[4]) for x in r if x[4]>=5]
    out.append(dict(day=day,n=n,bo_med=bo[0],bo_min=bo[1],bo_max=bo[2],from_fac=bo[3],to_fac=bo[4],cands=cands))
json.dump(out,open(M+"/lag.json","w"))
print("done",len(out))
