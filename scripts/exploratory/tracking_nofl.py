import duckdb, datetime as dt
con=duckdb.connect(); con.sql("install httpfs; load httpfs;")
con.sql("""create table faa as select lower(trim("MODE S CODE HEX")) hex, trim(NAME) name, trim("MFR MDL CODE") mdl from read_csv('/private/tmp/claude-501/s/346495369280/scratchpad/faa/ex/MASTER.txt',header=true,all_varchar=true,strict_mode=false,ignore_errors=true)""")
con.sql("""create table ref as select trim(CODE) code, trim(MODEL) model, try_cast(trim("NO-SEATS") as int) seats from read_csv('/private/tmp/claude-501/s/346495369280/scratchpad/faa/ex/ACFTREF.txt',header=true,all_varchar=true,strict_mode=false,ignore_errors=true)""")
con.sql("create table air as select f.hex,f.name,r.model,r.seats from faa f join ref r on f.mdl=r.code where r.seats>=40")
for day,bo in [("2026-01-09","09:00?"),("2026-07-16",""),("2026-07-19","")]:
    t=dt.date.fromisoformat(day); url=f"https://data.source.coop/root-geospatial/flight-tracks/quadkey_z8=03022320/year={t.year}/month={t.month}/day={t.day}/flights-{day}.parquet"
    r=con.sql(f"""select any_value(p.r), a.name, a.model, min(p.start_t) first_ground, max(p.start_t) last_ground from read_parquet('{url}') p join air a on lower(p.icao)=a.hex
       where abs(p.geometry[1].x+83.5304)<0.04 and abs(p.geometry[1].y-42.2379)<0.04 and p.start_height_agl_ft<=100 group by p.icao,a.name,a.model order by 4""").fetchall()
    print(day,"airliner-class aircraft on the ground at KYIP (UTC; local = UTC-4/-5):")
    for x in r: print("   ",x[0],"|",x[1][:30],"|",x[2],"|",str(x[3])[11:16],"-",str(x[4])[11:16])
