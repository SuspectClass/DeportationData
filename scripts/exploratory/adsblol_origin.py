import duckdb, math
def quadkey(lat,lon,z=8):
    n=2**z; x=int((lon+180)/360*n); y=int((1-math.log(math.tan(math.radians(lat))+1/math.cos(math.radians(lat)))/math.pi)/2*n)
    q=""
    for i in range(z,0,-1):
        d=0; m=1<<(i-1)
        if x&m: d+=1
        if y&m: d+=2
        q+=str(d)
    return q
print("KYIP tile",quadkey(42.2379,-83.5304),"KAEX tile",quadkey(31.3274,-92.5498))
con=duckdb.connect(); con.sql("install httpfs; load httpfs;")
def trace(tile,day,hexid,lat,lon,rad=0.06,agl=3000):
    y,m,d=day.split("-")
    url=f"https://data.source.coop/root-geospatial/flight-tracks/quadkey_z8={tile}/year={y}/month={int(m)}/day={int(d)}/flights-{day}.parquet"
    return con.sql(f"""select min(start_t), max(end_t), min(start_height_agl_ft), count(*) from read_parquet('{url}')
      where lower(icao)='{hexid}' and abs(geometry[1].x-({lon}))<{rad} and abs(geometry[1].y-({lat}))<{rad} and start_height_agl_ft<{agl}""").fetchall()
# N463AW (a5a4d5) Jul 1: ADS-B Exchange had KAEX -> KYIP, departing ~12:50 UTC, arriving 14:53 UTC
print("at KAEX:",trace(quadkey(31.3274,-92.5498),"2026-07-01","a5a4d5",31.3274,-92.5498))
print("at KYIP:",trace(quadkey(42.2379,-83.5304),"2026-07-01","a5a4d5",42.2379,-83.5304))
print("at KAEX, a different (wrong) day control 2026-07-02:",trace(quadkey(31.3274,-92.5498),"2026-07-02","a5a4d5",31.3274,-92.5498))
url="https://data.source.coop/root-geospatial/flight-tracks/quadkey_z8=02313110/year=2026/month=7/day=1/flights-2026-07-01.parquet"
try:
    print("KAEX tile file rows / aircraft:",con.sql(f"select count(*),count(distinct icao) from read_parquet('{url}')").fetchall())
    print("rows within 0.06deg of KAEX, any aircraft:",con.sql(f"select count(*),count(distinct icao),min(start_height_agl_ft) from read_parquet('{url}') where abs(geometry[1].x+92.5498)<0.06 and abs(geometry[1].y-31.3274)<0.06").fetchall())
    print("N463AW anywhere in KAEX tile:",con.sql(f"select count(*),min(start_t),max(start_t),min(start_height_agl_ft) from read_parquet('{url}') where lower(icao)='a5a4d5'").fetchall())
except Exception as e: print("ERR",str(e)[:200])
