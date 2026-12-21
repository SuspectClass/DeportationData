import duckdb
con=duckdb.connect(); con.sql("install httpfs; load httpfs;")
url="https://data.source.coop/root-geospatial/flight-tracks/quadkey_z8=03022320/year=2026/month=8/day=1/flights-2026-08-01.parquet"
q=f"""select icao, any_value(r) r, any_value(aircraft_type) type, min(start_t) first_t, max(start_t) last_t, count(*) n, min(start_height_agl_ft) minagl
from read_parquet('{url}')
where abs(geometry[1].x+83.5304)<0.03 and abs(geometry[1].y-42.2379)<0.03 and start_height_agl_ft<300
group by icao order by first_t"""
df=con.sql(q).fetchall()
print("aircraft near KYIP:",len(df))
print([x for x in df if str(x[0]).lower()=="ab0147"])
# compare with OpenSky arrivals that day
