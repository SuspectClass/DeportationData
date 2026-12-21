import duckdb
con=duckdb.connect(); con.sql("install httpfs; load httpfs;")
url="https://data.source.coop/root-geospatial/flight-tracks/quadkey_z8=03022320/year=2026/month=8/day=1/flights-2026-08-01.parquet"
print(con.sql(f"select count(*), count(distinct icao) from read_parquet('{url}')").fetchall())
r=con.sql(f"""select icao, any_value(r), min(start_t), max(start_t), count(*), min(start_height_agl_ft), min(geometry[1].x), max(geometry[1].x), min(geometry[1].y), max(geometry[1].y)
 from read_parquet('{url}') where lower(icao)='ab0147' group by icao""").fetchall()
print(r)
