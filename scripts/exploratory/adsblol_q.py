import duckdb,sys
con=duckdb.connect()
f=sys.argv[1]
print(con.sql(f"describe select * from read_parquet('{f}')").fetchall())
print(con.sql(f"select count(*), count(distinct icao) from read_parquet('{f}')").fetchall())
# segments whose first or last vertex within ~5km of KYIP and low AGL
q=f"""select icao,r,aircraft_type,start_t,end_t,start_height_agl_ft s_h,end_height_agl_ft e_h,
 geometry[1].x x0,geometry[1].y y0,geometry[len(geometry)].x x1,geometry[len(geometry)].y y1, len(geometry) n
 from read_parquet('{f}')
 where least(start_height_agl_ft,end_height_agl_ft)<500
 and ((abs(geometry[1].x+83.5304)<0.06 and abs(geometry[1].y-42.2379)<0.045) or (abs(geometry[len(geometry)].x+83.5304)<0.06 and abs(geometry[len(geometry)].y-42.2379)<0.045))
 order by start_t limit 25"""
for r in con.sql(q).fetchall(): print(r)
