import sys; sys.path.insert(0,"/Users/sgifford/Documents/DeportationData/code-willow-run")
import pandas as pd
from deportation.db import get_default_con, query
con=get_default_con()
df=query("""
WITH s AS (SELECT stay_ID, detention_facility_code fac, state st, book_in_date_time bi, book_out_date_time bo,
  ROW_NUMBER() OVER (PARTITION BY stay_ID ORDER BY book_in_date_time, book_out_date_time) o
  FROM detention_stints WHERE NOT COALESCE(duplicate_drop_row,FALSE) AND unique_identifier IS NOT NULL)
SELECT a.fac from_fac, b.fac to_fac, b.st to_state, (a.bo AT TIME ZONE 'America/New_York') bo, (b.bi AT TIME ZONE 'America/New_York') bi
FROM s a JOIN s b ON a.stay_ID=b.stay_ID AND b.o=a.o+1
WHERE a.st='MI' AND b.st<>'MI' AND b.st NOT IN ('OH','IN','IL','WI') AND b.bi>=a.bo AND EPOCH(b.bi-a.bo)/3600.0<=12
 AND a.bo>=TIMESTAMPTZ '2026-01-01' AND a.bo<TIMESTAMPTZ '2026-08-04'""",con=con)
df["bo"]=pd.to_datetime(df.bo); df["bi"]=pd.to_datetime(df.bi); df["day"]=df.bo.dt.date
df.to_csv("/private/tmp/claude-501/s/346495369280/scratchpad/match/transfer_times.csv",index=False)
for d in ["2026-03-01","2026-07-01","2026-08-01","2026-01-15"]:
    g=df[df.day==pd.Timestamp(d).date()]
    if g.empty: print(d,"no transfers"); continue
    print(d,"n=",len(g),"| book-out local time: min",g.bo.min().strftime("%H:%M"),"median",g.bo.median().strftime("%H:%M"),"max",g.bo.max().strftime("%H:%M"),
          "| share at exactly 00:00:",round((g.bo.dt.hour.eq(0)&g.bo.dt.minute.eq(0)).mean(),2),
          "| next book-in: min",g.bi.min().strftime("%H:%M"),"median",g.bi.median().strftime("%H:%M"),"max",g.bi.max().strftime("%H:%M"))
print("overall share of book-outs at exactly 00:00:",round((df.bo.dt.hour.eq(0)&df.bo.dt.minute.eq(0)).mean(),3),"| book-ins at exactly 00:00:",round((df.bi.dt.hour.eq(0)&df.bi.dt.minute.eq(0)).mean(),3))
print(df.bo.dt.hour.value_counts().sort_index().to_dict())
