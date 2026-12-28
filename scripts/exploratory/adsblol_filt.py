import sys,gzip,json,time
b=open(sys.argv[1],'rb').read();base=int(sys.argv[2])
i=(-base)%512
while b[i+257:i+262]!=b'ustar': i+=512
t=time.time();n=0;hits=0;pts=0
LAT,LON=42.2379,-83.5304
while i+512<=len(b):
    h=b[i:i+512]
    if h[257:262]!=b'ustar': break
    name=h[:100].split(b'\0')[0].decode();s=int(h[124:135].split(b'\0')[0].strip() or b'0',8)
    d=b[i+512:i+512+s]; i+=512+((s+511)//512)*512
    if not name.endswith('.json') or len(d)<s: continue
    n+=1
    j=json.loads(gzip.decompress(d))
    tr=j.get('trace',[]);ts=j['timestamp']
    pts+=len(tr)
    if any(abs(p[1]-LAT)<0.05 and abs(p[2]-LON)<0.07 for p in tr): hits+=1
print('files',n,'pts',pts,'hits near KYIP',hits,'cpu s',round(time.time()-t,2))
