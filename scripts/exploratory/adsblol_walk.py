import sys,statistics
b=open(sys.argv[1],'rb').read()
# resync: find first 512-aligned-in-file header (offset 500000000 %512 = ?)
base=int(sys.argv[2]); start=(-base)%512
i=start
# find first ustar header
while i+512<=len(b):
    if b[i+257:i+262]==b'ustar': break
    i+=512
sizes=[];names=[]
while i+512<=len(b):
    h=b[i:i+512]
    if h[257:262]!=b'ustar': break
    n=h[:100].split(b'\0')[0].decode();s=int(h[124:135].split(b'\0')[0].strip() or b'0',8)
    sizes.append(s);names.append(n)
    i+=512+((s+511)//512)*512
print('files',len(sizes),'bytes consumed',i,'median size',statistics.median(sizes),'mean',sum(sizes)/len(sizes),'min',min(sizes),'max',max(sizes))
print(names[:3],names[-2:])
