"""Which step breaks the joint pipeline? Decode each single step / pair of steps (per-artifact params)."""
import sys, json, csv; sys.path.insert(0, __import__('os').path.join(__import__('os').path.dirname(__file__), '..'))
import numpy as np, cv2
from qr253.methods import REGISTRY, pipeline
from qr253.data import motion_kernel
from qr253.evaluate import decode
P=json.load(open('results/params.json'))
fns={**REGISTRY['spatial'],**REGISTRY['motion'],**REGISTRY['lowlight']}
rows=[r for r in csv.DictReader(open('data/synthetic/manifest.csv')) if r['artifact']=='joint' and r['split']=='test']
ch=P['_joint_sets']['baseline']
cnt={}
for r in rows:
    p=json.loads(r['params']); k=motion_kernel(p['length'],p['angle']); img=cv2.imread('data/synthetic/'+r['file'])
    S=lambda i: fns[ch['spatial']](i,**P['spatial'][ch['spatial']])
    M=lambda i: fns[ch['motion']](i,psf=k,**P['motion'][ch['motion']])
    L=lambda i: fns[ch['lowlight']](i,**P['lowlight'][ch['lowlight']])
    tests={'raw':img,'S':S(img),'M':M(img),'L':L(img),'L->M':M(L(img)),'M->L':L(M(img)),'S->M':M(S(img)),'M->S':S(M(img)),'P1 S,M,L':L(M(S(img))),'P2 L,S,M':M(S(L(img))),'inv M,S,L':L(S(M(img)))}
    for n,o in tests.items(): cnt[n]=cnt.get(n,0)+(decode(o)[1]==r['message'])
json.dump(dict(counts=cnt, n=len(rows), methods=ch), open('results/joint_diagnosis.json','w'), indent=1); print(cnt, len(rows))
