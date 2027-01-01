"""Compare full native outputs, preserving indices and original format semantics; no magic tolerances."""
from pathlib import Path
import argparse, re, struct, hashlib, json, xml.etree.ElementTree as ET
import numpy as np
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def delta(a,b):
 a=np.asarray(a);b=np.asarray(b)
 if a.shape!=b.shape:return {'shapes':[list(a.shape),list(b.shape)]}
 eq=np.array_equal(a,b);m=float(np.max(np.abs(a-b),initial=0)) if a.dtype.kind in 'fciub' else None
 return {'shape':list(a.shape),'exact_values':bool(eq),'max_abs':m}
def occ(f):
 s=f.read_text();rows=[];spin=None;k=None
 for l in s.splitlines():
  match=re.match(r'\s*spin=(\d+) k-point=(\d+)/(\d+) Cartesian=(.*)',l)
  if match:spin,k,n=map(int,match.groups()[:3]);continue
  p=l.split()
  if len(p)==3 and p[0].isdigit() and spin is not None:
   try:rows.append((spin,k,int(p[0]),float(p[1]),float(p[2])))
   except ValueError:pass
 return np.array(rows)
def energy(f):
 return {k:np.array([float(r),float(e)]) for k,r,e in re.findall(r'^\s+(E_\S+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)',f.read_text(),re.M)}
def xml(f):
 x=ET.parse(f).getroot();b=x.find('band_structure');return x.findtext('nspin'),x.findtext('norbitals'),b.attrib,np.fromstring(b.text,sep=' '),[(a.attrib,np.fromstring(a.findtext('data'),sep=' ')) for a in x.findall('orbital')]
def csr(f):
 s=f.read_text();n=int(re.search(r'(\d+) # number of localized basis',s)[1]);lines=s.splitlines();m={}
 for i,l in enumerate(lines):
  if l.strip()!='# CSR values':continue
  R=tuple(map(int,lines[i-1].split()[:3]));j=i+1;vv=[];cc=[];pp=[]
  while not lines[j].strip().startswith('# CSR column indices'):vv+=list(map(float,lines[j].split()));j+=1
  j+=1
  while not lines[j].strip().startswith('# CSR row pointers'):cc+=list(map(int,lines[j].split()));j+=1
  j+=1
  while len(pp)<n+1:pp+=list(map(int,lines[j].split()));j+=1
  mat=np.zeros((n,n));rr=np.repeat(np.arange(n),np.diff(pp));mat[rr,cc]=vv;m[R]=mat
 return n,m
def wave(f):
 b=f.read_bytes();nb,n=struct.unpack_from('=ii',b,0)
 if nb>0 and n>0 and len(b)==8+nb*(20+8*n):
  k=None;offset=8;cpx=False
 else:
  k=struct.unpack_from('=idddii',b,0);nb,n=k[4:6];offset=36;cpx=True
  assert nb>0 and n>0 and len(b)==offset+nb*(20+16*n)
 bands=[];vectors=[]
 for j in range(nb):
  ib,energy,w=struct.unpack_from('=idd',b,offset);offset+=20
  count=n*(2 if cpx else 1)
  c=np.frombuffer(b,dtype=np.float64,count=count,offset=offset)
  vectors.append(c.view(np.complex128) if cpx else c)
  bands.append((ib,energy,w));offset+=count*8
 assert offset==len(b)
 return {'k':k,'bands':np.array(bands),'vectors':np.array(vectors)}
def compare(a,b):
 a=a/'OUT.baseline';b=b/'OUT.baseline'; an_all={str(f.relative_to(a)) for f in a.rglob('*') if f.is_file()};bn_all={str(f.relative_to(b)) for f in b.rglob('*') if f.is_file()};out={'all_files':{'missing':sorted(an_all-bn_all),'extra':sorted(bn_all-an_all)}}
 for mode,pat in [('pband','pbands*.xml'),('DMK','dmk*_nao.txt'),('DMR','dmrs*.csr'),('DOS','dos.npy'),('PDOS','pdos.npy'),('LDOS','ldos*.cube'),('WF','wfk*.dat'),('bands','band*.txt')]:
  an={str(f.relative_to(a)):f for f in a.rglob(pat)};bn={str(f.relative_to(b)):f for f in b.rglob(pat)};q={}
  for name in sorted(an.keys() & bn.keys()):
   x=an[name];y=bn[name];r={'byte_identical':sha(x)==sha(y)}
   if mode=='pband':
    x1,x2,x3,e,u=xml(x);y1,y2,y3,h,v=xml(y);r['metadata_identical']=(x1,x2,x3,[i[0] for i in u])==(y1,y2,y3,[i[0] for i in v]);r['energy']=delta(e,h);r['weights']=delta(np.concatenate([i[1] for i in u]),np.concatenate([i[1] for i in v]))
   elif mode=='DMK':
    def vals(f):
     s=f.read_text(); z=re.findall(r'\(([-+\d.eE]+),([-+\d.eE]+)\)',s)
     if z:return np.array([complex(float(a),float(b)) for a,b in z])
     return np.fromstring(' '.join(l for l in s.splitlines() if re.fullmatch(r'\s*(?:[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?\s+)+',l+' ')),sep=' ')
    r['numbers']=delta(vals(x),vals(y)); meta=lambda f:[re.sub(r'# Written at [0-9-]+ [0-9:]+','',l) for l in f.read_text().splitlines() if '#' in l or l.startswith('Ionic_Step')];r['metadata_identical']=meta(x)==meta(y)
   elif mode=='DMR':
    n,u=csr(x);m,v=csr(y);assert n==m;zero=np.zeros((n,n));keys=set(u)|set(v);
    def hdr(f):
     lines=f.read_text().splitlines()
     end=next(i for i,l in enumerate(lines) if l.strip()=='# CSR values')
     return [re.sub(r'# Written at [0-9-]+ [0-9:]+','',z) for z in lines[:end-1]]
    r['metadata_identical']=hdr(x)==hdr(y);r.update(R_union=len(keys),R_set_identical=set(u)==set(v),max_abs=max((float(np.max(abs(u.get(k,zero)-v.get(k,zero)))) for k in keys),default=0))
   elif mode in ('DOS','PDOS'):
    u=np.load(x);v=np.load(y);r['fields']={k:delta(u[k],v[k]) for k in u.dtype.names}
   elif mode=='LDOS':
    def data(f):
     a=f.read_text().splitlines();h=6+abs(int(a[2].split()[0]));return a[1:h],np.fromstring(' '.join(a[h:]),sep=' ')
    h,u=data(x);j,v=data(y);r['geometry_identical']=h==j;r['grid']=delta(u,v)
   elif mode=='WF':
    u=wave(x);v=wave(y);r['size']=[x.stat().st_size,y.stat().st_size];r['k_metadata_identical']=u['k']==v['k'];r['band_energy_wg']=delta(u['bands'],v['bands']);r['coefficients']=delta(u['vectors'],v['vectors'])
   else:
    r['numbers']=delta(np.loadtxt(x,ndmin=2),np.loadtxt(y,ndmin=2))
   q[name]=r
  out[mode]={'missing':sorted(an.keys()-bn.keys()),'extra':sorted(bn.keys()-an.keys()),'files':q}
 mul_a=list(a.rglob("mulliken.txt"));mul_b=list(b.rglob("mulliken.txt"))
 if mul_a or mul_b:
  assert len(mul_a)==len(mul_b)==1
  normalize=lambda p: re.sub(r"# Written at [0-9-]+ [0-9:]+","",p.read_text())
  out["Mulliken"]={"metadata_identical":normalize(mul_a[0])==normalize(mul_b[0])}
 af,=list(a.rglob('eig_occ*.txt'));bf,=list(b.rglob('eig_occ*.txt'));x=occ(af);y=occ(bf);out['eig_occ']={'shape_indices_and_energy':delta(x[:,:4],y[:,:4]),'wg':delta(x[:,4],y[:,4]),'sum_wg':[float(x[:,4].sum()),float(y[:,4].sum())]}
 x=energy(a/'running_nscf.log');y=energy(b/'running_nscf.log');out['energy']={k:delta(x[k],y[k]) for k in x.keys()&y.keys()};out['energy_missing']=sorted(x.keys()-y.keys());out['energy_extra']=sorted(y.keys()-x.keys())
 return out

def differences(report):
    """Return exact scientific differences. Ignore wall-clock headers in numeric text outputs."""
    bad = []
    def visit(found, name):
        if isinstance(found, dict):
            for k, v in found.items():
                key = name + "." + k
                if k in ("missing", "extra", "energy_missing", "energy_extra") and v:
                    bad.append(key)
                elif k in ("exact_values", "metadata_identical", "geometry_identical", "R_set_identical", "k_metadata_identical") and v is False:
                    bad.append(key)
                elif k == "max_abs" and v is not None and v != 0:
                    bad.append(key)
                elif k == "shapes":
                    bad.append(key)
                elif k == "byte_identical" and (name.startswith("pband.") or name.startswith("WF.")) and v is False:
                    bad.append(key)
                elif isinstance(v, dict):
                    visit(v, key)
    # Full logs and timing files are only reported; scientific file names must match.
    for mode, value in report.items():
        if mode != "all_files":
            if mode in ("energy_missing", "energy_extra") and value:
                bad.append(mode)
            elif isinstance(value, dict):
                visit(value, mode)
    return bad

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("baseline", type=Path)
    p.add_argument("candidate", type=Path)
    args = p.parse_args()
    report = compare(args.baseline, args.candidate)
    report["differences"] = differences(report)
    print(json.dumps(report, indent=2))
    raise SystemExit(bool(report["differences"]))
