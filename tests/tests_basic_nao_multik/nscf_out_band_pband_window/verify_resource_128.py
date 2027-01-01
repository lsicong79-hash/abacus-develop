"""Independent 128-atom resource check; uses only the public two-atom Si fixture and explicit supercell."""
from pathlib import Path
import argparse
import json
import sys

parser=argparse.ArgumentParser()
parser.add_argument('--repo',type=lambda x:Path(x).resolve(),required=True)
parser.add_argument('--test-dir',type=lambda x:Path(x).resolve(),required=True)
parser.add_argument('--baseline',type=lambda x:Path(x).resolve(),required=True)
parser.add_argument('--candidate',type=lambda x:Path(x).resolve(),required=True)
parser.add_argument('--workdir',type=lambda x:Path(x).resolve(),required=True)
args=parser.parse_args()
sys.path.insert(0,str(args.test_dir))
from verify_nscf_window import launch,write_case,mesh
from compare_window_outputs import compare,differences

root=args.workdir
root.mkdir(exist_ok=False)
src=(args.repo/'tests/tests_basic_nao_multik/nscf_out_band_pband/STRU').read_text()
prefix,_=src.split('LATTICE_VECTORS',1)
points=[((i+x)/4,(j+x)/4,(k+x)/4) for i in range(4) for j in range(4) for k in range(4) for x in (0.,.25)]
# Generic small displacement avoids the exact degeneracies of the ideal replicated cell.
points[-1]=tuple(x+d for x,d in zip(points[-1],(.003,-.004,.005)))
stru=prefix+'LATTICE_VECTORS\n0 2 2\n2 0 2\n2 2 0\nATOMIC_POSITIONS\nDirect\nSi\n0.0\n128\n'+'\n'.join(' '.join(f'{x:.16g}' for x in p)+' 1 1 1' for p in points)+'\n'
params={'suffix':'baseline','basis_type':'lcao','ks_solver':'scalapack_gvx','gamma_only':0,
 'pseudo_dir':str(args.repo/'tests/PP_ORB'),'orbital_dir':str(args.repo/'tests/PP_ORB'),
 'calculation':'scf','nbands':272,'nspin':1,'ecutwfc':20,'scf_thr':'1e-8','scf_nmax':100,'symmetry':-1,'out_chg':1}
scf=root/'scf'
write_case(scf,params,stru,mesh(1))
launch(args.baseline,scf,4,'mpirun')
assert '#SCF IS CONVERGED#' in (scf/'OUT.baseline/running_scf.log').read_text()
params.pop('out_chg');params.pop('scf_nmax')
params.update(calculation='nscf',init_chg='file',read_file_dir=str(scf/'OUT.baseline'),smearing_method='fd',smearing_sigma=.05,out_band=1,out_proj_band=1)
path='K_POINTS\n2\nLine\n0 0 0 31\n0.5 0.5 0 1\n'
for route,binary in (('upstream',args.baseline),('default',args.candidate),('window2',args.candidate)):
    p=dict(params)
    if route=='window2': p['nscf_kbatch']=2
    dest=root/route
    write_case(dest,p,stru,path)
    launch(binary,dest,4,'mpirun')
reports={}
for route in ('default','window2'):
    r=compare(root/'upstream',root/route)
    r['differences']=differences(r)
    (root/f'{route}-comparison.json').write_text(json.dumps(r,indent=2)+'\n')
    reports[route]=r['differences']
print(json.dumps(reports,indent=2))
raise SystemExit(any(reports.values()))
