from pathlib import Path
import argparse,json,subprocess,sys,time
def main():
    p=argparse.ArgumentParser();p.add_argument('--input',required=True);p.add_argument('--output',required=True);p.add_argument('--control',required=True);p.add_argument('--ids');p.add_argument('--workers',default='8');a=p.parse_args()
    root=Path(__file__).parent;control=Path(a.control);phases=[];begin=time.monotonic();rc=1
    try:
        commands=[('repair',[sys.executable,'-B',str(root/'run_repair.py'),'--input',a.input,'--output',a.output,'--workers',a.workers]+(['--ids',a.ids] if a.ids else [])),('audit',[sys.executable,'-B',str(root/'audit_repair.py'),'--input',a.input,'--output',a.output,'--workers',a.workers])]
        for name,cmd in commands:
            start=time.monotonic()
            with (control/(name+'.stdout.log')).open('x') as o,(control/(name+'.stderr.log')).open('x') as e:r=subprocess.run(cmd,stdout=o,stderr=e)
            phases.append({'phase':name,'actual_returncode':r.returncode,'seconds':time.monotonic()-start})
            if r.returncode:rc=r.returncode;break
        else:rc=0
    finally:
        with (control/'actual_return.json').open('x') as f:json.dump({'status':'PASS_REPAIRED_AND_INDEPENDENTLY_AUDITED' if rc==0 else 'FAIL_REPAIR_OR_AUDIT','actual_returncode':rc,'phases':phases,'seconds':time.monotonic()-begin},f,indent=2)
    return rc
if __name__=='__main__':raise SystemExit(main())
