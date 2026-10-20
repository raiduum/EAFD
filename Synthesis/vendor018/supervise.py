"""Run one fresh018 render and its independent audit in the same bounded unit."""
from pathlib import Path
import argparse, json, subprocess, sys, time, traceback

def main():
    p=argparse.ArgumentParser()
    for name in ['input','render-base','output','control','bundle']:
        p.add_argument('--'+name,required=True)
    p.add_argument('--ids'); p.add_argument('--workers',default='8')
    a=p.parse_args(); root=Path(__file__).parent; control=Path(a.control)
    phases=[]; begin=time.monotonic(); rc=1; error=None
    common=['--input',a.input,'--render-base',a.render_base,'--output',a.output,'--workers',a.workers,'--bundle',a.bundle]
    try:
        commands=[('repair',[sys.executable,'-B',str(root/'run_repair.py')]+common+(['--ids',a.ids] if a.ids else [])),('audit',[sys.executable,'-B',str(root/'audit_repair.py')]+common)]
        for name,cmd in commands:
            start=time.monotonic()
            with (control/(name+'.stdout.log')).open('x') as out,(control/(name+'.stderr.log')).open('x') as err:
                result=subprocess.run(cmd,stdout=out,stderr=err)
            phases.append({'phase':name,'actual_returncode':result.returncode,'seconds':time.monotonic()-start})
            if result.returncode:
                rc=result.returncode; break
        else:
            qa=json.loads((Path(a.output)/'independent_QA.json').read_text())
            assert qa['status']=='PASS', 'Independent QA did not return PASS'
            rc=0
    except Exception:
        error=traceback.format_exc(); rc=1
    finally:
        with (control/'actual_return.json').open('x') as f:
            json.dump({'status':'PASS_REPAIRED_AND_INDEPENDENTLY_AUDITED' if rc==0 else 'FAIL_REPAIR_OR_AUDIT','actual_returncode':rc,'phases':phases,'seconds':time.monotonic()-begin,'error':error},f,indent=2)
    return rc

if __name__=='__main__': raise SystemExit(main())
