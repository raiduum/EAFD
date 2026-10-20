"""CNN030 read-only verification of the next job's dedicated cgroup v2.

A supervisor must place itself, torchrun, both ranks and all workers in one
resource-limited unit before launching Python. This module never creates cgroups,
changes limits, enumerates unrelated PIDs or signals another process.
"""
from pathlib import Path
import os,time,re
from fractions import Fraction

MACHINE_LOGICAL_CPUS=192
CPU_CAPACITY=Fraction(9,10)
RAM_LIMIT_BYTES=450000000000
AFFINITY_CEILING=(MACHINE_LOGICAL_CPUS*CPU_CAPACITY.numerator+CPU_CAPACITY.denominator-1)//CPU_CAPACITY.denominator

POLICY_KEYS={'machine_logical_cpus','cpu_capacity_fraction','ram_limit_bytes','swap_limit_bytes','required_unit_name','required_affinity'}

def require(ok,message):
    if not ok:raise ValueError(message)

def read_fields(path):
    rows={}
    for line in Path(path).read_text().splitlines():
        if not line.strip():continue
        key,value=line.split();rows[key]=int(value)
    return rows

def finite_limit(text,label):
    require(text.strip()!='max',label+'_MUST_BE_FINITE')
    value=int(text);require(value>=0,label+'_NEGATIVE');return value

def validate_policy_030(policy):
    require(isinstance(policy,dict) and set(policy)==POLICY_KEYS,'EXACT_RESOURCE_POLICY_REQUIRED')
    require(type(policy['machine_logical_cpus']) is int and policy['machine_logical_cpus']==MACHINE_LOGICAL_CPUS,'BOUND192_MACHINE_CPU_COUNT_REQUIRED')
    require(type(policy['cpu_capacity_fraction']) in (float,int) and Fraction(str(policy['cpu_capacity_fraction']))==CPU_CAPACITY,'EXACT_AUTHORIZED_CPU90_POLICY_REQUIRED')
    require(type(policy['ram_limit_bytes']) is int and policy['ram_limit_bytes']==RAM_LIMIT_BYTES and type(policy['swap_limit_bytes']) is int and policy['swap_limit_bytes']==0,'EXACT_AUTHORIZED_RAM450GB_SWAP0_POLICY_REQUIRED')
    allowed=policy['required_affinity']
    require(isinstance(allowed,list) and all(type(n) is int for n in allowed) and allowed==list(range(AFFINITY_CEILING)),'EXACT_LOGICAL_AFFINITY0_TO172_REQUIRED')
    unit=policy['required_unit_name']
    require(isinstance(unit,str) and bool(re.fullmatch(r'[A-Za-z0-9_.@-]+\.service',unit)) and '..' not in unit and 'PLACEHOLDER' not in unit and not unit.startswith('BIND_'),'EXPLICIT_NEXT_OWN_UNIT_REQUIRED')
    return policy


def bind_candidate_policy_030(unit_name):
    """Bind values to a named future own unit; this performs no deployment/readiness."""
    return validate_policy_030(dict(machine_logical_cpus=192,cpu_capacity_fraction=.9,
        ram_limit_bytes=RAM_LIMIT_BYTES,swap_limit_bytes=0,required_unit_name=unit_name,
        required_affinity=list(range(AFFINITY_CEILING))))


class OwnCgroup030:
    def __init__(self,policy,*,_fixture_root=None,_fixture_membership=None,_fixture_affinity=None,_fixture_cpu_count=None):
        validate_policy_030(policy)
        args=(_fixture_root,_fixture_membership,_fixture_affinity,_fixture_cpu_count)
        require(all(v is None for v in args) or all(v is not None for v in args),'FIXTURE_ARGUMENTS_ALL_OR_NONE')
        self.fixture=all(v is not None for v in args);self.policy=dict(policy)
        self.policy['required_affinity']=list(policy['required_affinity'])
        actual_count=_fixture_cpu_count if self.fixture else os.cpu_count()
        require(actual_count==MACHINE_LOGICAL_CPUS,'ACTUAL_MACHINE_CPU_COUNT_DIFFERS_FROM_BOUND_PRIOR192')
        if self.fixture:actual_affinity=set(_fixture_affinity)
        else:
            require(hasattr(os,'sched_getaffinity'),'LINUX_CPU_AFFINITY_REQUIRED')
            actual_affinity=set(os.sched_getaffinity(0))
        require(actual_affinity==set(policy['required_affinity']),'OWN_CPU_AFFINITY_DIFFERS')
        membership=Path(_fixture_membership or '/proc/self/cgroup').read_text().splitlines()
        rows=[line[3:] for line in membership if line.startswith('0::')]
        require(len(rows)==1,'UNIQUE_CGROUP_V2_MEMBERSHIP_REQUIRED')
        relative=Path(rows[0]);require(relative.is_absolute() and '..' not in relative.parts and relative.name==policy['required_unit_name'],'NOT_THE_BOUND_OWN_JOB_UNIT')
        self.path=Path(_fixture_root or '/sys/fs/cgroup')/str(relative).lstrip('/')
        require(self.path.is_dir(),'OWN_CGROUP_DIRECTORY_REQUIRED')
        self.membership=rows[0];self.initial=self.snapshot();self.final=None
        self.initial_members=[] if self.fixture else self.members()

    def members(self):
        """Inspect only PIDs listed by this exact own unit, never a global /proc scan."""
        require(not self.fixture,'MEMBERSHIP_PROOF_REQUIRES_ACTUAL_LINUX_CGROUP')
        pids=sorted(set(int(x) for x in (self.path/'cgroup.procs').read_text().split()))
        require(os.getpid() in pids,'SELF_NOT_IN_BOUND_UNIT')
        rows=[]
        for pid in pids:
            try:
                directory=Path('/proc')/str(pid)
                before=(directory/'stat').read_text().rsplit(')',1)[1].split()
                own=[line[3:] for line in (directory/'cgroup').read_text().splitlines() if line.startswith('0::')]
                require(own==[self.membership],'LISTED_PID_NOT_IN_THIS_OWN_UNIT')
                affinity=sorted(os.sched_getaffinity(pid))
                if 'required_affinity' in self.policy:require(affinity==sorted(self.policy['required_affinity']),'OWN_UNIT_PROCESS_AFFINITY_DIFFERS')
                after=(directory/'stat').read_text().rsplit(')',1)[1].split()
                require(before[19]==after[19],'OWN_PID_IDENTITY_CHANGED_DURING_READ')
                rows.append(dict(pid=pid,starttime=before[19],parent_pid=int(before[1]),CPU_affinity=affinity,own_unit_membership=True))
            except (FileNotFoundError,ProcessLookupError):continue
        require(any(row['pid']==os.getpid() for row in rows),'SELF_MEMBERSHIP_PROOF_MISSING')
        return rows

    def verify_limits(self):
        quota,period=(self.path/'cpu.max').read_text().split()
        quota=finite_limit(quota,'CPU_QUOTA');period=int(period)
        require(quota>0 and period>0,'POSITIVE_CPU_QUOTA_REQUIRED')
        ceiling=MACHINE_LOGICAL_CPUS*CPU_CAPACITY
        require(Fraction(quota,period)<=ceiling,'CPU_CAP_EXCEEDS_90_PERCENT_MACHINE')
        memory=finite_limit((self.path/'memory.max').read_text(),'MEMORY_MAX')
        require(0<memory<=self.policy['ram_limit_bytes'],'RAM_CAP_EXCEEDS_450GB')
        swap=finite_limit((self.path/'memory.swap.max').read_text(),'SWAP_MAX')
        require(swap==0,'SWAP_MUST_BE_DISABLED_FOR_OWN_JOB')
        return dict(cpu_quota_usec=quota,cpu_period_usec=period,max_CPU_equivalents=quota/period,
                    max_machine_capacity_fraction=quota/period/self.policy['machine_logical_cpus'],
                    memory_max_bytes=memory,memory_swap_max_bytes=swap,
                    hard_limits_preexisting_and_read_only_verified=True,
                    actual_kernel_limits_verified=not self.fixture,
                    measurement_origin='SYNTHETIC_LOCAL_FIXTURE' if self.fixture else 'ACTUAL_OWN_CGROUP_V2',
                    affinity_logical_CPU_count=AFFINITY_CEILING,
                    affinity_is_eligibility_not_dedicated_physical_cores=True)

    def snapshot(self):
        started=time.monotonic();limits=self.verify_limits()
        now=dict(monotonic_seconds=time.monotonic(),cpu_stat=read_fields(self.path/'cpu.stat'),
                 memory_current_bytes=int((self.path/'memory.current').read_text()),
                 memory_peak_bytes=int((self.path/'memory.peak').read_text()),
                 memory_swap_current_bytes=int((self.path/'memory.swap.current').read_text()),
                 memory_events=read_fields(self.path/'memory.events'),limits=limits)
        now['snapshot_read_seconds']=time.monotonic()-started
        require(now['memory_swap_current_bytes']==0,'OWN_JOB_SWAP_USED')
        require(0<=now['memory_current_bytes']<=limits['memory_max_bytes'] and 0<=now['memory_peak_bytes']<=limits['memory_max_bytes'],'OWN_JOB_MEMORY_USAGE_EXCEEDS_HARD_CAP')
        require(now['memory_events'].get('oom',0)==now['memory_events'].get('oom_kill',0)==0,'OWN_JOB_CGROUP_OOM')
        return now

    def finish(self):
        self.final=self.snapshot();a=self.initial;b=self.final
        wall=b['monotonic_seconds']-a['monotonic_seconds']
        delta={key:b['cpu_stat'].get(key,0)-a['cpu_stat'].get(key,0) for key in set(a['cpu_stat'])|set(b['cpu_stat'])}
        memory_delta={key:b['memory_events'].get(key,0)-a['memory_events'].get(key,0) for key in set(a['memory_events'])|set(b['memory_events'])}
        require(delta.get('usage_usec',0)>=0,'CGROUP_CPU_COUNTER_RESET')
        require(memory_delta.get('oom',0)==0 and memory_delta.get('oom_kill',0)==0,'OWN_JOB_CGROUP_OOM')
        usage=delta.get('usage_usec',0)/1e6
        return dict(schema='own_cgroup030_read_only_resource_report_v1',implementation_not_deployment_authority=True,
                    actual_kernel_limits_verified=not self.fixture,measurement_origin='SYNTHETIC_LOCAL_FIXTURE' if self.fixture else 'ACTUAL_OWN_CGROUP_V2',
                    policy=self.policy,own_cgroup=self.membership,initial=a,final=b,initial_own_unit_members=self.initial_members,
                    observed_wall_seconds=wall,cpu_stat_delta=delta,memory_events_delta=memory_delta,
                    own_job_CPU_seconds=usage,own_job_average_CPU_equivalents=usage/wall if wall>0 else None,
                    own_job_average_machine_CPU_percent=100*usage/wall/self.policy['machine_logical_cpus'] if wall>0 else None,
                    memory_peak_bytes_whole_cgroup=b['memory_peak_bytes'],
                    memory_peak_includes_supervisor_torchrun_two_ranks_workers_and_cgroup_charges=True,
                    CPU_quota_is_period_average_not_instantaneous_utilization=True,
                    no_unrelated_process_enumeration=True)
