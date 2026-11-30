#!/usr/bin/env python3
"""Fixed 85/86 infrastructure; render and check-live never write host state."""
import argparse
import fcntl
import grp
import hashlib
import hmac
import json
import os
from pathlib import Path
import re
import secrets
import stat
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid

HERE = Path(__file__).resolve().parent
ENV_TEXT_OVERRIDE = None  # The read-only SSH checker injects the public env here.
NUMA_SHA = '0f256fa1a277bf0b12765b7bf09d9ec69ae8bd200db5ee129bf4dc33d9327b3f'
LABEL = 'org.glm53.sp-pd-8586'
ROLES = {'p': ('store-p', 'router'), 'd1': ('master', 'store-d1')}
ENGINES = {'p': ('P0', 'P1'), 'd1': ('D1',)}
ENGINE_SUFFIX = {'P0': 'p0-p', 'P1': 'p1-p', 'D1': 'd0-d1'}
DOCKER = ('docker','--host','unix:///var/run/docker.sock')
GiB = 1024**3


def must(ok, message):
    if not ok:
        raise RuntimeError(message)


def config():
    settings = {}
    for line in (ENV_TEXT_OVERRIDE or (HERE / 'deploy.env').read_text()).splitlines():
        if not line or line.startswith('#'):
            continue
        k, sep, v = line.partition('=')
        must(sep and re.fullmatch(r'[A-Z][A-Z0-9_]*', k) and k not in settings
             and re.fullmatch(r'[A-Za-z0-9_.,:/-]+', v), 'invalid public deploy.env')
        settings[k] = v
    return settings


def output(*argv):
    return subprocess.check_output(argv, text=True, stderr=subprocess.DEVNULL)


def docker(*argv):
    return output(*DOCKER, *argv)


def node_values(c, node):
    t = 'P' if node == 'p' else 'D1'
    hcas = (c['P0_HCAS'] + ',' + c['P1_HCAS']) if node == 'p' else c['D1_HCAS']
    return c[t+'_IP'], c[t+'_NET_IF'], c[t+'_GID_INDEX'], hcas


def l3_path(c):
    return Path(c['L3_MOUNT']) / 'l3' / c['SERVICE_PREFIX']


def plan(c, node, role):
    ip, net, gid, hcas = node_values(c, node)
    name = c['SERVICE_PREFIX'] + '-' + role
    rpc = c['D1_IP'] + ':' + c['MASTER_RPC_PORT']
    metadata = 'http://' + c['D1_IP'] + ':' + c['MASTER_METADATA_PORT'] + '/metadata'
    common = dict(NVIDIA_VISIBLE_DEVICES='void')
    moon = dict(common, LD_LIBRARY_PATH='/opt/host-driver:/usr/local/cuda/lib64',
                MC_TCP_BIND_ADDRESS=ip, MOONCAKE_REQUESTER_LOCAL_HOSTNAME=ip)
    driver = (c['HOST_LIBCUDA'], '/opt/host-driver/libcuda.so.1', False)
    if role == 'master':
        env = dict(moon, MC_EVICTION_FIT_REQUEST_BYTES='60318720',
                   MC_EVICTION_FIT_MIN_SLOTS='64', MC_EVICTION_FIT_CHECK_MS='1000')
        opts = dict(rpc_port=c['MASTER_RPC_PORT'], enable_http_metadata_server='true',
                    http_metadata_server_host=c['MASTER_METADATA_BIND_HOST'],
                    http_metadata_server_port=c['MASTER_METADATA_PORT'],
                    metrics_port=c['MASTER_METRICS_PORT'], eviction_high_watermark_ratio='0.95',
                    enable_offload='true', offload_on_evict='true', allocation_strategy='local_first', logtostderr='true')
        return dict(name=name, image=c['MOONCAKE_IMAGE'], entry='mooncake_master', env=env,
                    memory=4, swap=8, mounts=[driver], ports=[int(c[k]) for k in
                    ('MASTER_RPC_PORT','MASTER_METADATA_PORT','MASTER_METRICS_PORT')],
                    cmd=['--'+k+'='+v for k,v in opts.items()])
    if role.startswith('store-'):
        env = dict(moon, MC_GID_INDEX=gid, NCCL_SOCKET_IFNAME=net, GLOO_SOCKET_IFNAME=net,
                   MOONCAKE_OFFLOAD_FILE_STORAGE_PATH='/mooncake-ssd',
                   MOONCAKE_OFFLOAD_STORAGE_BACKEND_DESCRIPTOR='bucket_storage_backend',
                   MOONCAKE_OFFLOAD_BUCKET_EVICTION_POLICY='lru',
                   MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES='1342177280')
        for k in ('BUCKET_MAX_TOTAL_SIZE','TOTAL_SIZE_LIMIT_BYTES','BUCKET_MAX_PHYSICAL_BYTES'):
            env['MOONCAKE_OFFLOAD_'+k] = c['L3_MAX_BYTES']
        opts = dict(master_server_address=rpc, metadata_server=metadata, protocol='rdma', host=ip,
                    port=c['STORE_RPC_PORT'], device_names=hcas,
                    global_segment_size=str(int(c['L2_P_GIB' if node == 'p' else 'L2_D1_GIB'])*GiB),
                    local_buffer_size='0', enable_http_server='true', http_port=c['STORE_HEALTH_PORT'],
                    enable_offload='true', start_offload_rpc_server='true', logtostderr='true')
        return dict(name=name, image=c['MOONCAKE_IMAGE'], entry='mooncake_client', env=env,
                    memory=832, swap=832, mounts=[driver,(str(l3_path(c)), '/mooncake-ssd', True)],
                    ports=[int(c[k]) for k in ('STORE_RPC_PORT','STORE_HEALTH_PORT')],
                    cmd=['--'+k+'='+v for k,v in opts.items()])
    env = dict(common, NO_PROXY='*', no_proxy='*', VLLM_ROUTER_PD_REUSE_PROMPT_IDS='1',
               VLLM_ROUTER_PD_PREFILL_FORCE_LENGTH_CAP='1', OPENAI_API_KEY='<redacted>')
    cmd = ['--host', c['ROUTER_BIND_HOST'], '--port', c['ROUTER_PORT'],
           '--prometheus-host', c['ROUTER_METRICS_BIND_HOST'], '--prometheus-port', c['ROUTER_METRICS_PORT'],
           '--vllm-pd-disaggregation', '--kv-connector', 'mooncake',
           '--prefill', engine_url(c,'P0'), c['P0_BOOTSTRAP_PORT'],
           '--prefill', engine_url(c,'P1'), c['P1_BOOTSTRAP_PORT'], '--decode', engine_url(c,'D1'),
           '--prefill-policy','cache_aware','--decode-policy','round_robin','--max-tree-size','2147483648',
           '--eviction-interval','120','--max-concurrent-requests','4096','--disable-retries',
           '--log-level','warn','--request-timeout-secs',c['ROUTER_REQUEST_TIMEOUT_SECS'],
           '--worker-startup-timeout-secs','7200', '--health-check-interval-secs','2', '--health-check-timeout-secs','1', '--health-failure-threshold','2', '--health-success-threshold','5']
    return dict(name=name, image=c['ROUTER_IMAGE'], entry='/usr/local/bin/vllm-router', env=env,
                memory=0, swap=0, mounts=[], ports=[int(c[k]) for k in ('ROUTER_PORT','ROUTER_METRICS_PORT')], cmd=cmd)


def engine_url(c, slot):
    return 'http://' + c['D1_IP' if slot == 'D1' else 'P_IP'] + ':' + c[slot+'_HTTP_PORT']


def options(p):
    store, router = p['entry'] == 'mooncake_client', p['entry'].endswith('/vllm-router')
    return dict(store=store, router=router, ipc='host' if store else 'private',
                log_size='128m' if router else '10m', log_files='5' if router else '3')


def argv(c, p):
    o = options(p)
    a = [*DOCKER,'run','-d','--pull=never','--name',p['name'],'--label',LABEL+'='+c['SERVICE_PREFIX'],
         '--restart','unless-stopped','--network','host','--runtime','runc','--cgroupns','private',
         '--ipc',o['ipc'],
         '--log-driver','local','--log-opt','max-size='+o['log_size'],'--log-opt','max-file='+o['log_files']]
    if not o['store']:
        a += ['--shm-size','64m']
    if p['memory']:
        a += ['--memory',str(p['memory'])+'g','--memory-swap',str(p['swap'])+'g']
    if o['store']:
        a += ['--init','--ulimit','memlock=-1:-1','--device','/dev/infiniband',
              '--cap-add','IPC_LOCK','--cap-add','SYS_NICE','--security-opt','label=disable']
    for src,dst,rw in p['mounts']:
        a += ['--mount',f'type=bind,src={src},dst={dst}'+('' if rw else ',readonly')]
    for k,v in p['env'].items():
        a += ['-e',k if k == 'OPENAI_API_KEY' else k+'='+v]
    return a + ['--entrypoint',p['entry'],p['image']] + p['cmd']


def directory(p, mode, gid=0, create=True):
    p = Path(p)
    must(p == p.resolve(), f'symlink or noncanonical directory: {p}')
    if create and not p.exists():
        p.mkdir(mode=0o700, parents=True, exist_ok=False)
        os.chown(p, 0, gid)
        p.chmod(mode)
    s = p.stat()
    must(stat.S_ISDIR(s.st_mode) and (s.st_uid, s.st_gid, stat.S_IMODE(s.st_mode)) == (0,gid,mode),
         f'unsafe directory owner/mode: {p}')


def file_bytes(p, mode, limit):
    fd = os.open(p, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, 'rb') as f:
        s = os.fstat(f.fileno())
        must(stat.S_ISREG(s.st_mode) and (s.st_uid,s.st_gid,stat.S_IMODE(s.st_mode)) == (0,0,mode)
             and 0 < s.st_size <= limit, f'unsafe file owner/mode/size: {p}')
        return f.read(limit+1)


def secret_file(c):
    p = Path(c['INTERNAL_API_KEY_FILE'])
    directory(p.parent, 0o700, create=False)
    value = file_bytes(p, 0o600, 65)
    must(re.fullmatch(rb'[0-9a-f]{64}\n?', value), 'invalid engine key format')
    return value.strip().decode('ascii')


def new_file(p, value):
    with os.fdopen(os.open(p, os.O_WRONLY | os.O_NOFOLLOW | os.O_CREAT | os.O_EXCL, 0o600), 'wb') as f:
        f.write(value)


def install_key(c):
    value = sys.stdin.buffer.read(66)
    must(re.fullmatch(rb'[0-9a-f]{64}(?:\x0a)?',value),'stdin must contain exactly one 64-digit hex key')
    p = Path(c['INTERNAL_API_KEY_FILE'])
    must(not p.exists() and not p.is_symlink(),'key path already exists; not overwritten')
    new_file(p,value.strip()+bytes([10]))
    secret_file(c)
    print('Installed root-only engine key; value not displayed.')


def init_host(c, node):
    home = Path(c['R6_SERVICE_HOME'])
    wrapper = Path(c['NUMA_WRAPPER'])
    key_dir = Path(c['INTERNAL_API_KEY_FILE']).parent
    directory(key_dir, 0o700)
    # Auth is supplied separately; don't touch the epoch or overwrite an existing key.
    secret_file(c)
    src = (HERE / 'numa_wrapper.sh').read_bytes()
    must(hashlib.sha256(src).hexdigest() == NUMA_SHA, 'unexpected bundled NUMA wrapper')
    public = (HERE / 'deploy.env').read_bytes()
    for p in (home, wrapper.parent):
        must(p == p.resolve() and (not p.exists() or p.is_dir()), f'unsafe install directory: {p}')
        p.mkdir(mode=0o700, parents=True, exist_ok=True)
        s = p.stat()
        must(s.st_uid == s.st_gid == 0 and not s.st_mode & 0o022, f'unsafe install directory: {p}')
    for p, contents, mode in [(home / 'deploy.env',public,0o644),(wrapper,src,0o755)]:
        if not p.exists() and not p.is_symlink():
            new_file(p,contents)
            p.chmod(mode)
        must(file_bytes(p,mode,65536) == contents, f'existing install file differs: {p}')
    tdir = Path(c['TOKENIZER_DIR'])
    must(output('findmnt','-n','-o','FSTYPE','-T','/dev/shm').strip() == 'tmpfs', '/dev/shm must be tmpfs')
    directory(tdir.parent,0o700)
    directory(tdir,0o700)
    ep = tdir / 'epoch'
    if not ep.exists() and not ep.is_symlink():
        must(not any(tdir.iterdir()), 'tokenizer state exists without an epoch; operator must review')
        new_file(ep, (str(uuid.uuid4())+'\n').encode())
    epoch(tdir)
    for slot in ENGINES[node]:
        directory(Path(c['COMPILE_CACHE_ROOT'])/'peerfix-r6'/'compile'/ENGINE_SUFFIX[slot].split('-')[0]/'tilelang',0o700)
    print('Host dependencies ready; existing key and epoch unchanged.')


def epoch(tdir):
    directory(tdir,0o700,create=False)
    value = file_bytes(tdir/'epoch',0o600,37)
    must(re.fullmatch(rb'[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}\n?',value), 'invalid tokenizer epoch')


def host_check(c, node):
    ip,net,_,_ = node_values(c,node)
    raw = json.loads(output('ip','-j','-4','addr','show','dev',net))
    must(any(a.get('local') == ip for dev in raw for a in dev.get('addr_info',[])), 'wrong host/interface for role')


def image(c, p):
    x, = json.loads(docker('image','inspect',p['image']))
    must(x['Id'] == p['image'] and x['Os'] == 'linux' and x['Architecture'] == 'amd64', 'wrong image ID/platform')
    return x


def preflight_rdma(c,node):
    _,_,gid,hcas = node_values(c,node)
    must(Path('/dev/infiniband').is_dir(), '/dev/infiniband missing')
    for hca in hcas.split(','):
        port = Path('/sys/class/infiniband')/hca/'ports'/'1'
        must('ACTIVE' in (port/'state').read_text(), f'{hca}:1 not active')
        must((port/'gid_attrs'/'types'/gid).read_text().strip() == 'RoCE v2', f'{hca}:1 GID {gid} is not RoCE v2')
        # The RDMA netdev for each HCA can differ from ens86np0 (TCP control NIC).
        must(bool((port/'gid_attrs'/'ndevs'/gid).read_text().strip()), f'{hca}:1 has no GID netdev')


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def wait_http(url, seconds, key=None):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}),NoRedirect())
    headers = {'Authorization': 'Bearer '+key} if key is not None else {}
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        try:
            with opener.open(urllib.request.Request(url,headers=headers),timeout=2) as response:
                if response.status == 200:
                    return
        except (urllib.error.URLError, TimeoutError, OSError):
            pass
        time.sleep(1)
    raise RuntimeError('readiness timeout: '+url)


def start(c,node,role):
    p = plan(c,node,role)
    o = options(p)
    image(c,p)
    names = docker('container','ls','-a','--format','{{.Names}}').splitlines()
    must(p['name'] not in names, 'container name already exists; no replacement')
    listeners = set()
    for row in output('ss','-H','-ltn').splitlines():
        fields = row.split()
        if len(fields) >= 4 and fields[3].rsplit(':',1)[-1].isdigit():
            listeners.add(int(fields[3].rsplit(':',1)[-1]))
    must(not listeners.intersection(p['ports']), 'one or more service ports already listening')
    if p['mounts']:
        driver = Path(c['HOST_LIBCUDA'])
        s = driver.stat()
        must(driver.is_file() and Path('/lib/x86_64-linux-gnu/libcuda.so.1').resolve() == driver
             and s.st_uid == 0 and not s.st_mode & 0o022, 'host cuda driver does not match inspect')
    env = os.environ.copy()
    if o['store']:
        preflight_rdma(c,node)
        mount = Path(c['L3_MOUNT'])
        must(mount.resolve() == mount and output('findmnt','-n','-o','TARGET','-T',str(mount)).strip() == str(mount),
             'L3 mount is not mounted')
        info = os.statvfs(mount)
        must(info.f_bavail * info.f_frsize >= int(c['L3_MAX_BYTES']) + 200*GiB, 'L3 needs 2 TB plus 200 GiB free')
        l3 = l3_path(c)
        wait_http('http://'+c['D1_IP']+':'+c['MASTER_METRICS_PORT']+'/metrics',30)
        group = grp.getgrnam(c['L3_GROUP']).gr_gid
        directory(l3.parent,0o2775,group)
        directory(l3,0o2700,group)
        must(not any(l3.iterdir()), 'L3 namespace is not empty; cold launch refuses reuse')
    elif o['router']:
        key = secret_file(c)
        for slot in ('P0','P1','D1'):
            wait_http(engine_url(c,slot)+'/health',30,key)
        env['OPENAI_API_KEY'] = key
    result = subprocess.run(argv(c,p),env=env,text=True,capture_output=True)
    # Keep even unexpected Docker diagnostics out of logs on the credentialed path.
    must(result.returncode == 0 and re.fullmatch(r'[0-9a-f]{64}',result.stdout.strip()), 'docker run failed; no automatic cleanup')
    print('created '+p['name']+' '+result.stdout.strip()[:12],flush=True)
    if role == 'master':
        wait_http('http://'+c['D1_IP']+':'+c['MASTER_METRICS_PORT']+'/metrics',120)
    elif o['store']:
        wait_http('http://'+node_values(c,node)[0]+':'+c['STORE_HEALTH_PORT']+'/health',120)
    elif o['router']:
        wait_http('http://'+c['ROUTER_BIND_HOST']+':'+c['ROUTER_PORT']+'/health',120,key)


def inspect(name):
    x, = json.loads(docker('container','inspect',name))
    return x


def environment(entries):
    return dict(v.split('=',1) for v in (entries or []))


def check_container(c,p,key):
    x, im = inspect(p['name']), image(c,p)
    g,h,o = x['Config'],x['HostConfig'],options(p)
    env = environment(im['Config'].get('Env'))
    env.update(p['env'])
    if o['router']:
        env['OPENAI_API_KEY'] = key
    labels = dict(im['Config'].get('Labels') or {})
    labels[LABEL] = c['SERVICE_PREFIX']
    host = dict(NetworkMode='host', IpcMode=o['ipc'], Runtime='runc', CgroupnsMode='private',
                RestartPolicy={'Name':'unless-stopped','MaximumRetryCount':0},
                Memory=p['memory']*GiB, MemorySwap=p['swap']*GiB, ShmSize=64*1024**2,
                LogConfig={'Type':'local','Config':{'max-size':o['log_size'],'max-file':o['log_files']}},
                Privileged=False, CpusetCpus='', CpusetMems='',
                OomScoreAdj=0, PidsLimit=None, AutoRemove=False, PortBindings={}, PidMode='',
                Ulimits=[dict(Name='memlock',Hard=-1,Soft=-1)] if o['store'] else [],
                CapAdd=['CAP_IPC_LOCK','CAP_SYS_NICE'] if o['store'] else [], CapDrop=[],
                SecurityOpt=['label=disable'] if o['store'] else [],
                Devices=[dict(PathOnHost='/dev/infiniband',PathInContainer='/dev/infiniband',CgroupPermissions='rwm')]
                if o['store'] else [], DeviceRequests=[], ExtraHosts=[], Init=o['store'])
    observed_mounts = [(m['Source'],m['Destination'],m['RW'],m['Type'],m['Propagation']) for m in x['Mounts']]
    expected_mounts = [(a,b,d,'bind','rprivate') for a,b,d in p['mounts']]
    checks = {'running':x['State']['Running'], 'image':x['Image']==g['Image']==p['image'],
              'name':x['Name']=='/'+p['name'], 'argv':g['Cmd']==x['Args']==p['cmd'],
              'entrypoint':g['Entrypoint']==[p['entry']] and x['Path']==p['entry'],
              'environment':environment(g['Env'])==env, 'labels':g['Labels']==labels,
              'mounts':sorted(observed_mounts)==sorted(expected_mounts),
              'workdir':g['WorkingDir']==(im['Config'].get('WorkingDir') or ''),
              'user':g['User']==(im['Config'].get('User') or '')}
    for field,want in host.items():
        got = h.get(field)
        if want in ([],False) and got is None:
            got = want
        checks[field] = got==want
    must(all(checks.values()), p['name']+' differs: '+', '.join(k for k,v in checks.items() if not v))
    return dict(container=p['name'], id=x['Id'], started_at=x['State']['StartedAt'], image=p['image'],
                rootfs_diff_ids=im['RootFS']['Layers'], matched=list(checks))


def check_engine_dependencies(c,node,key):
    sources = [(c['INTERNAL_API_KEY_FILE'],'/run/bench84-reset-key',False),
               (c['TOKENIZER_DIR'],'/run/glm-tokenizer',True),
               (c['MODEL_DIR'],'/model',False),(c['DRAFT_DIR'],'/draft',False)]
    results = []
    for slot in ENGINES[node]:
        x = inspect(c['SERVICE_PREFIX']+'-'+ENGINE_SUFFIX[slot])
        g = x['Config']; a = g['Cmd']; e = environment(g['Env'])
        mounts = {m['Destination']:(m['Source'],m['Destination'],m['RW']) for m in x['Mounts']}
        numa = '/opt/glm-r6/d/vllm/utils/numa_wrapper.sh' if node=='d1' else '/usr/local/lib/python3.12/dist-packages/vllm/utils/numa_wrapper.sh'
        for m in sources+[(c['NUMA_WRAPPER'],numa,False)]:
            must(mounts.get(m[1])==m, slot+' dependency mount differs: '+m[1])
        ip,net,gid,_ = node_values(c,node)
        hcas = c[slot+'_HCAS']
        want = dict(VLLM_HOST_IP=ip, MC_TCP_BIND_ADDRESS=ip, MOONCAKE_REQUESTER_LOCAL_HOSTNAME=ip,
                    MC_GID_INDEX=gid,NCCL_IB_GID_INDEX=gid,NCCL_SOCKET_IFNAME=net,GLOO_SOCKET_IFNAME=net,
                    NCCL_IB_HCA='='+','.join(h+':1' for h in hcas.split(',')),
                    VLLM_MOONCAKE_BOOTSTRAP_PORT=c[slot+'_BOOTSTRAP_PORT'],
                    VLLM_GLM53_TOKENIZER_SHARED_PATH='/run/glm-tokenizer/segments.db',
                    VLLM_GLM53_TOKENIZER_CACHE_EPOCH_FILE='/run/glm-tokenizer/epoch', MOONCAKE_CONFIG_PATH='/work/mooncake.json')
        must(all(e.get(k)==v for k,v in want.items()),slot+' host-derived env differs')
        for flag,w in [('--host',ip),('--port',c[slot+'_HTTP_PORT']),('--data-parallel-rpc-port',c[slot+'_DP_RPC_PORT']),('--api-key',key)]:
            must(flag in a and hmac.compare_digest(a[a.index(flag)+1],w),slot+' differs: '+flag)
        mc = json.loads((Path(mounts['/work'][0])/'mooncake.json').read_text())
        expected = dict(mode='standalone-store', metadata_server='http://'+c['D1_IP']+':'+c['MASTER_METADATA_PORT']+'/metadata',
                        master_server_address=c['D1_IP']+':'+c['MASTER_RPC_PORT'],protocol='rdma',device_name=hcas,
                        global_segment_size=0,local_buffer_size=2147483648,enable_offload=True,tenant_id='default')
        must(mc==expected,slot+' engine Mooncake JSON differs')
        cache = str(Path(c['COMPILE_CACHE_ROOT'])/'peerfix-r6'/'compile'/ENGINE_SUFFIX[slot].split('-')[0])
        must(mounts.get('/root/.cache')==(cache,'/root/.cache',True) and
             mounts.get('/root/.tilelang')==(cache+'/tilelang','/root/.tilelang',True),slot+' compile-cache mount differs')
        must(x['State']['Running'],slot+' not running')
        results.append(dict(slot=slot,container=x['Name'][1:],started_at=x['State']['StartedAt'],
                            matched=['engine-key','model/draft','NUMA','tokenizer/epoch','RDMA','Mooncake JSON','ports','compile-cache']))
    return results


def check_live(c,node,challenge):
    host_check(c,node)
    preflight_rdma(c,node)
    key = secret_file(c)
    epoch(Path(c['TOKENIZER_DIR']))
    must(hashlib.sha256(file_bytes(c['NUMA_WRAPPER'],0o755,65536)).hexdigest()==NUMA_SHA,'NUMA checksum differs')
    l3 = l3_path(c)
    directory(l3,0o2700,grp.getgrnam(c['L3_GROUP']).gr_gid,False)
    must(output('findmnt','-n','-o','TARGET','-T',str(l3)).strip()==c['L3_MOUNT'],'L3 mount differs')
    items = [check_container(c,plan(c,node,r),key) for r in ROLES[node]]
    result = dict(node=node,infra=items,engine_dependencies=check_engine_dependencies(c,node,key),
                  numa_sha256=NUMA_SHA,tokenizer_epoch_format_and_permissions_match=True,
                  rdma_ports_active=True,l3_mount_and_permissions_match=True)
    if challenge:
        result['_temporary_proof'] = hmac.digest(key.encode(),bytes.fromhex(challenge),'sha256').hex()
    print(json.dumps(result,sort_keys=True))


def check_over_ssh():
    source = Path(__file__).read_text().replace('ENV_TEXT_OVERRIDE = None', 'ENV_TEXT_OVERRIDE = '+repr((HERE/'deploy.env').read_text()),1)
    challenge = secrets.token_hex(32)
    records = []
    proofs = []
    for node,host in [('p','p6kd-85'),('d1','p6kd-86')]:
        p = subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10',host,
            'sudo','-n','python3','-','check-live','--node',node,'--challenge',challenge],
            input=source,text=True,capture_output=True)
        if p.returncode:
            safe = [l for l in p.stderr.splitlines() if l.startswith('infra: ')]
            raise RuntimeError(f'{host} check failed' + (': '+safe[-1][7:] if safe else ''))
        record = json.loads(p.stdout)
        proofs.append(record.pop('_temporary_proof'))
        records.append(record)
    must(hmac.compare_digest(*proofs),'host engine keys differ')
    print(json.dumps(dict(nodes=records, cross_host_engine_key_match=True),indent=2,sort_keys=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['render','install-key','init-host','start','check-live','check-ssh'])
    parser.add_argument('--node',choices=ROLES)
    parser.add_argument('--service',choices=['master','store-p','store-d1','router'])
    parser.add_argument('--challenge', help=argparse.SUPPRESS)
    a = parser.parse_args()
    must(a.service is None or a.action in ('render','start'),'--service applies only to render or start')
    must(a.challenge is None or a.action=='check-live','invalid check challenge')
    if a.action == 'check-ssh':
        check_over_ssh()
        return
    c = config()
    must(a.node is not None,'--node p|d1 required')
    services = ROLES[a.node]
    if a.service:
        must(a.service in services, 'service does not belong to this host')
        services = (a.service,)
    if a.action == 'render':
        result = []
        for role in services:
            p = plan(c,a.node,role)
            result.append(dict(role=role,argv=argv(c,p),env=p['env']))
        print(json.dumps(result,indent=2))
        return
    must(os.geteuid()==0,'run on the target host as root')
    os.umask(0o077)
    if a.action == 'check-live':
        check_live(c,a.node,a.challenge)
    else:
        host_check(c,a.node)
        lockdir = Path(c['INTERNAL_API_KEY_FILE']).parent
        directory(lockdir,0o700,create=a.action in ('init-host','install-key'))
        fd = os.open(lockdir,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
        try:
            fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if a.action=='install-key':
                install_key(c)
            elif a.action=='init-host':
                init_host(c,a.node)
            else:
                must(a.service is not None,'start requires one explicit --service')
                start(c,a.node,a.service)
        finally:
            os.close(fd)


if __name__ == '__main__':
    try:
        main()
    except (RuntimeError, OSError, ValueError, KeyError, subprocess.SubprocessError) as e:
        # Docker/subprocess output can contain credentials; never print it.
        print('infra: '+(str(e) if isinstance(e,RuntimeError) else type(e).__name__),file=sys.stderr)
        sys.exit(1)
