"""Read-only: compare the dry-run argv with running engines on both SSH hosts."""
import json, os, pathlib, subprocess, uuid

here = pathlib.Path(__file__).resolve().parent
image = (here/'launch/final-image.id').read_text().strip()
for role, host in [('p','p6kd-85'),('d1','p6kd-86')]:
    env = dict(os.environ, NODE_ROLE=role, ENGINE_IMAGE=image, R6_DRY_ARGV='1', R6_DEPLOY_ENV=str(here/'infra/deploy.env'))
    raw = subprocess.check_output(['bash', here/'launch/launch.sh', 'dry-run'], env=env)
    for row in raw.decode().removesuffix(chr(0)*2).split(chr(0)*2):
        a = row.split(chr(0)); name = a[a.index('--name')+1]; expected = a[a.index('--entrypoint')+3:];
        x, = json.loads(subprocess.check_output(['ssh','-o','BatchMode=yes',host,'sudo','-n','docker','inspect',name]))
        actual = x['Config']['Cmd'][:]; actual[actual.index('--api-key')+1] = '<redacted-dry-run>'
        i = actual.index('--kv-transfer-config')+1
        eid = json.loads(actual[i])['engine_id']; suffix = eid[len(name)+1:]
        if eid != name+'-'+str(uuid.UUID(suffix)): raise SystemExit('unexpected engine_id: '+name)
        actual[i] = actual[i].replace(eid,name+'-DRY-RUN')
        if actual != expected or not x['State']['Running'] or x['Image'] != image: raise SystemExit('image/argv/state mismatch: '+name)
        env_live=dict(v.split('=',1) for v in x['Config']['Env']); env_plan=dict(a[i+1].split('=',1) for i,flag in enumerate(a) if flag=='-e')
        if any(env_live.get(k)!=v for k,v in env_plan.items()):raise SystemExit('environment differs: '+name)
        print('PASS',host,name,'image, state, argv and explicit environment')
