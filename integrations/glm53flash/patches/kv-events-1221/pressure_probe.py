"""Run inside disposable --network=none Mooncake QA namespace only (qa0 dummy 192.0.2.87)."""
import sys, os
import socket
if {name for _,name in socket.if_nameindex()} - {'tunl0'} != {'lo','qa0'} or any(line.split()[1]=='00000000' for line in open('/proc/net/route').readlines()[1:]):
    raise SystemExit('Requires isolated lo + qa0 only')
mode = sys.argv.pop(1)
import ast,ctypes,time,threading,logging,sys
from types import SimpleNamespace as Obj
from pathlib import Path
from mooncake.store import MooncakeDistributedStore,ReplicateConfig
logger=logging.getLogger('qa');MOONCAKE_NO_AVAILABLE_HANDLE=-200
source=Path(sys.argv[1]);nodes=[n for n in ast.walk(ast.parse(source.read_bytes())) if isinstance(n,ast.FunctionDef) and n.name in ('_retry_pressure_put','_sum_batch_bytes')];exec(compile(ast.Module(nodes, []), str(source), 'exec'))
s=MooncakeDistributedStore();opts=['192.0.2.87','http://127.0.0.1:63342/metadata',0,128<<20,'tcp','','127.0.0.1:63341'];print('setup',s.setup(*opts));print('hostname',s.get_hostname());print(s.allocate_and_mount_segment.__doc__)
if mode == "stress":
    import urllib.request
    print('mounted',s.allocate_and_mount_segment(1215<<20,'tcp')['ret']);blob=b'Q'*30159360
    start=time.monotonic();tag='qa'+str(time.time_ns());res=[]
    for i in range(41):
     if i==35: time.sleep(2.2)
     rc=s.put(tag+str(i),blob);res.append(rc)
     if i>=37: time.sleep(.12)
     if i in (39,40):print('usage',urllib.request.urlopen('http://127.0.0.1:63343/metrics/summary').read()[:118])
    print('failures',[(i,c) for i,c in enumerate(res) if c], 'last ok',s.get(tag+'40')==blob);s.close()
if mode == "mixed":
    from collections import Counter
    print('segments',[s.allocate_and_mount_segment(1215<<20,'tcp')['ret'] for i in range(2)])
    # Five native-sized groups. Spread over two segments with 2s lease.
    blobs=[b'V'*int(x*(1<<20)) for x in (28.5,26.125,26.125,28.961,2.5)]
    results=Counter();tag='mixed'+str(time.time_ns());
    for i in range(160):
     code=s.put(tag+str(i),blobs[i%5]);results[code]+=1
     if i==85:time.sleep(2.1)
     if i>=86:time.sleep(.025)
    print('first_put',results,'last_valid',s.get(tag+'159')==blobs[4]);s.close()
if mode == "pin":
    print('mount',s.allocate_and_mount_segment(256<<20,'tcp')['ret']);tag='hold'+str(time.time_ns());blob=b'B'*(8<<20);cfg=ReplicateConfig();cfg.with_hard_pin=True;print('puts',sum(s.put(tag+str(i),blob,cfg)==0 for i in range(31)));time.sleep(1.2);print('retained',sum(s.is_exist(tag+str(i)) for i in range(31)));time.sleep(1.6);print('reclaimed',31-sum(s.is_exist(tag+str(i)) for i in range(31)));s.close()
if mode == "frag":
    print('mount',s.allocate_and_mount_segment(512<<20,'tcp')['ret']);tag='frag'+str(time.time_ns());blob=b'C'*(16<<20);assert all(s.put(tag+str(i),blob)==0 for i in range(30));print('removed',sum(s.remove(tag+str(i))==0 for i in range(0,30,2)));time.sleep(2.3);print('remaining',sum(s.is_exist(tag+str(i)) for i in range(30)));print('write',s.put(tag+'new',b'F'*(30<<20)));s.close()
if mode == "sim":
    n=1<<20;buf=ctypes.create_string_buffer(b'A'*n);addr=ctypes.addressof(buf);assert s.register_buffer(addr,n)==0
    keys=['lab'+str(time.time_ns())+str(i) for i in range(3)];args=[keys,[[addr]]*3,[[n]]*3];rc=ReplicateConfig();before=s.batch_put_from_multi_buffers(*args,rc);print('before',before);assert before==[-200]*3
    t=time.monotonic();calls=[]
    def mount():
     time.sleep(.413);print('mount',s.allocate_and_mount_segment(256<<20,'tcp')['ret'],round(time.monotonic()-t,3))
    def put(*args):
     calls.append(round(time.monotonic()-t,3));return s.batch_put_from_multi_buffers(*args)
    th=threading.Thread(target=mount);th.start();obj=Obj(_pressure_retry_after=0,is_live_store_job=lambda *a:True,store_service=Obj(put=put),replicate_config=rc,_record_operation=lambda *a,**kw:None)
    result=_retry_pressure_put(obj,None,*args,None,before);th.join();print('retries',calls,'after',result,'readback',sum(s.get(k)==b'A'*n for k in keys));s.unregister_buffer(addr);s.close()