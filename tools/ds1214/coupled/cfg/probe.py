import sys,torch,torch.distributed as d,torch.multiprocessing as mp,os,datetime
from flashinfer.jit.megamoe import gen_megamoe_sm120_gin_session_module

def access():
 import subprocess,glob
 devs=glob.glob('/dev/infiniband/uverbs*')+['/dev/nvidiactl','/dev/nvidia-uvm']
 uuids=set()
 import xml.etree.ElementTree as ET
 for gpu in ET.fromstring(subprocess.check_output(['nvidia-smi','-q','-x'])).findall('gpu'):
  uuid,minor=gpu.findtext('uuid'),gpu.findtext('minor_number');uuids.add(uuid);devs.append('/dev/nvidia'+minor)
 assert uuids==set(os.environ['HOST_UUIDS'].split(',')) and len(uuids)==torch.cuda.device_count()==8 and len(devs)>=18
 for path in devs:os.close(os.open(path,os.O_RDWR))
 print('OPEN_OK',len(devs),flush=True)
def go(local):
 rank=local+int(sys.argv[1]);torch.cuda.set_device(local)
 d.init_process_group('nccl',init_method='tcp://11.3.0.81:27819',rank=rank,world_size=16,timeout=datetime.timedelta(seconds=80),device_id=torch.device('cuda',local))
 t=torch.tensor([rank],device='cuda');d.all_reduce(t);assert t.item()==120
 s=gen_megamoe_sm120_gin_session_module(True).build_and_load();d.barrier()
 h=int(s.megamoe_sm120_gin_session_create(int(d.group.WORLD._get_backend(torch.device('cuda'))._comm_ptr()),rank,16,2**25,4));info=list(s.megamoe_sm120_gin_session_info(h));print('GIN_OK',rank,info[-2:],flush=True);d.barrier();s.megamoe_sm120_gin_session_close(h);d.destroy_process_group()
if __name__=='__main__':access();mp.spawn(go,nprocs=8)


