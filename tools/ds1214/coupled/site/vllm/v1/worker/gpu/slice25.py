# Isolated DS1214 worker. Trigger outside graph replay, 12 full decode steps only.
import os,torch,json,time,re
class Slice25:
    def __init__(self):
        self.prof=None;self.poll=0.;self.sizes=[]
    def tick(self,n):
        if self.prof is None:
            now=time.monotonic()
            if now<self.poll:return
            self.poll=now+.2
            try:
                with open('/lab/profile25','r') as f: name=f.read(40).strip()
            except FileNotFoundError:return
            if not re.fullmatch('[a-zA-Z0-9]{1,32}',name):return
            self.path='/lab/logs/'+name+'.cu25'
            if os.path.exists(self.path):return
            os.unlink('/lab/profile25')
            self.sizes=[]
            self.prof=torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA])
            self.prof.start()
        if len(self.sizes)<12:
            self.sizes.append(n);return
        p=self.prof; self.prof=None
        torch.cuda.synchronize();p.stop()
        events=[[e.name,e.time_range.start,e.time_range.end,e.device_resource_id,e.device_index] for e in p.events() if e.device_type==torch.autograd.DeviceType.CUDA]
        with open(self.path+'.tmp','w') as f:json.dump(dict(sizes=self.sizes,events=events),f)
        os.replace(self.path+'.tmp',self.path)
        print('D17 Slice25',self.sizes,len(events),flush=True)

