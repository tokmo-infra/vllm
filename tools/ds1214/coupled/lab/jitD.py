from pathlib import Path
import sys,types,os,re
root=Path('/lab')
def build(name,gin=False):
 f=root/'fi31/megamoe.py';src=f.read_text().replace('uri = "megamoe_sm120_mxfp4"','uri = "x18_'+name+'_v1"').replace('uri = "megamoe_sm120_gin_session"','uri = "x18_sess_'+name+'_v1"')
 jit=types.ModuleType('flashinfer.jit.x18'+name);jit.__package__='flashinfer.jit';exec(compile(src,str(f),'exec'),jit.__dict__);jit._csrc_dir=lambda:root/name
 return jit.gen_megamoe_sm120_gin_session_module(True) if gin else jit.gen_megamoe_sm120_mxfp4_module(True,3,True)
def prep(name):
 d=root/name;d.mkdir(exist_ok=True);head='sm120_mxfp4_mega_moe.cuh';inc='<flashinfer/megamoe/'+head+'>';repl='"'+str(d/head)+'"'
 h=(root/'h74.cuh').read_text();c=(root/'c74.cu').read_text().replace(inc,repl);g=(root/'gin103.cu').read_text().replace(inc,repl)
 assert repl in c and repl in g
 h=h.replace('kDispChunks = 4;', 'kDispChunks = 8;')
 c=c[:c.index('  switch (width)')]+'''  TVM_FFI_ICHECK(world==16 && capacity<=160 && (experts==384 || experts==128 || experts==416 || experts==448 || experts==512));
  if(width<=16)sm120_launch<16>(a,dev,stream);
  else sm120_launch_gated<32>(a,dev,stream,gate);
'''+c[c.index('\n}',c.index('  switch (width)')):]
 c=c.replace('  const bool gate =','  a.chunk_rows = topk == 6 ? 192 : 512; const bool gate =')
 (d/head).write_text(h);(d/'megamoe_sm120_mxfp4.cu').write_text(c);(d/'megamoe_sm120_gin_session.cu').write_text(g)
 build(name,True).build();build(name).build()
if __name__=='__main__':prep('hot18')

