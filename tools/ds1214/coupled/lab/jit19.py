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
 h=h.replace('quad_transpose(v, c);','').replace('size_t((nb0 + j) * 16 + g + 8 * r) * (K / 2)) + c;', 'size_t((nb0+j)*16)*(K/2)) + 32*r + lane;').replace('wp[j][r] + (k0 / 2 + p) * 4','wp[j][r] + (k0 / 2 + p) * 64').replace('size_t(nb0 * 16 + (lane & 15)) * (K / 2);','size_t(nb0 * 16) * (K/2) + (lane & 15)*128;').replace('(pf + k0 * 32 + kPfAhead)','(pf + (k0 * 32 + kPfAhead)*16)').replace('kPfAhead = 128;', 'kPfAhead = 256;')
 assert '32*r + lane;' in h
 for var,val in [('H',5120),('I',2304),('EL',32),('W',16),('TOPK',6)]:h=re.sub(r'\ba[.]'+var+r'\b',str(val),h)
 if name.endswith('t'):
  h=h.replace('const int need = ((m.ne[el] + kTileN - 1) / kTileN) * nblk1;', 'const int need=nblk1;').replace('ctr + kCtrL1 + el','ctr + kCtrTile + tile_g').replace('tile_g, 1) == nblk2 - 1','tile_g, 1) == nblk1+nblk2 - 1').replace('/ nblk1 + tiles_max);','/ nblk1 + 1);')
  h=h.replace('return (int(blockIdx.x) + peer) % a.gin.nctx;', 'return (a.rank+peer)%a.gin.nctx;')
 c=c[:c.index('  switch (width)')]+'''  TVM_FFI_ICHECK(world==16 && capacity<=160 && experts==512 && hidden==5120 && inter==2304 && topk==6);
  if(width<=16)sm120_launch<16>(a,dev,stream);
  else if(width==24)sm120_launch<24>(a,dev,stream);
  else sm120_launch_gated<32>(a,dev,stream,gate);
'''+c[c.index('\n}',c.index('  switch (width)')):]
 c=c.replace('  const bool gate =','  a.chunk_rows = topk == 6 ? 192 : 512; const bool gate =')
 (d/head).write_text(h);(d/'megamoe_sm120_mxfp4.cu').write_text(c);(d/'megamoe_sm120_gin_session.cu').write_text(g)
 build(name).build()
if __name__=='__main__':
 import concurrent.futures as cf
 with cf.ThreadPoolExecutor(3) as ex:list(ex.map(prep,sys.argv[1:]))

