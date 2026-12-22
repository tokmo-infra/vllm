# SPDX-License-Identifier: Apache-2.0
"""SM120: compare original and short-row KDA paths with mixed lengths and page crossings."""
import argparse
import linecache
import statistics
import sys
import types
from pathlib import Path
from types import SimpleNamespace as NS

H, D, Q = 64, 128, 6
SOURCE = Path('vllm/models/kimi_k3/nvidia/ops/recoverssm.py')


def load(src, mode, dim_first):
    # Use real torch and Triton. Strip the four single-line vLLM imports only;
    # the CuTe backend is never requested. Keep source available to @triton.jit.
    import triton
    import triton.language as tl

    lines = src.splitlines(True)
    imports = [i for i, line in enumerate(lines) if line.startswith('from vllm.')]
    if len(imports) != 4:
        raise ValueError('unexpected vLLM imports')
    for i in imports:
        lines[i] = '\n'
    name = '_kdatest_' + mode + ('_ds' if dim_first else '_sd')
    filename = str(Path(__file__).with_name(name + '.py').absolute())
    linecache.cache[filename] = (sum(map(len, lines)), None, lines, filename)
    module = types.ModuleType(name)
    sys.modules[name] = module
    module.__file__ = filename
    module.triton, module.tl = triton, tl
    module.NULL_BLOCK_ID = 0
    module.is_conv_state_dim_first = lambda: dim_first
    exec(compile(''.join(lines), filename, 'exec'), vars(module))
    module._GLM_KDA_MODE = mode
    module._GLM_KDA_VERIFY = mode in ('1', 'verify', 'vector')
    module._GLM_KDA_COMMIT = mode in ('1', 'commit', 'vector')
    return module


def tensor(x):
    return torch.tensor(x, device='cuda', dtype=torch.int32)


def plan(lengths, accepts, computed, block, *, mixed=False, align=True):
    b = len(lengths)
    # The table, counts and accepts are request-ordered. Verify records are
    # spec-ordered. Share no writable blocks across independent requests.
    order = list(reversed(range(b))) if mixed else list(range(b))
    src = list(range(1, b + 1))
    table, acc, done = [[0, 0] for _ in src], [0] * b, [0] * b
    blocks = b + 1
    for i, r in enumerate(order):
        acc[r], done[r] = accepts[i], computed[i]
        table[r][0] = src[i]
        if computed[i] + lengths[i] > block:
            table[r][1] = blocks
            blocks += 1
    if mixed:
        src[4] = 0                    # null source with nonzero length
        table[order[7]][0] = 0       # null final with non-null source
        table[order[10]][0] = blocks # separate boundary, source and final
        blocks += 1
    indices = torch.zeros((b, Q), dtype=torch.int32, device='cuda')
    indices[:, 0].copy_(tensor(src))
    cu = [0]
    for length in lengths:
        cu.append(cu[-1] + length)
    return NS(b=b, blocks=blocks, tokens=cu[-1], indices=indices[:, 0],
              cu=tensor(cu), accepts=tensor(acc), mapping=tensor(order) if mixed else None,
              table=tensor(table) if align else None, done=tensor(done) if align else None,
              block=block if align else None)



def fixture(mod, meta, layers, dtype, bound, dim_first, offset=0):
    b, n, blocks = meta.b, meta.tokens, meta.blocks
    bf = torch.bfloat16

    def rand(*shape, dt=bf):
        return torch.empty(shape, device='cuda', dtype=dt).normal_(0, .25)

    def layer():
        shape = (blocks, 3 * H * D, 8) if dim_first else (blocks, 8, 3 * H * D)
        conv = rand(*shape)
        size = blocks * H * D * D
        state = rand(size + offset, dt=dtype)[offset:].view(blocks, H, D, D)
        rec = mod.KDARecoverSSMRecords.allocate(b, H, Q, D, bf, torch.device('cuda'))
        rec.correction.fill_(17.)
        rec.key_gate.fill_(-13.)
        return NS(kv_cache=(conv, state), recoverssm_records=rec, local_num_heads=H,
                  head_dim=D, A_log=rand(H, dt=torch.float32),
                  dt_bias=rand(H, D, dt=torch.float32), gate_lower_bound=bound)

    # Match the noncompact token stride of q/k/v after the packed convolution.
    items = [layer() for _ in range(layers)]
    qkv = [rand(1, n, 3, H, D).unbind(2) for _ in items]
    gates = [rand(1, n, H, D) for _ in items]
    beta = [rand(1, n, H * 4)[:, :, :H] for _ in items]
    outs = [torch.full_like(g, 19.) for g in gates]
    return NS(items=items, meta=meta, qkv=qkv, gates=gates, beta=beta, outs=outs)



class Work:
    def __init__(self, mod, f, groups):
        self.mod, self.f = mod, f
        self.ctx = []
        start = 0
        for size in groups:
            self.ctx.append(mod.KDARecoverSSMCommitContext.create(
                f.items[start:start+size], spec_query_len=Q, max_num_reqs=f.meta.b,
                backend='triton'))
            start += size
        if start != len(f.items):
            raise ValueError('group coverage')

    def verify(self):
        f = self.f
        m = f.meta
        for i, layer in enumerate(f.items):
            self.mod.kda_recoverssm_verify(
                *f.qkv[i], f.gates[i], f.beta[i], layer.A_log, layer.dt_bias,
                layer.gate_lower_bound, layer.kv_cache[1], layer.recoverssm_records,
                m.cu, m.indices, Q, out=f.outs[i])

    def commit(self):
        m = self.f.meta
        for ctx in self.ctx:
            ctx.commit(m.accepts, m.indices, m.cu, m.mapping, m.table, m.done, m.block)

    def outputs(self):
        for i, layer in enumerate(self.f.items):
            yield f'{i}.out', self.f.outs[i]
            yield f'{i}.correction', layer.recoverssm_records.correction
            yield f'{i}.kg', layer.recoverssm_records.key_gate

    def states(self):
        for i, layer in enumerate(self.f.items):
            yield f'{i}.conv', layer.kv_cache[0]
            yield f'{i}.state', layer.kv_cache[1]

    def plans(self):
        for i, ctx in enumerate(self.ctx):
            for key in ('commit_lens', 'final_state_indices',
                        'boundary_state_indices', 'boundary_recovery_lens'):
                yield f'group{i}.{key}', getattr(ctx, key)


def snapshot(pairs):
    return {name: t.clone() for name, t in pairs}


def restore(pairs, saved):
    for name, t in pairs:
        t.copy_(saved[name])


def compare(label, pairs, saved):
    # Integer views also catch signed zero and BF16 bit differences.
    for name, t in pairs:
        ref = saved[name]
        bits = {2: torch.int16, 4: torch.int32, 8: torch.int64}[t.element_size()]
        if t.dtype != ref.dtype or t.shape != ref.shape:
            raise AssertionError(f'{label}/{name}: shape or dtype mismatch')
        actual, expected = t.view(bits), ref.view(bits)
        if not torch.equal(actual, expected):
            bad = (actual != expected).reshape(-1)
            first = bad.int().argmax().item()
            at = tuple(int(i) for i in torch.unravel_index(torch.tensor(first), t.shape))
            raise AssertionError(f'{label}/{name} mismatches={bad.sum().item()} '
                                 f'first={at} expected={ref[at].item()} got={t[at].item()} '
                                 f'bits={expected[at].item()}/{actual[at].item()}')


def capture(fn):
    fn()  # JIT and allocator warmup on this non-default stream
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        fn()
    return graph



def checked_graphs(label, a, b):
    # Both implementations operate on identical physical addresses/strides.
    initial = snapshot(a.states())
    sentinel = snapshot(a.outputs())
    vg = [capture(w.verify) for w in (a, b)]
    cg = [capture(w.commit) for w in (a, b)]
    replay_check(label, a, b, vg, cg, initial, sentinel)
    if a.f.meta.mapping is not None:
        # Same 48-token buffer, same captured graph, new device row boundaries.
        cu = a.f.meta.cu
        saved_cu = cu.clone()
        cu.copy_(tensor(list(range(0, 49, 4))))
        replay_check(label + '/uniform4', a, b, vg, cg, initial, sentinel)
        cu.copy_(saved_cu)
        replay_check(label + '/mixed-again', a, b, vg, cg, initial, sentinel)
    restore(a.states(), initial)
    print('PASS bitwise', label, flush=True)
    return vg, cg, initial


def replay_check(label, a, b, vg, cg, initial, sentinel):
    for i, w in enumerate((a, b)):
        restore(w.states(), initial)
        restore(w.outputs(), sentinel)
        vg[i].replay()
        compare(label + '/verify-readonly', w.states(), initial)
        if i == 0:
            outputs = snapshot(w.outputs())
        else:
            compare(label, w.outputs(), outputs)
        cg[i].replay()
        if i == 0:
            plans = snapshot(w.plans())
            result = snapshot(w.states())
        else:
            compare(label, w.plans(), plans)
            compare(label, w.states(), result)


def time_pair(label, graphs, reset, rounds, warmup):
    for _ in range(warmup):
        for g in graphs:
            reset()
            g.replay()
    torch.cuda.synchronize()
    events = []
    for _ in range(rounds):
        for i in (0, 1, 1, 0):
            start = torch.cuda.Event(enable_timing=True)
            stop = torch.cuda.Event(enable_timing=True)
            reset()  # on-stream, outside the timed region
            start.record()
            graphs[i].replay()
            stop.record()
            events.append((i, start, stop))
    torch.cuda.synchronize()
    samples = [[], []]
    for i, start, stop in events:
        samples[i].append(start.elapsed_time(stop))
    a, b = map(statistics.median, samples)
    print(f'{label} ms/step median ref={a:.5f} fast={b:.5f} speedup={a/b:.4f}x '
          f'delta={a-b:+.5f} samples/side={len(samples[0])} '
          f'ranges={[(round(min(x),4),round(max(x),4)) for x in samples]}', flush=True)



def check_cases(ref, fast, args):
    block = args.block
    lengths = [4, 6, 5, 0, 4, 2, 6, 1, 3, 5, 6, 6]  # sum=48, max=6
    accepts = [4, 3, 5, 9, 3, 7, 0, 1, -1, 4, 6, 6]
    computed = [0, block-3, block-2, 0, 0, block, 0, 0, 0, block-1, block-5, block-6]
    for dim_first, dt, bound, align, offset in (
        (False, torch.float32, -5., True, 0),
        (True, torch.bfloat16, None, True, 0),
        (False, torch.float32, None, True, 1),
        (False, torch.float32, -5., False, 0),
    ):
        old = load(ref, '0', dim_first)
        new = load(fast, args.mode, dim_first)
        meta = plan(lengths, accepts, computed, block, mixed=True, align=align)
        f = fixture(old, meta, 2, dt, bound, dim_first, offset)
        a, b = Work(old, f, [2]), Work(new, f, [2])
        if args.mode == 'vector' and bool(b.ctx[0]._glm_kda_vec) != (offset == 0):
            raise AssertionError('bad state alignment guard')
        label = f'mixed {dt} align={align} DS={dim_first} offset={offset} bound={bound}'
        checked_graphs(label, a, b)
        # Confirm the fixture really hits distinct and aliased destinations.
        if align:
            ctx = a.ctx[0]
            edge, final = ctx.boundary_state_indices.tolist(), ctx.final_state_indices.tolist()
            if not (edge[0] == 0 and edge[1] == final[1] > 0 and edge[2] == 3
                    and final[2] != 3 and edge[10] != final[10] and edge[10] > 12):
                raise AssertionError(f'unexpected plan {edge=} {final=}')
        del a, b, f


def bench(ref, fast, args):
    n, width = args.batch, args.width
    counts = [min(width, args.accept[i % len(args.accept)]) for i in range(n)]
    done = [args.block - 1 if args.cross_every and i % args.cross_every == 0 else 0
            for i in range(n)]
    meta = plan([width] * n, counts, done, args.block)
    old, new = load(ref, '0', args.ds), load(fast, args.mode, args.ds)
    dt = torch.float32 if args.state == 'fp32' else torch.bfloat16
    f = fixture(old, meta, sum(args.groups), dt, args.bound, args.ds)
    a, b = Work(old, f, args.groups), Work(new, f, args.groups)
    print('bench', vars(args), 'mean accepted', sum(counts)/n,
          'distinct boundaries', sum(x+y > args.block for x,y in zip(done,counts)),
          'vector eligible+enabled', b.ctx[0]._glm_kda_vec, flush=True)
    vg, cg, initial = checked_graphs('benchmark shape', a, b)
    time_pair('verify', vg, lambda: None, args.rounds, args.warmup)
    time_pair('commit+plan+conv', cg, lambda: restore(a.states(), initial),
              args.rounds, args.warmup)



def integers(s):
    return [int(x) for x in s.split(',')]


def main():
    global torch
    local = Path(__file__).with_name('rec2.source')
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--source', type=Path, default=SOURCE if SOURCE.is_file() else local)
    p.add_argument('--mode', choices=['verify'], default='verify')
    p.add_argument('--check-only', action='store_true', help='only run mixed correctness cases')
    p.add_argument('--batch', type=int, default=24)
    p.add_argument('--width', type=int, choices=[4, 6], default=4)
    p.add_argument('--groups', type=integers, default=[12, 11, 11])
    p.add_argument('--block', type=int, default=128)
    p.add_argument('--accept', type=integers, default=[1, 2, 3, 4], help='cyclic commit lengths')
    p.add_argument('--cross-every', type=int, default=0, help='every Nth row starts 1 before block end')
    p.add_argument('--bound', type=lambda x: None if x=='none' else float(x), default=-5.)
    p.add_argument('--state', choices=['fp32', 'bf16'], default='fp32')
    p.add_argument('--ds', action='store_true', help='use dim-first conv state instead of SD')
    p.add_argument('--rounds', type=int, default=10)
    p.add_argument('--warmup', type=int, default=3)
    args = p.parse_args()
    if (min(args.batch, args.rounds, *args.groups) < 1 or args.block < Q
            or min(args.accept) < 0 or min(args.cross_every, args.warmup) < 0):
        p.error('invalid sizes, lengths or trial counts')
    base = candidate = args.source.read_text()
    import torch
    import triton
    print('source', args.source, 'mode', args.mode, 'torch', torch.__version__,
          'triton', triton.__version__, 'device', torch.cuda.get_device_name(), flush=True)
    torch.cuda.manual_seed(120)
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        check_cases(base, candidate, args)
        if not args.check_only:
            bench(base, candidate, args)
        torch.cuda.synchronize()


if __name__ == '__main__':
    main()
