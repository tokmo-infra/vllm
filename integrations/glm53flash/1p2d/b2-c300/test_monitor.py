import ast, asyncio, contextlib, errno, itertools, sys
import zmq, zmq.asyncio

def helper(data):
    tree=ast.parse(data)
    body=[n for n in tree.body if (isinstance(n,ast.FunctionDef) and n.name=='_lost_peer_monitor') or
        (isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='_PULL_MONITOR_IDS' for t in n.targets))]
    assert len(body) in (1,2)
    ns={'contextlib':contextlib,'itertools':itertools,'zmq':zmq,'_PULL_LOST_EVENTS':zmq.EVENT_DISCONNECTED|zmq.EVENT_CONNECT_RETRIED}
    exec(compile(ast.Module(body=body,type_ignores=[]),'<monitor helper>','exec'),ns)
    return ns['_lost_peer_monitor']

base,fix=map(helper,(__import__('pathlib').Path(x).read_bytes() for x in sys.argv[1:]))
ctx=zmq.asyncio.Context(); sock=ctx.socket(zmq.DEALER); hold=ctx.socket(zmq.PAIR)
try:
    hold.bind(f'inproc://monitor.s-{sock.FD}')
    try:
        with base(sock): raise AssertionError('expected occupied endpoint')
    except zmq.ZMQError as exc:
        assert exc.errno==errno.EADDRINUSE, exc.errno
    for _ in range(128):
        with fix(sock) as m:
            assert not m.closed
        assert m.closed
    try:
        with fix(sock) as m:
            raise RuntimeError('unchanged propagation')
    except RuntimeError as exc:
        assert str(exc)=='unchanged propagation' and m.closed
    print('PASS: live libzmq occupied default address, 128 replacements, exception cleanup')
finally:
    hold.close(linger=0); sock.close(linger=0); ctx.term()
