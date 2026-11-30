"""Parse actual launcher argv and construct the exact image's VllmConfig."""
import ast
import inspect
import os
from pathlib import Path
import sys

role = sys.argv[1]
data = Path('/input-argv').read_bytes().decode()
assert data.endswith('\0\0')
commands = [part.split('\0') for part in data[:-2].split('\0\0')]
site = '/usr/local/lib/python3.12/dist-packages' if role == 'p' else '/opt/glm-r6/d'
assert len(commands) == (2 if role == 'p' else 1)
for a in commands:
    e = a.index('--entrypoint')
    assert a[e + 1] == '/usr/local/bin/vllm' and a[e + 3:e + 5] == ['serve', '/model']
    opts, args = a[:e], a[e + 5:]
    role_env = dict(opts[i + 1].split('=', 1) for i, x in enumerate(opts) if x == '-e')
    assert os.getenv('PYTHONPATH') == role_env.get('PYTHONPATH')
    assert role_env["VLLM_USE_RUST_FRONTEND"] == "0"
    assert '--label' in opts and '/run/bench84-reset-key:ro' in '\n'.join(opts)
    assert not any('BF16' in k or 'RETAIN_STORE_SOURCE' in k for k in role_env)
    os.environ.update({k: v for k, v in role_env.items() if k != 'PYTHONPATH'})

    import torch
    from vllm import envs
    from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import MultiConnector
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store import scheduler, worker
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.entrypoints.launchers.cli_args import make_arg_parser, validate_parsed_serve_args
    from vllm.platforms import current_platform
    from vllm.usage.usage_lib import UsageContext
    from vllm.utils.argparse_utils import FlexibleArgumentParser
    from vllm.v1.core.sched import scheduler as core
    assert current_platform.is_cuda()
    for module in (scheduler, worker, core):
        assert str(Path(module.__file__)).startswith(site + '/vllm/'), module.__file__
    parsed = make_arg_parser(FlexibleArgumentParser()).parse_args(['/model', *args])
    validate_parsed_serve_args(parsed)
    assert parsed.api_server_count == 3 and not envs.VLLM_USE_RUST_FRONTEND
    parsed.model = parsed.model_tag
    cfg = AsyncEngineArgs.from_cli_args(parsed).create_engine_config(
        UsageContext.OPENAI_API_SERVER
    )
    assert cfg.use_v2_model_runner and envs.VLLM_DFLASH_COMPACT_DRAFT_KV
    assert cfg.cache_config.use_kda_recoverssm and cfg.cache_config.use_replayssm
    assert cfg.cache_config.mamba_cache_mode == 'align'
    assert cfg.mamba_config.backend.name == 'TRITON'
    assert cfg.cache_config.cache_dtype == 'nvfp4'
    assert cfg.model_config.max_model_len >= 150_000
    assert cfg.speculative_config.method == 'dflash' and cfg.num_speculative_tokens == 5
    assert cfg.parallel_config.data_parallel_size == (4 if role == 'p' else 8)
    assert cfg.compilation_config.max_cudagraph_capture_size == (144 if role == 'p' else 192)
    if role == 'd1':
        assert cfg.compilation_config.cudagraph_mode.name == 'FULL_DECODE_ONLY'
    outer = cfg.kv_transfer_config
    assert outer.supports_glm_kda_state_transfer()
    children = MultiConnector._get_connector_classes_and_configs(cfg)
    assert [typ.__name__ for typ, _ in children] == ['MooncakeConnector', 'MooncakeStoreConnector']
    pd, sc = [c.kv_transfer_config for _, c in children]
    extra = sc.kv_connector_extra_config
    assert pd.kv_role == ('kv_producer' if role == 'p' else 'kv_consumer')
    assert pd.kv_connector_extra_config['mooncake_protocol'] == 'rdma'
    assert sc.kv_role == ('kv_both' if role == 'p' else 'kv_consumer')
    assert sc.kv_load_failure_policy == outer.kv_load_failure_policy == ('recompute' if role == 'p' else 'fail')
    lookup_assign, = [n for n in ast.walk(ast.parse(inspect.getsource(scheduler.MooncakeStoreScheduler)))
                      if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Attribute)
                      and n.targets[0].attr == 'enable_lookup']
    assert lookup_assign.value.args[0].value == 'enable_lookup'
    assert lookup_assign.value.args[1].value is True
    assert extra.get('load_async') and extra.get('lookup_async')
    assert cfg.cache_config.enable_mamba_shared_prefix_checkpoint == (role == 'p')
    if role == 'p':
        assert extra.get('enable_lookup') is True and extra.get('store_intermediate_checkpoints') is True
        assert extra.get('max_gpu_save_blocks') == 96
    else:
        assert 'max_gpu_save_blocks' not in extra and 'store_intermediate_checkpoints' not in extra
    assert not torch.distributed.is_initialized()
    assert torch.cuda.max_memory_allocated() == 0, 'config probe allocated CUDA tensors'
    print('CONFIG_OK', opts[opts.index('--name') + 1], site, 'CUDA-tensor-peak=0',
          'graph='+cfg.compilation_config.cudagraph_mode.name,
          'cache_prefix='+extra['cache_prefix'], 'lookup='+str(extra.get('enable_lookup', True)),
          'max_model_len='+str(cfg.model_config.max_model_len), flush=True)

