"""Merge the five 12_0.8_8192 shards: twelve signal categories, 5040 rows each."""
from importlib import import_module
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))
def configured_merger():
    module=import_module('build_data.5_merge_qwen3_8b_adaptive_multi_signal_steps')
    module.SHARDS=tuple(('Qwen3-8B',f'shard{i}_total40',1008) for i in range(5))
    module.MODEL_RANGES={'Qwen3-8B':'1-5040'}
    module.DEFAULT_ROOT=ROOT/'data/train/deepscaler_phases_12_0.8_8192_multi_signal'
    return module
if __name__=='__main__':
    sys.exit(configured_merger().main())
