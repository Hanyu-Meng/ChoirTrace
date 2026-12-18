"""Run the portable synthetic fixtures without any archive or model."""
import os
from pathlib import Path
import sys

if not (__debug__ and sys.flags.isolated and sys.flags.dont_write_bytecode
        and os.environ.get('CUDA_VISIBLE_DEVICES') == ''):
    raise SystemExit('Run on CPU with CUDA_VISIBLE_DEVICES="" python -I -B')

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ct_v2 import code_digest, smoke, HERE, V1

if __name__ == '__main__':
    code_digest(HERE)
    code_digest(V1)
    print('CT_SCORE_V2_FIXTURES_OK', smoke())
