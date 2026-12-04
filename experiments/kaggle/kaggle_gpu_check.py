"""Short GPU connectivity check; uses Kaggle's preinstalled PyTorch."""
import json
import platform
import subprocess
from pathlib import Path

import torch

assert torch.cuda.is_available(), 'Kaggle did not allocate a CUDA GPU.'
report = {
    'python': platform.python_version(),
    'torch': torch.__version__,
    'cuda': torch.version.cuda,
    'devices': [],
}
for index in range(torch.cuda.device_count()):
    device = torch.device(f'cuda:{index}')
    x = torch.ones((128, 128), device=device)
    assert (x @ x)[0, 0].item() == 128
    report['devices'].append({'index': index, 'name': torch.cuda.get_device_name(index)})
subprocess.run(['nvidia-smi'], check=True)
Path('/kaggle/working/gpu-check.json').write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
