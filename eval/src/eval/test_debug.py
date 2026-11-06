
import sys
from pathlib import Path
_repo_root = Path(__file__).resolve().parent.parent.parent.parent
_paths_to_add = [
    str(_repo_root / 'eval' / 'src'),
    str(_repo_root / 'backend' / 'packages' / 'config' / 'src'),
    str(_repo_root / 'backend' / 'services' / 'storage' / 'src'),
    str(_repo_root / 'backend' / 'services' / 'llm' / 'src'),
    str(_repo_root / 'backend' / 'services' / 'retrieval' / 'src'),
    str(_repo_root / 'backend' / 'services' / 'memory' / 'src'),
]
for p in _paths_to_add:
    if p not in sys.path:
        sys.path.insert(0, p)

print('sys.path is:')
for i, x in enumerate(sys.path[:10]):
    print(i, x)
print('config in sys.modules:', 'config' in sys.modules)
if 'config' in sys.modules:
    print('config is:', sys.modules['config'])
from config.settings import Settings
