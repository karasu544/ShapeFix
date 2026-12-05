import sys
from pathlib import Path

# 未安装为 editable 时也能直接跑测试
SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
