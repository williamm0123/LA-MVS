"""scripts/ablation_mv/submit_all.sh runs on the umhpc login node without Python, so it carries its own
copy of the preset table; it must match ablation_mv.py.

    pytest tests/test_ablation_mv_table.py -q      (or: python3 tests/test_ablation_mv_table.py)
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def _shell_table():
    text = (REPO / "scripts" / "ablation_mv" / "submit_all.sh").read_text(encoding="utf-8")
    order = re.search(r'^ORDER="([^"]+)"', text, re.M)[1].split()
    tier_block = re.search(r"declare -A TIER=\((.*?)\n\)", text, re.S)[1]
    tier = {k: int(v) for k, v in re.findall(r"\[(\w+)\]=(\d+)", tier_block)}
    ep_block = re.search(r"declare -A TIER_EPOCHS=\(([^)]*)\)", text)[1]
    epochs = {int(k): int(v) for k, v in re.findall(r"\[(\d+)\]=(\d+)", ep_block)}
    return order, tier, epochs


def test_submit_all_table_matches_ablation_mv():
    import ablation_mv
    order, tier, epochs = _shell_table()
    exps = ablation_mv.EXPERIMENTS
    assert order == [k for k in exps if k != "FULL"]
    assert tier == {k: v[0] for k, v in exps.items()}
    assert epochs == ablation_mv.TIER_EPOCHS


if __name__ == "__main__":
    test_submit_all_table_matches_ablation_mv()
    print("ok")
