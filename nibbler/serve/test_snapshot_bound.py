"""Regression: many short requests must not retain one recurrent snapshot per request.
Pure policy tests and a real MLX toy model; no full model required.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / 'mtp'))
from spec_engine import retained_snapshots
snaps=[]
for p in range(2048, 4000):
    snaps = retained_snapshots(snaps + [{'pos':p}],2048)
    assert len(snaps)<=7, len(snaps)
assert snaps[-1]['pos']==3999
assert snaps[0]['pos']==2048
assert [s['pos'] for s in snaps[-3:]]==[3997,3998,3999]
print('PASS 1,952 short steps stay within 7 recurrent snapshots')
# Keep three exact points needed for the immediately preceding generation prompt, prompt-end and reply-end.
snaps = retained_snapshots([{'pos':p} for p in [2048,2051,2500,2600,2602,2700]],2048)
assert {2600,2602,2700}.issubset({s['pos'] for s in snaps})
print('PASS latest generation/prompt/reply positions are retained')
