"""Planner / session lifecycle regressions, standard library only; no model, MLX or HTTP required.
Run: python3 nibbler/serve/test_planning_offline.py
The arithmetic and lifecycle methods are compiled from the production AST, not reimplemented here.
"""
import ast
import pathlib
import sys
import threading
import types
import unittest
from unittest.mock import patch

ROOT = pathlib.Path(__file__).resolve().parents[1]


def extract(path, assignments=(), functions=(), classes=None):
    nodes = []
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in assignments for t in node.targets):
            nodes.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name in functions:
            nodes.append(node)
        elif isinstance(node, ast.ClassDef) and node.name in (classes or {}):
            nodes.append(ast.ClassDef(name=node.name, bases=[], keywords=[], decorator_list=[],
                                     body=[m for m in node.body if isinstance(m, ast.FunctionDef)
                                           and m.name in classes[node.name]]))
    return compile(ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])), str(path), "exec")


ns = {}
exec(extract(ROOT / 'longctx/patch.py',
             {'W_GB', 'GDN_GB', 'PLAN_MARGIN_GB', 'NONKV_GB', 'WINDOW', 'LADDER', 'NATIVE'},
             {'kv_widths', 'prefill_transient_gb', 'plan_kv_gb', 'yarn_factor_for', 'plan_for_length'}), ns)
lp = types.SimpleNamespace(**{k: v for k, v in ns.items() if k != '__builtins__'})
# the reference machine's numbers (36 GB M5 Max: budget 24.92 GB, weights W_GB as measured there)
server = {'env': lambda k, d: d, 'LONG_POLICY': {}, 'NATIVE_MAX': 262144, 'default_budget_gb': lambda: 24.92}
exec(extract(ROOT / 'serve/nx2_server.py',
             {'LONG_BUDGET_GB', 'LONG_EXTRA_GB', 'LONG_EXTRA_CARRIED_GB', 'LONG_HEADROOM',
              'LONG_MODE_MAX', 'LONG_MODE_LADDER', 'LONG_EXACT'},
             classes={'NX2ModelProvider': {'long_plan', 'long_window'},
                      'NX2ResponseGenerator': {'position_reserve'}}), server)
Provider = server['NX2ModelProvider']


def provider():
    mp = Provider()
    mp.long = {'patch': lp, 'reserve_gb': 0.397213696}
    return mp


class PlanningTests(unittest.TestCase):
    def test_reply_caps_share_yarn_plan(self):
        mp = provider()
        for n in (229377, 230000, 240000, 250000, 253952, 262144, 300000):
            plans = [mp.long_plan(n, cap, True, position_reserve=32768) for cap in (1024, 8192, 32768)]
            self.assertEqual({(p['k_bits'], p['v_bits'], p['prefill_step'], p['yarn_factor']) for p in plans},
                             {(3, 3, 1024, 2)})

    def test_native_and_old_clients_keep_their_behavior(self):
        mp = provider()
        self.assertIsNone(mp.long_plan(240000, 32768, False, position_reserve=32768))
        self.assertIsNone(mp.long_plan(240000, 8192, True)['yarn_factor'])
        self.assertIsNone(mp.long_plan(120000, 32768, True, position_reserve=32768)['yarn_factor'])

    def test_horizon_is_not_reply_allocation(self):
        mp = provider()
        small = mp.long_plan(240000, 1024, True, position_reserve=32768)
        large = mp.long_plan(240000, 32768, True, position_reserve=32768)
        self.assertLess(small['capacity'], large['capacity'])
        self.assertEqual(server['LONG_HEADROOM'], 8192)
        self.assertLessEqual(small['headroom'], 8192)

    def test_every_admitted_plan_stays_within_budget(self):
        mp = provider()
        for n in range(0, 460000, 4096):
            for cap in (1024, 8192, 32768):
                for reserve in (0, 32768):
                    p = mp.long_plan(n, cap, True, position_reserve=reserve)
                    if p:
                        raw = lp.NONKV_GB[p['prefill_step']] + lp.plan_kv_gb(
                            p['capacity'], p['bits'], windowed=bool(p['yarn_factor']),
                            step=p['prefill_step'], prefill_tokens=n) + p['extra_gb']
                        self.assertLessEqual(raw, p['budget_gb'] + 1e-9)
                        self.assertGreaterEqual(p['capacity'], n + cap)
        self.assertEqual(mp.long_window(), 456766)

    def test_invalid_request_horizons_are_ignored(self):
        parse = server['NX2ResponseGenerator'].position_reserve
        for invalid in (True, -1, '32768', None, float('inf')):
            self.assertEqual(parse({'position_reserve': invalid}), 0)
        self.assertEqual(parse({'position_reserve': 32768}), 32768)


# Exercise actual SessionStore.take/take_carry ordering, replacing only disk I/O and prefix comparison.
store_ns = {'usable': lambda tokens, positions, body: max(positions) if tokens == body[:len(tokens)] else 0}
exec(extract(ROOT / 'serve/sessions.py', classes={'SessionStore': {'take', 'take_carry'}}), store_ns)


class StoreTests(unittest.TestCase):
    def store(self):
        s = store_ns['SessionStore']()
        s.lock = threading.Lock()
        s._expire_locked = lambda: None
        s.ram = [{'kind': 'short', 'session': {'tokens': [9], 'snaps': [{'pos': 1}], 'step': 1024}}]
        s.disk = [{'kind': 'long:3/3:y2', 'tokens': [1, 2], 'pos': [2], 'step': 1024, 'id': 'stored'}]
        events = []
        def evict():
            events.append('evict')
            s.ram.clear()
        def load(best):
            self.assertFalse(s.ram, 'other chats must be gone before the disk cache allocates')
            events.append('load')
            return {'restored': True}
        s.evict_all, s.load = evict, load
        s._delete = lambda *a, **kw: None
        return s, events

    def test_take_frees_other_chats_before_restore(self):
        s, events = self.store()
        result = s.take([1, 2, 3], 1024, kind='long:3/3:y2', evict_others=True)
        self.assertEqual(events, ['evict', 'load'])
        self.assertEqual(result[1], 2)

    def test_carry_frees_other_chats_before_restore(self):
        s, events = self.store()
        result = s.take_carry([1, 2, 3], 1024, lambda k: True, pos_ok=lambda p: True, evict_others=True)
        self.assertEqual(events, ['evict', 'load'])
        self.assertEqual(result[1], 2)

    def test_same_yarn_kind_is_reusable_after_reply_cap_change(self):
        mp = provider()
        plans = [mp.long_plan(240000, cap, True, position_reserve=32768) for cap in (32768, 8192)]
        kinds = [f"long:{p['k_bits']}/{p['v_bits']}:y{p['yarn_factor']}" for p in plans]
        self.assertEqual(kinds[0], kinds[1])
        s, _ = self.store()
        self.assertEqual(s.take([1, 2, 3], plans[1]['prefill_step'], kind=kinds[1], evict_others=True)[1], 2)


class Array:
    def __getitem__(self, index): return self
    def __setitem__(self, index, value): pass


class Paged:
    page, exact, exact_slack, cap = 64, 128, 64, 256
    def _ensure(self, need):
        self.cap = ((need + 63) // 64) * 64
        self.k, self.v = [Array() for _ in range(3)], [Array() for _ in range(3)]
        self.summ = Array()
    @property
    def state(self): return []


class RestoreTests(unittest.TestCase):
    def test_restore_consumes_arrays_per_layer(self):
        mx = types.SimpleNamespace(zeros=lambda *a: Array(), bfloat16='bfloat16', eval=lambda *a: None)
        codec_ns = {'mx': mx, 'NATIVE_MAX': 262144, 'LONG_REPLY_ALLOC': 8192, 'LONG_GROW': 16384, 'LONG_HEADROOM': 8192}
        exec(extract(ROOT / 'serve/nx2_server.py', classes={'LongCodec': {'restore'}}), codec_ns)
        codec = codec_ns['LongCodec']()
        paged, gdn = Paged(), [None, None]
        codec.mp = types.SimpleNamespace(long={'patch': types.SimpleNamespace(make_cache=lambda *a, **kw: [paged, gdn])}, model=None)
        class Consumable(dict):
            # Keeping the source dictionary while moving into later layers used to retain a second full cache.
            def pop(self, key, *default):
                if key == '1.conv':
                    self_test.assertFalse(any(k.startswith('0.') for k in self))
                return super().pop(key, *default)
        self_test = self
        arrays = Consumable({f'0.{part}': Array() for part in ['kq', 'ks', 'kb', 'vq', 'vs', 'vb', 'summ', 'sk', 'sv', 'xk', 'xv']})
        arrays.update({'1.conv': Array(), '1.S': Array(), 'h': Array()})
        meta = {'pos': [128], 'step': 1024, 'layers': [{'type': 'kv', 'cap': 100000, 'H': 2, 'D': 256, 'dtype': 'bfloat16', 'xbase': 64}, {'type': 'gdn'}], 'policy': {}, 'bits': 3, 'exact': 128}
        with patch.dict(sys.modules, {'paged_cache': types.SimpleNamespace(SparsePolicy=lambda **kw: kw)}):
            sess = codec.restore(arrays, meta, [1] * 128)
        self.assertFalse(arrays)
        self.assertEqual(sess['snaps'][0]['pos'], 128)
        self.assertEqual(paged.offset, 128)
        self.assertLess(paged.cap, 18000, 'unused future capacity from the disk snapshot must not be allocated')


if __name__ == '__main__':
    unittest.main(verbosity=2)
