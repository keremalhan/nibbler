"""Gated DeltaNet step with deferred commit, for speculative decoding without rollback copies.

A verify pass feeds [pending token, draft 1..k] through every delta-rule layer, but only the first a+1 of them are kept,
and `a` is known only after the logits. Instead of saving a 2 MB state per position (or re-running the layer), the
NEXT step's kernel starts from the state committed one step earlier and first replays the a+1 kept tokens of the
previous step (their q, k, v, g, beta are tiny and still alive in the graph), writes that as the new committed state,
then runs the current tokens. Per layer and step: one state read + one state write, as in plain decoding.

The arithmetic is mlx-lm's packed kernel (mlx_lm/models/gated_delta.py, `_make_gated_delta_packed_kernel`), copied
unchanged: replayed and current tokens go through the same instructions as a 1-token decode call, and the state stays
fp32 in registers, so outputs and states are bit-identical to decoding the same tokens one at a time.

  y, state_committed = gdn_step(q, k, v, g, beta, prev=(pq, pk, pv, pg, pbeta), nrep=int32[1], state=S_prev)
"""
import mlx.core as mx

_STEP = r"""
          float gt = static_cast<float>(G_[hv_idx]);
          float part[partials_per_lane];
          for (int pb = 0; pb < partials_per_lane; ++pb) {
            float acc = 0.0f;
            for (int i = 0; i < 4; ++i) {
              int e = pb * 4 + i;
              state[e] = state[e] * gt;
              acc += state[e] * static_cast<float>(K_[e]);
            }
            part[pb] = acc;
          }
          float kv_mem =
              ((part[0] + part[1]) + (part[2] + part[3])) +
              ((part[4] + part[5]) + (part[6] + part[7]));
          kv_mem += simd_shuffle_xor(kv_mem, 1);
          kv_mem += simd_shuffle_xor(kv_mem, 2);

          auto delta =
              (static_cast<float>(V_[dv_idx]) - kv_mem) *
              static_cast<float>(BETA_[hv_idx]);

          for (int pb = 0; pb < partials_per_lane; ++pb) {
            float acc = 0.0f;
            for (int i = 0; i < 4; ++i) {
              int e = pb * 4 + i;
              state[e] = state[e] + static_cast<float>(K_[e]) * delta;
              acc += state[e] * static_cast<float>(Q_[e]);
            }
            part[pb] = acc;
          }
"""

_SOURCE = r"""
        constexpr int lanes_per_row = 4;
        constexpr int rows_per_simdgroup = 32 / lanes_per_row;
        constexpr int values_per_lane = Dk / lanes_per_row;
        constexpr int partials_per_lane = values_per_lane / 4;

        auto n = thread_position_in_grid.z;
        auto b_idx = n / Hv;
        auto hv_idx = n % Hv;
        auto hk_idx = hv_idx / (Hv / Hk);

        auto lane = thread_index_in_simdgroup;
        auto row_in_simdgroup = lane / lanes_per_row;
        auto lane_in_row = lane & (lanes_per_row - 1);
        auto row_group = thread_position_in_grid.y;
        auto dv_idx = row_group * rows_per_simdgroup + row_in_simdgroup;

        auto i_state = state_in + (n * Dv + dv_idx) * Dk + lane_in_row * values_per_lane;
        auto o_state = state_out + (n * Dv + dv_idx) * Dk + lane_in_row * values_per_lane;

        float state[values_per_lane];
        for (int i = 0; i < values_per_lane; ++i) {
          state[i] = static_cast<float>(i_state[i]);
        }

        // ---- replay the kept tokens of the previous step (no output) ----
        {
          auto Q_ = pq + (b_idx * Tp * Hk + hk_idx) * Dk + lane_in_row * values_per_lane;
          auto K_ = pk + (b_idx * Tp * Hk + hk_idx) * Dk + lane_in_row * values_per_lane;
          auto V_ = pv + (b_idx * Tp * Hv + hv_idx) * Dv;
          auto G_ = pg + b_idx * Tp * Hv;
          auto BETA_ = pbeta + b_idx * Tp * Hv;
          const int nr = nrep[0];
          for (int t = 0; t < nr; ++t) {
""" + _STEP + r"""
            Q_ += Hk * Dk;
            K_ += Hk * Dk;
            V_ += Hv * Dv;
            G_ += Hv;
            BETA_ += Hv;
          }
        }
        for (int i = 0; i < values_per_lane; ++i) {
          o_state[i] = static_cast<StT>(state[i]);
        }

        // ---- current tokens (outputs) ----
        {
          auto Q_ = q + (b_idx * T * Hk + hk_idx) * Dk + lane_in_row * values_per_lane;
          auto K_ = k + (b_idx * T * Hk + hk_idx) * Dk + lane_in_row * values_per_lane;
          auto V_ = v + (b_idx * T * Hv + hv_idx) * Dv;
          auto G_ = g + b_idx * T * Hv;
          auto BETA_ = beta + b_idx * T * Hv;
          auto Y_ = y + (b_idx * T * Hv + hv_idx) * Dv;
          for (int t = 0; t < T; ++t) {
""" + _STEP + r"""
            float out =
                ((part[0] + part[1]) + (part[2] + part[3])) +
                ((part[4] + part[5]) + (part[6] + part[7]));
            out += simd_shuffle_xor(out, 1);
            out += simd_shuffle_xor(out, 2);
            if (lane_in_row == 0) {
              Y_[dv_idx] = static_cast<InT>(out);
            }
            Q_ += Hk * Dk;
            K_ += Hk * Dk;
            V_ += Hv * Dv;
            Y_ += Hv * Dv;
            G_ += Hv;
            BETA_ += Hv;
          }
        }
"""

_kernel = None


def _get():
    global _kernel
    if _kernel is None:
        _kernel = mx.fast.metal_kernel(
            name="nibbler_gdn_replay",
            input_names=["q", "k", "v", "g", "beta", "pq", "pk", "pv", "pg", "pbeta", "nrep", "state_in", "T", "Tp"],
            output_names=["y", "state_out"], source=_SOURCE)
    return _kernel


def gdn_step(q, k, v, g, beta, prev, nrep, state):
    """q, k [B,T,Hk,Dk]; v [B,T,Hv,Dv]; g, beta [B,T,Hv] (g fp32); prev = same 5 arrays of the previous step
    (any length Tp); nrep int32 [1] = tokens of prev to replay first; state fp32 [B,Hv,Dv,Dk] (committed before prev).
    Returns y [B,T,Hv,Dv] and the committed state after the replay."""
    B, T, Hk, Dk = k.shape
    Hv, Dv = v.shape[2:]
    pq, pk, pv, pg, pbeta = prev
    Tp = pk.shape[1]
    assert Dk == 128 and Dv % 8 == 0 and g.dtype == mx.float32 and state.dtype == mx.float32
    return _get()(
        inputs=[q, k, v, g, beta, pq, pk, pv, pg, pbeta, nrep, state, T, Tp],
        template=[("InT", q.dtype), ("StT", state.dtype), ("Dk", Dk), ("Dv", Dv), ("Hk", Hk), ("Hv", Hv)],
        grid=(32, Dv // 8, B * Hv), threadgroup=(32, 2, 1),
        output_shapes=[(B, T, Hv, Dv), state.shape], output_dtypes=[q.dtype, state.dtype])
