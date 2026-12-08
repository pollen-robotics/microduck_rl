"""mdp.py Patch 9: replay mjwarp ``set_const`` / ``set_const_0`` from a CUDA graph.

Mass / CoM / armature DR makes the EventManager call
``Simulation.recompute_constants`` on every step where any env resets (at 4096
envs: nearly every step). mjwarp's ``set_const`` is not graph captured: it is a
few hundred kernel launches from Python (a ``solve_m`` per DoF), ~9 % of the
training process's CPU time. Recording it once and replaying the graph removes
that CPU cost; the kernels and their inputs are the same.

The one piece that cannot be captured is ``set_const_fixed``'s host readback of
``body_gravcomp`` (to count ``m.ngravcomp``; mujoco_warp has a TODO for it). It
is skipped in the graph, which is exact as long as ``body_gravcomp`` is not
randomized (then ``ngravcomp`` keeps its compile-time value). If it is in the
sim's expanded (randomizable) fields, ``set_const`` stays eager.

Results: per-world outputs agree with eager to float32 atomic-ordering noise
(~1e-7 relative), as eager agrees with itself. Unbatched outputs
(``actuator_acc0``, ``stat.meaninertia``: one slot, written by all 4096 worlds)
are a last-writer race in mujoco_warp itself, eager or graph alike.

Graphs are captured lazily on first use and dropped whenever mjlab recaptures
its own graphs (``create_graph``, e.g. after ``expand_model_fields`` reallocates
model arrays). Source-hash guarded; ``MICRODUCK_SETCONST_GRAPH=0`` disables.
"""

from __future__ import annotations

import hashlib
import inspect

ENV_VAR = "MICRODUCK_SETCONST_GRAPH"
_ATTR = "_microduck_const_graphs"

# sha256[:12] of the sources this patch mirrors (mujoco_warp 3.8.1, mjlab 1.3.0).
_EXPECTED = {
    "mujoco_warp.set_const": "276d48fe8ae8",
    "mujoco_warp.set_const_fixed": "b66c6c36f88f",
    "Simulation.recompute_constants": "ebb3e7c72530",
}


def _src_hash(fn) -> str:
    return hashlib.sha256(inspect.getsource(fn).encode()).hexdigest()[:12]


def _sources():
    from mjlab.sim.sim import Simulation
    from mujoco_warp._src import io as mio

    return {
        "mujoco_warp.set_const": mio.set_const,
        "mujoco_warp.set_const_fixed": mio.set_const_fixed,
        "Simulation.recompute_constants": Simulation.recompute_constants,
    }


def set_const_graphable(m, d) -> None:
    """mjwarp.set_const without the ngravcomp host count (see module doc)."""
    import warp as wp
    from mujoco_warp._src import io as mio

    wp.launch(mio._init_subtreemass, dim=(d.nworld, m.nbody), inputs=[m.body_mass], outputs=[m.body_subtreemass])
    for i in reversed(range(len(m.body_tree))):
        body_tree = m.body_tree[i]
        wp.launch(
            mio._accumulate_subtreemass,
            dim=(d.nworld, body_tree.size),
            inputs=[m.body_parentid, m.body_subtreemass, body_tree],
        )
    mio.set_const_0(m, d)


def apply() -> str | None:
    """Install the patch. Returns a reason string if skipped, else None."""
    import warp as wp
    from mjlab.sim import sim as sim_mod
    from mujoco_warp._src import io as mio

    Simulation = sim_mod.Simulation
    if getattr(Simulation.recompute_constants, "__module__", None) == __name__:
        return None  # already applied
    changed = [k for k, fn in _sources().items() if _src_hash(fn) != _EXPECTED[k]]
    if changed:
        return "source changed: " + ", ".join(changed)

    orig_recompute = Simulation.recompute_constants
    orig_create_graph = Simulation.create_graph
    graph_fns = {"set_const": set_const_graphable, "set_const_0": mio.set_const_0}

    def recompute_constants(self, level) -> None:
        fn = graph_fns.get(level.name)
        if (
            fn is None
            or not self.use_cuda_graph
            or (level.name == "set_const" and "body_gravcomp" in self._expanded_fields)
        ):
            return orig_recompute(self, level)
        graphs = self.__dict__.setdefault(_ATTR, {})
        graph = graphs.get(level.name)
        with wp.ScopedDevice(self.wp_device):
            if graph is None:
                with sim_mod._suspend_gc():
                    with wp.ScopedCapture() as capture:
                        fn(self._wp_model, self._wp_data)
                graph = graphs[level.name] = capture.graph
            wp.capture_launch(graph)

    def create_graph(self) -> None:
        self.__dict__.pop(_ATTR, None)  # captured against the old arrays
        orig_create_graph(self)

    recompute_constants.__module__ = create_graph.__module__ = __name__
    Simulation.recompute_constants = recompute_constants
    Simulation.create_graph = create_graph
    return None
