"""Physics-based dynamics simulation framework.

Three decoupled layers:

* ``systems``     -- physical models in a common state-vector form
* ``integrators`` -- numerical time-stepping (Euler, RK4)
* ``simulate``    -- generic runner that glues a system to an integrator
* ``plotting``    -- visualization helpers that consume result arrays only
"""
