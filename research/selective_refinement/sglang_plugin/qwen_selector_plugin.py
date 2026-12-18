from functools import wraps
import os
from weakref import WeakSet

from placement import has_qualified_placement


PROFILE = "b200-qwen9b-tp2-fixed-serving"
_registered = False


def register():
    global _registered
    if _registered:
        return
    if (
        os.environ.get("E294_SELECTOR_PROFILE") != PROFILE
        or os.environ.get("E294T_LP_FIXED") not in ("G16", "P5")
        or not has_qualified_placement(os.environ)
    ):
        raise RuntimeError("Expected an attested official fixed serving role")
    import e294lp as lp
    from selective_recovery import record as record_recovery

    engine = lp.K
    initialize, compile_k_first, pairing = (
        engine.bind_after_initialize,
        engine.rewrite_filter_order,
        lp.pairing_check,
    )
    target_samplers = WeakSet()

    @wraps(initialize)
    def bind_target(original, runner, *args, **kwargs):
        result = initialize(original, runner, *args, **kwargs)
        if not runner.is_draft_worker:
            target_samplers.add(runner.sampler)
            from qwen_law_device import record

            record(runner.sampler, engine)
        return result

    @wraps(compile_k_first)
    def compile_target_dispatch(original):
        k_first = compile_k_first(original)

        @wraps(original)
        def sample(sampler, *args, **kwargs):
            if sampler in target_samplers:
                return k_first(sampler, *args, **kwargs)
            return original(sampler, *args, **kwargs)

        return sample

    @wraps(pairing)
    def pairing_with_recovery(*args, **kwargs):
        receipt = pairing(*args, **kwargs)
        if receipt["ok"]:
            record_recovery(lp)
        return receipt

    engine.bind_after_initialize = bind_target
    engine.rewrite_filter_order = compile_target_dispatch
    lp.pairing_check = pairing_with_recovery
    from fixed_serving import install

    install(lp, os.environ)
    lp.register()
    _registered = True
