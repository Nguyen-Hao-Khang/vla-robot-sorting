"""Pre-motion candidate planning for group manipulation."""
import numpy as np


def plan_candidate(te, tk, de, twin, prediction):
    """Return a complete tested controller without dispatching any motion."""
    import native

    state = te.measured_joint_state(twin.task.robot)
    if state is None or not np.isfinite(state).all():
        raise ValueError('Cannot plan a group pick without measured joint feedback')
    alternatives = [native.pose_values(pose) for pose in prediction.get('pick_fallbacks', ())]
    controller, place_error, index = native.pick_plan(
        te, tk, de, state, twin.table_top, prediction['pick'], prediction['place'], alternatives)
    if place_error is not None:
        raise ValueError(place_error)
    return controller, None, index
