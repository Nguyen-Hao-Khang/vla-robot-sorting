"""Return the open simulated gripper to the recorded camera-clear starting pose."""
from dataclasses import replace
from time import monotonic, sleep

import numpy as np

import native


def return_to_view_pose(session, te, tk, de, plan, home):
    twin = session.twin
    state = te.measured_joint_state(twin.task.robot)
    if (state is None or home is None or not np.isfinite(state).all()
            or not np.isfinite(home).all() or state[6] < .90):
        raise ValueError('Cannot reacquire with an unknown or closed gripper')
    controller = native.PoseController(te, tk, de, state, twin.table_top)
    initial = np.asarray(state[:6], dtype=float)
    here, _, *_ = tk.fk(initial)
    there, home_rotation, *_ = tk.fk(np.asarray(home[:6], dtype=float))
    if there[2] < twin.table_top + .075:
        raise ValueError('The recorded camera-clear pose is below the transit envelope')
    raised = controller.cartesian(initial, *controller.transit_pose(here))
    park = controller.cartesian(raised[-1], there, home_rotation)
    controller.movement('reacquire-raise', raised, 1.)
    controller.movement('reacquire-park', park, 1.)
    horizon = int(te.TIME_LIMIT_S * native.FPS)
    controller.preflight(controller.stages, state, horizon-5)
    actions = iter([action.tolist() for stage in controller.stages for action in stage.actions])
    execution = replace(plan, command=replace(plan.command, targets=(), destination=twin.level.containers[0].name))

    last_dispatch = None

    def act(_state, _images):
        nonlocal last_dispatch
        session.render()
        if session.display and session.playback_speed and last_dispatch is not None:
            deadline = last_dispatch + 1. / (native.FPS * session.playback_speed)
            while monotonic() < deadline and not session.display.stop:
                sleep(min(.01, max(0., deadline - monotonic())))
                session.render()
        if session.display and session.display.stop:
            session.abort = True
            return None
        last_dispatch = monotonic()
        return next(actions, None)

    result = te.run_actions(twin, execution, act, native.FPS, native.SIZE, horizon,
                            safety_on=True, with_images=False, fixed_rate=True)
    measured = te.measured_joint_state(twin.task.robot)
    if (not session.abort and not result['execution_error']
            and (measured is None or np.max(np.abs(np.asarray(measured[:6])-home[:6])) > .055)):
        result['execution_error'] = 'Camera-clear pose tracking error'
    return result
