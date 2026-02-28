# dsl.py

from arcengine import GameAction


# ---------- PRIMITIVE ACTIONS ----------

def move_up(steps=1):
    return [GameAction.ACTION1] * steps

def move_down(steps=1):
    return [GameAction.ACTION2] * steps

def move_left(steps=1):
    return [GameAction.ACTION3] * steps

def move_right(steps=1):
    return [GameAction.ACTION4] * steps

def interact(steps=1):
    return [GameAction.ACTION5] * steps

def wait(steps=1):
    return [GameAction.ACTION6] * steps


# ---------- SYMBOLIC COMPOSITIONS ----------

def move_to_position(current_pos, target_pos):
    """
    Returns sequence of actions to reach target
    """

    actions = []

    cr, cc = current_pos
    tr, tc = target_pos

    dr = tr - cr
    dc = tc - cc

    if dr > 0:
        actions += move_down(dr)
    elif dr < 0:
        actions += move_up(-dr)

    if dc > 0:
        actions += move_right(dc)
    elif dc < 0:
        actions += move_left(-dc)

    return actions


def move_to_object(agent_pos, obj):
    """
    Move to object centroid
    """

    centroid = obj["centroid"]

    target = (
        int(round(centroid[0])),
        int(round(centroid[1]))
    )

    return move_to_position(agent_pos, target)


# ---------- ACTION MAP FOR DQN ----------

ACTION_MAP = {

    0: move_up,
    1: move_down,
    2: move_left,
    3: move_right,
    4: interact,
    5: wait,

}


N_ACTIONS = len(ACTION_MAP)


# ---------- HELPER ----------

def execute_action_index(env, action_idx):

    action_fn = ACTION_MAP[action_idx]

    actions = action_fn()

    result = None

    for act in actions:
        result = env.step(act)

    return result