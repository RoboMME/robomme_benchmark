"""Plain-language copy shown to participants: task cards and action help.

The cards describe how a task works in general. They never describe a specific
episode, and they say nothing beyond the language goal and the public task overview.
"""

GUIDES = {
    'BinFill': dict(
        summary='Put the requested cubes into the bin, then press the button.',
        tips=['Count as you go: cubes in the bin are hard to see.', 'Press the button only when done.']),
    'PickXtimes': dict(
        summary='Pick up the named cube, place it on the target, repeat as asked, then press the button.',
        tips=['Count your repetitions. The look-back list shows every action.']),
    'SwingXtimes': dict(
        summary='Carry the cube over the right target, then the left one, as many times as asked. '
                'Then put it down and press the button.',
        tips=['Use “Move to the top of the target” and click a target.', 'Count your swings.']),
    'StopCube': dict(
        summary='A cube slides past a target. Press the button as it reaches the target for the named time.',
        tips=['First move above the button.', '“Remain static” waits for the next chance to act. Count the visits.',
              'Pressing is immediate.']),
    'VideoUnmask': dict(
        summary='The video shows cubes being covered. Lift the containers in the order asked.',
        tips=['Remember which container hides which color.', 'Put each container down before the next.']),
    'VideoUnmaskSwap': dict(
        summary='The video shows cubes being covered, then the containers move. Lift them in the order asked.',
        tips=['Follow the containers as they move.', 'Put each container down before the next.']),
    'ButtonUnmask': dict(
        summary='Press the button; the cubes get covered. Then lift the containers in the order asked.',
        tips=['Note each color before it is covered.', 'Put each container down before the next.']),
    'ButtonUnmaskSwap': dict(
        summary='Press both buttons; the cubes get covered and may move. Then lift the containers in the order asked.',
        tips=['Note each color, then follow the containers.', 'Put each container down before the next.']),
    'PickHighlight': dict(
        summary='Press the button; some cubes light up briefly. Pick up each one, put it back, then press the button.',
        tips=['The highlight is short. Replay it on the look-back timeline.', 'Put each cube down before the next.']),
    'VideoRepick': dict(
        summary='The video shows one object being picked up. Pick up and put down that object as many times as '
                'asked, then press the button.',
        tips=['Objects look alike and may move. Track the one from the video.']),
    'VideoPlaceButton': dict(
        summary='The video shows the cube placed on several targets and a button press. Place the cube on the '
                'target the goal describes.',
        tips=['Note when the button is pressed.', 'Targets may move afterwards.']),
    'VideoPlaceOrder': dict(
        summary='The video shows the cube placed on targets in turn. Place it on the one the goal names.',
        tips=['Count the placements.', 'Targets may move afterwards.']),
    'MoveCube': dict(
        summary='The video shows the cube moved to a target in one way. Do it the same way.',
        tips=['Spot the method: hook, poke, scoop, ball or cue.', 'Pick it and click the cube. One action does it all.']),
    'InsertPeg': dict(
        summary='The video shows a peg grabbed by one end and pushed into a box from one side. Copy the peg, end '
                'and side.',
        tips=['First grab the peg: click the end you want.', 'Then choose a side and click the box.']),
    'PatternLock': dict(
        summary='The video shows a pattern drawn on a grid of dots. Visit the same dots in the same order.',
        tips=['Use “Move to the grid node” and click each dot.', 'Keep going: waiting or going home breaks the pattern.']),
    'RouteStick': dict(
        summary='The video shows a stick moved from target to target around a board. Repeat the same route.',
        tips=['Start with “Move to the starting target”.', 'Each step: pick the direction, click the next target.',
              'Avoid long pauses.']),
}

ACTION_HELP = {
    'pick': 'Grab an object. Click it.',
    'place': 'Put the held cube on a target. Click the target.',
    'press': 'Press a button. Click it.',
    'drop': 'Put the held object down.',
    'bin': 'Drop the held cube into the bin. Click the bin.',
    'swing': 'Carry the held cube over a target. Click the target.',
    'lift': 'Lift a container. Click it.',
    'prepare': 'Get ready above the button. Click the button.',
    'stop': 'Press the button now. Click it.',
    'node': 'Draw to a grid dot. Click the dot.',
    'start': 'Go to the first target. Click it.',
    'clockwise': 'Go clockwise to a target. Click it.',
    'counterclockwise': 'Go counterclockwise to a target. Click it.',
    'grasp_end': 'Grab a peg by one end. Click that end.',
    'insert_left': 'Insert the held peg from the left. Click the box.',
    'insert_right': 'Insert the held peg from the right. Click the box.',
    'wait': 'Hold still while the scene moves.',
    'home': 'Return the arm to its start pose for a clearer view.',
}
for _method in ('hook', 'poke', 'scoop', 'ball', 'cue'):
    ACTION_HELP[_method] = f'Move the cube with the {_method} method. Click the cube.'
STOPCUBE_WAIT_HELP = 'Hold still until the next chance to act.'


def display_label(text):
    return text[:1].upper() + text[1:]


def action_menu(task, menus, no_point):
    """Menu entries in task order, with help text and whether a camera click is needed."""
    return [dict(key=key, label=display_label(label), needs_click=key not in no_point,
                 help=STOPCUBE_WAIT_HELP if (task, key) == ('StopCube', 'wait') else ACTION_HELP.get(key, ''))
            for key, label in menus[task].items()]


def task_card(task, menus, no_point):
    guide = GUIDES[task]
    return dict(task=task, title=task, summary=guide['summary'], tips=list(guide['tips']),
                actions=action_menu(task, menus, no_point))
