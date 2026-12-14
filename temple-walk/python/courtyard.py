"""The traced floor plan. All coordinates are in sketch units, with north at the top."""

from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass

# Grid lines from the sketch. For example, cell (0, 0) begins at (65, 299).
X = [65, 170, 257, 354, 455, 568, 652, 726, 811, 890, 967, 1064, 1152, 1254, 1343, 1438]
Y = [299, 393, 491, 581, 671, 767, 886, 975, 1047, 1140, 1239, 1328, 1428, 1541]
TEMPLE = (652, 886)
STATUE_COUNT = 108
DIRECTIONS = {"north": (0, -1), "east": (1, 0), "south": (0, 1), "west": (-1, 0)}

# Each key is one black row from the drawing, as grid indices (col, row, end_col, end_row).
# Its list gives the selected x positions along a horizontal row, or y along a vertical
# row, in sketch units. Interior rows carry a statue on both faces at each position.
BANK_POSITIONS = {
    (1, 0, 1, 7): [412.75, 634.75, 866.1],
    (2, 1, 14, 1): [374.125, 588.6666666666666, 792.875, 1025.125, 1233.75],
    (14, 1, 14, 12): [527.25, 786.9, 1028.3333333333333, 1292.125],
    (0, 12, 14, 12): [188.375, 394.375, 588.6666666666666, 790.1666666666666, 1025.125, 1233.75],
    (0, 8, 0, 12): [1159.875, 1348.0],
    (1, 2, 3, 2): [276.625],
    (4, 1, 4, 5): [562.25],
    (5, 2, 13, 2): [689.0, 909.5, 1133.5],
    (13, 2, 13, 4): [562.25],
    (11, 2, 11, 4): [562.25],
    (2, 3, 10, 3): [374.125, 610.0, 850.5],
    (1, 4, 3, 4): [276.625],
    (3, 4, 3, 6): [786.9],
    (6, 4, 11, 4): [760.375, 947.5],
    (6, 4, 6, 9): [784.8, 1028.3333333333333],
    (7, 5, 14, 5): [830.8333333333334, 1025.125, 1233.75],
    (12, 3, 12, 8): [690.5, 921.875],
    (3, 6, 11, 6): [474.3, 710.5, 947.5],
    (11, 6, 11, 9): [1011.0],
    (11, 9, 13, 9): [1172.25],
    (13, 6, 13, 11): [993.6666666666666, 1219.125],
    (0, 8, 5, 8): [188.375, 434.875],
    (2, 5, 2, 10): [866.1, 1120.875],
    (3, 9, 6, 9): [511.5],
    (3, 9, 3, 11): [1219.125],
    (1, 9, 1, 11): [1219.125],
    (1, 11, 8, 11): [276.625, 492.9, 707.0],
    (4, 10, 12, 10): [588.6666666666666, 790.1666666666666, 1044.375],
    (10, 8, 10, 12): [1159.875, 1348.0],
    (11, 11, 13, 11): [1172.25],
}
ROWS = list(BANK_POSITIONS)
# Standing in the outer passage, which way do you reach toward this black row?
PERIMETER = {(2, 1, 14, 1): "south", (14, 1, 14, 12): "west", (0, 12, 14, 12): "north"}


@dataclass(frozen=True)
class Statue:
    number: int
    position: tuple       # Where the statue is drawn.
    stand_at: tuple       # Where the walker's body is when the hand reaches it.
    side: str             # Direction from the walker to the statue.


def center(col, row):
    return ((X[col] + X[col + 1]) / 2, (Y[row] + Y[row + 1]) / 2)


ENTRY = (X[0], center(0, 7)[1])
FIRST_TURN = center(1, 6)  # Follow the green entry arrow around the tip of the row.
EXIT = (X[0], center(0, 12)[1])


def build_courtyard(facing="outer"):
    """Return a dictionary of walkable connections and a list of statues."""
    barriers = {}
    for run in ROWS:
        col, row, end_col, end_row = run
        if row == end_row:
            for c in range(col, end_col):
                barriers["horizontal", c, row] = run
        else:
            for r in range(row, end_row):
                barriers["vertical", col, r] = run

    graph = defaultdict(list)
    statues = place_statues(facing)
    # A closed end only needs a walking spur if a hand can reach a statue there.
    needed_spurs = set()
    for statue in statues:
        sx, sy = statue.stand_at
        col, row = bisect_right(X, sx) - 1, bisect_right(Y, sy) - 1
        cx, cy = center(col, row)
        if statue.side in ("north", "south"):
            if sx <= cx:
                needed_spurs.add((col, row, "west"))
            if sx >= cx:
                needed_spurs.add((col, row, "east"))
        else:
            if sy <= cy:
                needed_spurs.add((col, row, "north"))
            if sy >= cy:
                needed_spurs.add((col, row, "south"))
    for row in range(len(Y) - 1):
        for col in range(len(X) - 1):
            if col == 0 and row < 7:  # Outside the courtyard above the entry.
                continue
            x, y = center(col, row)
            borders = {
                "north": ("horizontal", col, row), "south": ("horizontal", col, row + 1),
                "west": ("vertical", col, row), "east": ("vertical", col + 1, row),
            }
            for side, (dx, dy) in DIRECTIONS.items():
                border = borders[side]
                wall = barriers.get(border)
                next_col, next_row = col + dx, row + dy
                inside = 0 <= next_col < len(X) - 1 and 0 <= next_row < len(Y) - 1
                if next_col == 0 and next_row < 7:
                    inside = False
                gate = col == 0 and row in (7, 12) and side == "west"
                half_width = (X[col + 1] - X[col]) / 2 if dx else (Y[row + 1] - Y[row]) / 2
                # Open cells share the very same midpoint. At a wall, stop 10
                # units short. The two sides of a wall can never become connected.
                open_passage = gate or (inside and wall is None)
                if not open_passage and (col, row, side) not in needed_spurs:
                    continue
                reach = half_width if open_passage else half_width - 10
                end = (x + dx * reach, y + dy * reach)
                graph[x, y].append(end)
                graph[end].append((x, y))

    return graph, statues


def place_statues(facing="outer"):
    """Place the 108 marked statues. Switching the perimeter reflects only that bank."""
    if facing not in ("inner", "outer"):
        raise ValueError("Choose inner or outer for the perimeter.")
    opposite = {"north": "south", "south": "north", "east": "west", "west": "east"}
    statues = []
    for run, positions in BANK_POSITIONS.items():
        col, row, end_col, end_row = run
        horizontal = row == end_row
        if run in PERIMETER:
            side = PERIMETER[run]
            sides = [side if facing == "outer" else opposite[side]]
        elif run in ((1, 0, 1, 7), (0, 8, 0, 12)):
            sides = ["west"]  # The two left flanks have one accessible face.
        else:
            sides = ["north", "south"] if horizontal else ["east", "west"]

        for side in sides:
            dx, dy = DIRECTIONS[side]
            for along in positions:
                wall_x, wall_y = (along, Y[row]) if horizontal else (X[col], along)
                x, y = wall_x - 6 * dx, wall_y - 6 * dy
                cell_col, cell_row = bisect_right(X, x) - 1, bisect_right(Y, y) - 1
                cx, cy = center(cell_col, cell_row)
                stand_at = (x, cy) if horizontal else (cx, y)
                statues.append(Statue(len(statues) + 1, (x, y), stand_at, side))
    if len(statues) != STATUE_COUNT:
        raise ValueError(f"The marked rows must contain exactly {STATUE_COUNT} statues.")
    return statues
