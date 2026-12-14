"""A lesson in covering a maze (Python 3.10+). Run these from this directory:

    python3 walk.py --example   # Three statues, with each hand contact printed.
    python3 walk.py             # Animate the whole courtyard with Tkinter.
    python3 walk.py --check     # Verify coverage in the terminal.

Read shortest_path(), then coverage_walk(), then stops_on_walk().
The floor-plan coordinates live in courtyard.py and the drawing code in viewer.py.
"""
import argparse
from collections import deque
from dataclasses import dataclass
from itertools import pairwise

from courtyard import ENTRY, EXIT, FIRST_TURN, STATUE_COUNT, Statue, build_courtyard


def shortest_path(graph, start, goal):
    """Breadth-first search (BFS). Find a route with the fewest graph edges."""
    queue = deque([start])
    parent = {start: None}
    while queue:
        here = queue.popleft()  # The oldest waiting junction gets its turn first.
        if here == goal:
            break
        for neighbor in graph[here]:
            if neighbor not in parent:
                parent[neighbor] = here
                queue.append(neighbor)

    if goal not in parent:
        raise ValueError("The destination is unreachable.")
    path = [goal]
    while path[-1] != start:
        path.append(parent[path[-1]])
    return list(reversed(path))


def coverage_walk(graph, entry, first_turn, exit_gate):
    """Follow the entry arrow, explore the side passages, then finish at the exit."""
    walk = shortest_path(graph, entry, first_turn)
    main_path = shortest_path(graph, first_turn, exit_gate)

    # Reserve the main path for the journey to the exit. A frozenset treats
    # {A, B} and {B, A} as the same passage, even when we turn around.
    used = {frozenset((a, b)) for a, b in pairwise(main_path)}
    if len(walk) > 1:
        used.add(frozenset((walk[0], walk[1])))  # Already through the entry gate.

    def explore(here):
        """Depth-first search (DFS). Finish each side trip and come back here."""
        for neighbor in graph[here]:
            passage = frozenset((here, neighbor))
            if passage in used:
                continue
            used.add(passage)
            walk.append(neighbor)  # Go out.
            explore(neighbor)      # Explore everything beyond it.
            walk.append(here)      # Walk back to this junction.

    for here, next_junction in pairwise(main_path):
        explore(here)
        walk.append(next_junction)
    return walk


# Screen y grows downward. When facing east, north is on the left.
# Turning around swaps which hand reaches the same row.
HANDS = {
    "east": {"north": "left", "south": "right"},
    "west": {"south": "left", "north": "right"},
    "north": {"west": "left", "east": "right"},
    "south": {"east": "left", "west": "right"},
}


@dataclass
class Stop:
    position: tuple
    hands: list           # All (hand, statue) contacts here, including revisits.
    new_touches: list     # Only the first contact with each statue counts.


def stops_on_walk(walk, statues):
    """Visit statues in the order the walker passes them; yield once per position."""
    touched = set()
    for start, end in pairwise(walk):
        x, y = start
        end_x, end_y = end
        if x == end_x:
            heading = "south" if end_y > y else "north"
        else:
            heading = "east" if end_x > x else "west"

        by_position = {}
        for statue in statues:
            hand = HANDS[heading].get(statue.side)
            sx, sy = statue.stand_at
            on_segment = min(x, end_x) <= sx <= max(x, end_x) and min(y, end_y) <= sy <= max(y, end_y)
            if hand and on_segment:
                # Opposite statues share a standing position. Both hands act together.
                by_position.setdefault(statue.stand_at, []).append((hand, statue))

        def distance_from_start(point):
            return abs(point[0] - x) + abs(point[1] - y)

        for position in sorted(by_position, key=distance_from_start):
            hands = by_position[position]
            new_touches = []
            for hand, statue in hands:
                if statue.number not in touched:
                    touched.add(statue.number)
                    new_touches.append((hand, statue))
            yield Stop(position, hands, new_touches)
        yield Stop(end, [], [])  # Keep the turn even when there is no statue here.


def small_example():
    """Trace this T-junction. North is up, and each # marks one statue.

                           #3
        Entry ---- Junction ---- Exit
                      |
                 #2   |   #1
                  Side passage

    Going down the branch, which statue is on your left? What changes on the way back?
    """
    entry, junction, exit_gate = (0, 0), (4, 0), (8, 0)
    branch = (4, 4)
    graph = {entry: [junction], junction: [entry, exit_gate, branch],
             branch: [junction], exit_gate: [junction]}
    statues = [
        Statue(1, (5, 2), (4, 2), "east"),
        Statue(2, (3, 2), (4, 2), "west"),
        Statue(3, (6, -1), (6, 0), "north"),
    ]
    names = {entry: "Entry", junction: "Junction", branch: "Side passage", exit_gate: "Exit"}
    walk = coverage_walk(graph, entry, junction, exit_gate)
    total = 0
    print(" -> ".join(names[point] for point in walk))
    for stop in stops_on_walk(walk, statues):
        if stop.hands:
            total += len(stop.new_touches)
            description = ", ".join(f"{hand} hand on #{statue.number}" for hand, statue in stop.hands)
            print(f"At {stop.position}: {description}. New: {len(stop.new_touches)}. Total: {total}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--example", action="store_true", help="trace a three-statue example in the terminal")
    parser.add_argument("--check", action="store_true", help="check the full walk without opening a window")
    parser.add_argument("--perimeter", choices=["outer", "inner"], default="outer", help="side carrying the perimeter statues")
    args = parser.parse_args()
    if args.example:
        small_example()
        return

    graph, statues = build_courtyard(args.perimeter)
    walk = coverage_walk(graph, ENTRY, FIRST_TURN, EXIT)
    stops = list(stops_on_walk(walk, statues))
    if args.check:
        touched = set()
        for stop in stops:
            for hand, statue in stop.new_touches:
                if statue.number in touched:
                    raise ValueError(f"Counted statue {statue.number} twice.")
                touched.add(statue.number)
            if stop.position == EXIT and len(touched) != STATUE_COUNT:
                raise ValueError("Reached the exit with statues still untouched.")
        if walk[-1] != EXIT or EXIT in walk[:-1] or len(touched) != STATUE_COUNT:
            raise ValueError("Incomplete walk.")
        print(f"{args.perimeter.capitalize()} perimeter: touched {len(touched):,} unique Shivlingas and reached the exit.")
    else:
        from viewer import animate
        animate(ENTRY, statues, stops)


if __name__ == "__main__":
    main()
