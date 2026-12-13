"""Tkinter draws the model. The two searches and all touch decisions live in walk.py."""

from tkinter import BOTH, BOTTOM, LEFT, X as FILL_X, Button, Canvas, Frame, Label, Tk

from courtyard import EXIT, ROWS, TEMPLE, X, Y

PAPER = "#fffaf0"
ROW = "#484640"
UNTOUCHED = "#cfcbc1"
TOUCHED = "#b16a19"
WALKER = "#16665a"


def animate(entry, statues, stops):
    window = Tk()
    window.title("Ashtottara Sahasra Lingam · Python walk")
    controls = Frame(window, padx=6, pady=5)
    controls.pack(side=BOTTOM, fill=FILL_X)
    status = Label(window, text="At the entry", anchor="w")
    status.pack(side=BOTTOM, fill=FILL_X, padx=10)
    width = min(820, window.winfo_screenwidth() - 70)
    height = min(680, window.winfo_screenheight() - 160)
    canvas = Canvas(window, width=width, height=height, bg=PAPER, highlightthickness=0)
    canvas.pack(fill=BOTH, expand=True)
    scale = min(width / 1540, height / 1340)

    def screen(point):
        x, y = point
        return (width / 2 + (x - 720) * scale, height / 2 + (y - 920) * scale)

    def dot(point, radius, color, **options):
        x, y = screen(point)
        return canvas.create_oval(x-radius, y-radius, x+radius, y+radius, fill=color, **options)

    def line(a, b, color, width=2, **options):
        return canvas.create_line(*screen(a), *screen(b), fill=color, width=width, **options)

    outer_wall = [(82, 299), (1438, 299), (1438, 1541), (60, 1541)]
    for a, b in zip(outer_wall, outer_wall[1:]):
        line(a, b, "#aa4937", 3)
    for c, r, end_c, end_r in ROWS:
        line((X[c], Y[r]), (X[end_c], Y[end_r]), ROW)

    marks = {}
    for statue in statues:
        marks[statue.number] = dot(statue.position, max(1.3, 4 * scale), UNTOUCHED, outline=ROW)
    dot(TEMPLE, 8, "#debd70", outline=ROW)
    for point, name in [(entry, "Entry"), (EXIT, "Exit"), (TEMPLE, "Temple")]:
        x, y = screen(point)
        canvas.create_text(x-4, y-10, text=name, anchor="se", fill=ROW)
    walker = dot(entry, 4, WALKER, outline="white")
    index = 0
    previous = entry
    totals = {"left": 0, "right": 0}
    timer = None

    def advance():
        nonlocal index, previous
        stop = stops[index]
        canvas.delete("hands")
        trail = line(previous, stop.position, "#80afa1", 1, tags="trail")
        canvas.tag_lower(trail)
        for hand, statue in stop.hands:
            line(stop.position, statue.position, WALKER, tags="hands")
        for hand, statue in stop.new_touches:
            totals[hand] += 1
            canvas.itemconfigure(marks[statue.number], fill=TOUCHED, outline=TOUCHED)
        x, y = screen(stop.position)
        canvas.coords(walker, x-4, y-4, x+4, y+4)
        canvas.tag_raise(walker)
        previous = stop.position
        index += 1
        location = "At the exit" if index == len(stops) else "In the courtyard"
        count = sum(totals.values())
        status.configure(text=f"{location}    {count:,} / {len(statues):,} touched"
                              f"    Left {totals['left']}    Right {totals['right']}")
        if index == len(stops):
            play.configure(text="Finished", state="disabled")
            step.configure(state="disabled")

    def pause():
        nonlocal timer
        if timer is not None:
            window.after_cancel(timer)
            timer = None
        play.configure(text="Play")

    def tick():
        nonlocal timer
        timer = None
        advance()
        if index < len(stops):
            timer = window.after(45, tick)

    def toggle():
        if timer is None:
            play.configure(text="Pause")
            tick()
        else:
            pause()

    def next_touch():
        pause()
        while index < len(stops):
            stop = stops[index]
            advance()
            if stop.new_touches:
                break

    def restart():
        nonlocal index, previous
        pause()
        index = 0
        previous = entry
        totals.update(left=0, right=0)
        canvas.delete("hands", "trail")
        for mark in marks.values():
            canvas.itemconfigure(mark, fill=UNTOUCHED, outline=ROW)
        x, y = screen(entry)
        canvas.coords(walker, x-4, y-4, x+4, y+4)
        play.configure(state="normal")
        step.configure(state="normal")
        status.configure(text="At the entry    0 touched")

    play = Button(controls, text="Play", command=toggle)
    step = Button(controls, text="Next new touch", command=next_touch)
    for button in [play, step, Button(controls, text="Restart", command=restart)]:
        button.pack(side=LEFT, padx=3)
    window.mainloop()
