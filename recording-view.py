import json
import tkinter as tk
from tkinter import filedialog
import numpy as np
from PIL import Image, ImageTk

CELL_SIZE = 8   # 64x64 * 8 = 512px window (perfect size)

import numpy as np

COLORS = np.array([
    [0, 0, 0],        # 0 black
    [0, 0, 255],      # 1 blue
    [255, 0, 0],      # 2 red
    [0, 255, 0],      # 3 green
    [255, 255, 0],    # 4 yellow
    [128, 128, 128],  # 5 gray
    [255, 0, 255],    # 6 magenta
    [255, 165, 0],    # 7 orange
    [0, 255, 255],    # 8 cyan
    [128, 0, 0],      # 9 dark red
    [0, 128, 0],      # 10 dark green
    [0, 0, 128],      # 11 dark blue
    [128, 128, 0],    # 12 olive
    [128, 0, 128],    # 13 purple
    [0, 128, 128],    # 14 teal
    [255, 255, 255],  # 15 white
], dtype=np.uint8)


class ARCReplayViewer:

    def __init__(self, root, jsonl_path):

        self.root = root
        self.frames = self.load_jsonl(jsonl_path)

        self.index = 0
        self.playing = False
        self.speed = 100

        self.setup_ui()
        self.render_frame()


    def load_jsonl(self, path):

        frames = []

        with open(path, "r") as f:
            for line in f:
                frames.append(json.loads(line))

        print(f"Loaded {len(frames)} frames")

        return frames


    def setup_ui(self):

        self.canvas = tk.Label(self.root)
        self.canvas.pack()

        controls = tk.Frame(self.root)
        controls.pack()

        tk.Button(controls, text="Prev", command=self.prev_frame).pack(side=tk.LEFT)
        tk.Button(controls, text="Play", command=self.play).pack(side=tk.LEFT)
        tk.Button(controls, text="Pause", command=self.pause).pack(side=tk.LEFT)
        tk.Button(controls, text="Next", command=self.next_frame).pack(side=tk.LEFT)

        tk.Label(controls, text="Speed(ms)").pack(side=tk.LEFT)

        self.speed_box = tk.Entry(controls, width=5)
        self.speed_box.insert(0,"100")
        self.speed_box.pack(side=tk.LEFT)

        tk.Button(controls, text="Set", command=self.set_speed).pack(side=tk.LEFT)

        self.info = tk.Label(self.root, font=("Arial",12))
        self.info.pack()

        self.reason = tk.Label(self.root, wraplength=600, justify="left")
        self.reason.pack()


    def grid_to_image(self, grid):

        grid = np.asarray(grid, dtype=np.uint8)

        if grid.ndim != 2:
            raise ValueError(f"Expected 2D grid, got shape {grid.shape}")

        rgb = COLORS[grid]

        img = Image.fromarray(rgb.astype(np.uint8), 'RGB')

        img = img.resize(
            (grid.shape[1]*CELL_SIZE, grid.shape[0]*CELL_SIZE),
            resample=Image.NEAREST
        )

        return ImageTk.PhotoImage(img)


    def render_frame(self):

        frame = self.frames[self.index]["data"]

        grid = np.array(frame["frame"], dtype=np.uint8)

        # Normalize shape to (64,64)
        if grid.ndim == 3:

            if grid.shape[0] == 1:
                grid = grid[0]

            elif grid.shape[2] == 1:
                grid = grid[:,:,0]

            elif grid.shape[0] == 3:  # if RGB mistakenly stored
                grid = grid[0]

        elif grid.ndim == 4:
            grid = grid[0][0]

        print("Grid shape:", grid.shape)
        self.photo = self.grid_to_image(grid)

        self.canvas.config(image=self.photo)

        score = frame.get("score")
        action = frame.get("action_input",{}).get("id")
        state = frame.get("state")

        reasoning = frame.get("action_input",{}).get("reasoning","")

        self.info.config(
            text=f"Frame {self.index+1}/{len(self.frames)} | Score {score} | Action {action} | State {state}"
        )

        self.reason.config(text=f"Reasoning: {reasoning}")


    def next_frame(self):

        if self.index < len(self.frames)-1:
            self.index += 1
            self.render_frame()


    def prev_frame(self):

        if self.index > 0:
            self.index -= 1
            self.render_frame()


    def play(self):

        self.playing = True
        self.loop()


    def pause(self):

        self.playing = False


    def set_speed(self):

        self.speed = int(self.speed_box.get())


    def loop(self):

        if self.playing:

            if self.index < len(self.frames)-1:

                self.index += 1
                self.render_frame()

                self.root.after(self.speed, self.loop)

            else:
                self.playing = False



def main():

    root = tk.Tk()
    root.title("ARC AGI Replay Viewer (64x64 optimized)")

    file_path = filedialog.askopenfilename()

    if file_path:
        ARCReplayViewer(root, file_path)
        root.mainloop()


if __name__ == "__main__":
    main()