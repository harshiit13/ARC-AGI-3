import tkinter as tk
import numpy as np


ARC_COLORS = {
    0:"#000000",1:"#0074D9",2:"#FF4136",3:"#2ECC40",
    4:"#FFDC00",5:"#AAAAAA",6:"#F012BE",7:"#FF851B",
    8:"#7FDBFF",9:"#870C25",10:"#FFFFFF",11:"#39CCCC",
    12:"#B10DC9",13:"#3D9970",14:"#85144b",15:"#01FF70"
}


class GridVisualizer:

    def __init__(self, data, cell_size=8, grid_line=True):

        self.data = data
        self.frames = data.shape[0]
        self.grid = data.shape[1]
        self.cell_size = cell_size
        self.current_frame = 0
        self.grid_line = grid_line

        self.root = tk.Tk()
        self.root.title("ARC Grid Viewer")
        self.root.configure(bg="#222222")

        canvas_size = self.grid * cell_size

        self.canvas = tk.Canvas(
            self.root,
            width=canvas_size,
            height=canvas_size,
            bg="#222222",
            highlightthickness=0
        )
        self.canvas.pack(padx=10, pady=10)

        self.rects = []

        line_color = "#333333" if grid_line else ""

        for i in range(self.grid):
            row = []
            for j in range(self.grid):

                x1 = j * cell_size
                y1 = i * cell_size
                x2 = x1 + cell_size
                y2 = y1 + cell_size

                rect = self.canvas.create_rectangle(
                    x1, y1, x2, y2,
                    fill="#000000",
                    outline=line_color,
                    width=1
                )
                row.append(rect)

            self.rects.append(row)

        control = tk.Frame(self.root, bg="#222222")
        control.pack()

        tk.Button(control, text="Prev", command=self.prev_frame).pack(side="left")
        tk.Button(control, text="Next", command=self.next_frame).pack(side="left")

        self.label = tk.Label(control, text="", bg="#222222", fg="white")
        self.label.pack(side="left", padx=10)

        self.draw()


    def draw(self):

        frame = self.data[self.current_frame]

        for i in range(self.grid):
            for j in range(self.grid):

                value = int(frame[i][j])
                color = ARC_COLORS.get(value, "#000000")

                self.canvas.itemconfig(
                    self.rects[i][j],
                    fill=color
                )

        self.label.config(
            text=f"{self.current_frame+1}/{self.frames}"
        )


    def next_frame(self):

        if self.current_frame < self.frames-1:
            self.current_frame += 1
            self.draw()


    def prev_frame(self):

        if self.current_frame > 0:
            self.current_frame -= 1
            self.draw()


    def run(self):
        self.root.mainloop()
