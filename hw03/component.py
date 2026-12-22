import numpy as np
from fontTools.misc.cython import returns


class Component:
    def __init__(self, img):
        self.img = img
        self.rows, self.cols = np.shape(self.img)

        self.left_most_pix = self.cols
        self.up_most_pix = self.rows
        self.right_most_pix = 0
        self.down_most_pix = 0
        self.center = []

        self.area = 0
        self.width = 0
        self.height = 0

        self.sub_components = []
        self.shape = ""

        self.bounding_box()
        self.set_shape()
        
    def bounding_box(self):
        rows, cols = np.where(self.img != 0)

        self.area = len(rows)

        self.left_most_pix = cols.min()
        self.right_most_pix = cols.max()
        self.up_most_pix = rows.min()
        self.down_most_pix = rows.max()

        self.width = self.right_most_pix - self.left_most_pix + 1
        self.height = self.down_most_pix - self.up_most_pix + 1

        self.center = np.array(
            [
            (self.left_most_pix + self.right_most_pix) / 2,
            (self.up_most_pix + self.down_most_pix) / 2
            ], dtype=float
        )

    def is_containing(self, content):
        union = np.bitwise_or(self.img, content.img)

        return np.array_equal(union, self.img)

    def set_shape(self):
        radius = (self.width + self.height) / 4

        circle_dissimilarity = (np.abs((np.pi * radius ** 2) - self.area) /(self.width * self.height))
        square_dissimilarity = 1 - self.area / (self.width * self.height)

        self.shape = "Circle" if square_dissimilarity >= circle_dissimilarity else "Square"

    def append_sub_component(self, content):
        self.sub_components.append(content)


    def __str__(self):
        title = f"Component {self.shape} with Area of {self.area:0.1f} at {self.center}\n"

        if self.sub_components:
            title += "Sub Components:\n"
            for sub_component in self.sub_components:
                title += "\t" + sub_component.__str__()

        return title

    def get_mask(self):
        mask = self.img
        for sub_component in self.sub_components:
            mask = np.bitwise_and(
                mask, np.bitwise_not(sub_component.get_mask())
            )

        return mask