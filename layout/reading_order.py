"""
=========================================================
ProcedureVQA

Reading Order Reconstruction

=========================================================
"""

import math


class ReadingOrder:

    def __init__(self):
        pass

    # --------------------------------------------

    def get_center(self, box):

        x = sum([p[0] for p in box]) / 4
        y = sum([p[1] for p in box]) / 4

        return x, y

    # --------------------------------------------

    def reconstruct(self, ocr_data):

        ordered = []

        temp = []

        for item in ocr_data:

            box = item["box"]

            x, y = self.get_center(box)

            temp.append({

                "text": item["text"],

                "confidence": item["confidence"],

                "x": x,

                "y": y,

                "box": box

            })

        # Sort Top → Bottom

        temp.sort(key=lambda k: (k["y"], k["x"]))

        for t in temp:

            ordered.append(t)

        return ordered


# -----------------------------------------------------

if __name__ == "__main__":

    sample = [

        {

            "text":"Step 2 Add Oil",

            "confidence":0.99,

            "box":[

                [100,250],
                [250,250],
                [250,300],
                [100,300]

            ]

        },

        {

            "text":"Step 1 Heat Pan",

            "confidence":0.99,

            "box":[

                [100,100],
                [250,100],
                [250,150],
                [100,150]

            ]

        },

        {

            "text":"Step 3 Cook",

            "confidence":0.99,

            "box":[

                [100,420],
                [250,420],
                [250,470],
                [100,470]

            ]

        }

    ]

    reader = ReadingOrder()

    result = reader.reconstruct(sample)

    print()

    print("="*60)

    print("READING ORDER")

    print("="*60)

    for i,r in enumerate(result):

        print()

        print(i+1)

        print(r["text"])

        print(r["x"],r["y"])