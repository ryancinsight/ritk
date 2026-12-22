"""Independent LPS reading order for the reversed-filename CT study."""
import math

# Linear indices (8*d + 4*r + c). The fixture's axes point L, S, P.
# Reading panes have (right, top) edges (P,S), (L,A), (L,S).
CELLS = (
    ((12, 13, 14, 15), (8, 9, 10, 11)),
    ((4, 12, 20), (5, 13, 21), (6, 14, 22), (7, 15, 23)),
    ((6, 14, 22), (2, 10, 18)),
)
ASPECTS = (2/3, 3, 2)


def gray(index):
    # Stored value 10*i, modality 2*x-20, CT 60/400, DICOM LINEAR.
    return min(255, ((20*index + 120)*255 + 199) // 399)


def check_frame(image, rectangles):
    if len(rectangles) != 3:
        raise ValueError("expected three planes")
    checked = 0
    for axis, (rows, rect, aspect) in enumerate(zip(CELLS, rectangles, ASPECTS)):
        left, top, width, height = rect
        if not (width > 0 and height > 0 and math.isclose(width/height, aspect, rel_tol=1e-6)
                and left >= 0 and top >= 0 and left+width <= image.width+1e-6
                and top+height <= image.height+1e-6):
            raise ValueError(f"wrong physical aspect or bounds for plane {axis}: {rect}")
        for y, row in enumerate(rows):
            for x, index in enumerate(row):
                value = gray(index)
                # Interior rectangles clear of overlays, including the axial
                # scale bar in the last row and the right-hand scrollbar.
                bounds = (int(left + (x+.40)*width/len(row)),
                          int(top + (y+.25)*height/len(rows)),
                          int(left + (x+.65)*width/len(row)),
                          int(top + (y+.60)*height/len(rows)))
                tile = image.crop(bounds)
                count = tile.width * tile.height
                if not count or tile.tobytes() != bytes((value, value, value, 255)) * count:
                    raise ValueError(f"axis {axis} cell {x},{y} at {bounds}: "
                                     f"RGBA ranges {tile.getextrema()} expected gray {value}, opaque")
                checked += count
    print(f"26 oriented voxel regions passed ({checked} RGBA pixels)")


def native_reference():
    """Fill each physical voxel footprint independently of the host rasterizer."""
    from PIL import Image
    expected = Image.new("RGBA", (1280, 800), (0, 0, 0, 255))
    for axis, rows in enumerate(CELLS):
        height = 424 / ASPECTS[axis]
        top = 400 - height / 2
        for y, row in enumerate(rows):
            for x, index in enumerate(row):
                def edge(i, j):
                    # The first covered pixel has its centre on or beyond the edge.
                    return (428*axis + math.ceil(i*424/len(row)-.5),
                            math.ceil(top+j*height/len(rows)-.5))
                value = gray(index)
                expected.paste((value, value, value, 255), (*edge(x, y), *edge(x+1, y+1)))
    return expected
