"""Exercise installed AsterSlice label controls after each verified import.

All coordinates are in the existing 1004 x 704 client. No keyboard focus,
desktop input, viewer hooks or changes to the installed application.
"""

from PIL import Image, ImageChops

from check_picker import ACTIVE, IMAGE, NORMAL, RGB, STATUS, SURFACE, digest, require, text_width


# The fixture has spacings (x,y,z)=(0.5,0.5,5) mm. Physical distances are
# integers in half-millimetres. Each row gives the horizontal radius, axial
# step and independent closed-disc counts in the three acquired planes.
BRUSHES = (
    ("single", 0, 1, (0, 1, 0)),
    ("voxel-1", 1, 1, (1, 5, 1)),
    ("voxel-2", 2, 1, (9, 13, 9)),
    ("mm-1", 2, 10, (0, 13, 0)),
    ("mm-2", 4, 10, (0, 49, 0)),
)
# Each 12 x 12 cell is constant. The largest ball about (9,8,1) is
# separated from both imported components and the foreground annotations.
# Its only cell at x=13 is y=8, above the centre text on the right rail.
DAB = (276 + 9 * 12 + 6, 282 + 8 * 12 + 6)
THIRDS = (196, 378, 559)  # centre of each third of [106,650)
TRACK, THUMB = (47, 55, 64), (138, 152, 168)
FILE, TOOLS, LABELS = 8, 120, 442
UNDO, REDO = 7, 8
PAINT = 10


def gray(x, y, z):
    # CT code = 10*z + 20*y + x. DICOM LINEAR C=160 W=384.
    return (255 * (10*z + 20*y + x + 32) + 191) // 383


def tinted(gray_value, label):
    # Overlay opacity 180/255 reduces to 12/17. There are no half ties.
    return tuple((12 * c + 5 * gray_value + 8) // 17 for c in RGB[label])


def cell(x, y):
    # IMAGE begins at study column 3, row 2.
    return (12 * (x - 3), 12 * (y - 2), 12 * (x - 2), 12 * (y - 1))


def same(expected, actual, step):
    require(expected.mode == actual.mode == "RGB" and expected.size == actual.size,
            f"{step} image layout changed")
    box = ImageChops.difference(expected, actual).getbbox()
    require(box is None, f"{step} unexpected RGB difference within {box}")


def edited_planes(clean, brush, label):
    """Paint exactly the closed 3-D lattice ball, rejecting obstructed cells."""
    name, radius, z_step, counts = brush
    result = []
    for z, original in enumerate(clean):
        painted = original.copy()
        count = 0
        for y in range(16):
            for x in range(20):
                if (x - 9)**2 + (y - 8)**2 + ((z - 1) * z_step)**2 > radius**2:
                    continue
                box = cell(x, y)
                g = gray(x, y, z)
                require(original.crop(box).getcolors() == [(144, (g,) * 3)],
                        f"{name} obstructed or incorrect CT cell {(x, y, z)}")
                painted.paste(tinted(g, label), box)
                count += 1
        require(count == counts[z], f"incorrect {name} support on z={z}")
        result.append(painted)
    require(len(result) == 3, "expected three acquired planes")
    return result


def hashes(planes):
    return [digest(plane.tobytes()) for plane in planes]


def verify(planes, expected, step):
    for z, (wanted, actual) in enumerate(zip(expected, planes, strict=True)):
        same(wanted, actual, f"{step} z={z}")
    return hashes(planes)


def at_slice(frame, z):
    # Both the scrollbar position and an unaffected CT sample must agree.
    return all(frame.getpixel((510, y)) == (THUMB if i == z else TRACK)
               for i, y in enumerate(THIRDS)) and (
        frame.getpixel((354, 336)) == (gray(6, 4, z),) * 3)


def planes(journey, middle):
    """Read all planes with the axial scrollbar, returning to z=1."""
    require(at_slice(middle, 1), "wrong middle slice or scrollbar")
    crops = []
    for z in (0, 2, 1):
        journey.click(510, THIRDS[z])
        frame = journey.frame(f"axial slice {z}", lambda im: at_slice(im, z))
        crops.append(frame.crop(IMAGE))
    first, last, returned = crops
    same(middle.crop(IMAGE), returned, "return to middle plane")
    return first, returned, last


def tab(journey, left, opening):
    journey.click(left + 17, 15)
    color = ACTIVE if opening else SURFACE
    return journey.frame(f"menu {left} open={opening}",
                         lambda im: im.getpixel((left + 3, 15)) == color)


def choose(journey, left, row):
    menu = tab(journey, left, True)
    y = 44 + row * 28
    require(menu.getpixel((left + 4, y)) in (NORMAL, ACTIVE), "missing menu item")
    journey.click(left + 65, y)

    def closed(im):
        require(not journey.dialogs(), "unexpected picker during label history")
        return im.getpixel((left + 3, 15)) == SURFACE

    return journey.frame(f"menu {left} row {row}", closed)


def select_brush(journey, row):
    choose(journey, FILE, row)
    menu = tab(journey, FILE, True)
    for i in range(10, 15):
        require(menu.getpixel((FILE + 4, 44 + i * 28)) == (ACTIVE if row == i else NORMAL),
                f"wrong brush selection {row} at row {i}")
    return tab(journey, FILE, False)


def toggle(journey, index, expected, step):
    # Labels menu already open. Each Show/Hide control is the final 72 px.
    journey.click(705, 72 + index * 28)
    frame = journey.frame(step, lambda im: im.getpixel((LABELS + 4, 15)) == SURFACE)
    same(expected, frame.crop(IMAGE), step)
    return frame


def hidden(base, accepted, index):
    box = ((0, 0, 24, 36), (120, 96, 168, 132))[index]
    result = accepted.copy()
    result.paste(base.crop(box), box)
    return result


def check_button(before, after, index):
    # Only the Hide -> Show caption for this entry may change.
    changed = ImageChops.difference(before, after).getbbox()
    require(changed and changed[0] >= 228 and changed[1] >= index * 28
            and changed[3] <= (index + 1) * 28, "wrong visibility control or selection")


def visibility(journey, base, accepted):
    journey.record("visibility")
    first_hidden = hidden(base, accepted, 0)
    normal = journey.rows(1)
    off = toggle(journey, 0, first_hidden, "hide first")
    changed = journey.rows(1)
    check_button(normal, changed, 0)
    journey.save("hide-first", off, changed)
    on = toggle(journey, 0, accepted, "show first")
    same(normal, journey.rows(1), "restored labels")
    journey.save("show-first", on, normal)
    tab(journey, LABELS, False)
    same(first_hidden, choose(journey, FILE, UNDO).crop(IMAGE), "undo show")
    restored = choose(journey, FILE, UNDO)
    same(accepted, restored.crop(IMAGE), "undo hide")

    # The redo-only branch must block reimport before opening a dialog.
    blocked = choose(journey, FILE, journey.row)
    same(accepted, blocked.crop(IMAGE), "retained edits")
    require(text_width(blocked.crop(STATUS)) > text_width(restored.crop(STATUS)),
            "missing retained-edits diagnostic")
    journey.save("retained", blocked)
    same(first_hidden, choose(journey, FILE, REDO).crop(IMAGE), "redo hide")
    same(accepted, choose(journey, FILE, REDO).crop(IMAGE), "redo show")
    same(first_hidden, choose(journey, FILE, UNDO).crop(IMAGE), "undo redo show")
    same(accepted, choose(journey, FILE, UNDO).crop(IMAGE), "undo redo hide")
    return normal


def reject_hidden_dab(journey, base, accepted, normal, clean):
    journey.record("hidden-dab")
    choose(journey, TOOLS, PAINT)
    menu = tab(journey, TOOLS, True)
    require(menu.getpixel((TOOLS + 4, 44 + PAINT * 28)) == ACTIVE, "Label Paint inactive")
    tab(journey, TOOLS, False)
    same(normal, journey.rows(1), "selection before hiding active label")
    second_hidden = hidden(base, accepted, 1)
    off = toggle(journey, 1, second_hidden, "hide active")
    changed = journey.rows(1)
    check_button(normal, changed, 1)
    tab(journey, LABELS, False)
    journey.click(*DAB)
    rejected = journey.frame("hidden paint diagnostic", lambda im:
                             text_width(im.crop(STATUS)) > text_width(off.crop(STATUS)))
    same(second_hidden, rejected.crop(IMAGE), "paint hidden label")
    same(changed, journey.rows(1), "hidden selection")
    journey.save("hidden-dab", rejected, changed)
    tab(journey, LABELS, False)
    # A hidden write could be invisible. Undo must restore visibility in
    # one step with no extra voxel, on every plane, and no hidden history.
    undo = choose(journey, FILE, UNDO)
    verify(planes(journey, undo), clean, "undo hide after rejected paint")
    same(normal, journey.rows(1), "selection after rejected paint")
    tab(journey, LABELS, False)


def check_brushes(journey, base, accepted):
    """Run on each original imported map with the second label selected."""
    journey.record("axial-references")
    middle = journey.frame("initial axial position", lambda im: at_slice(im, 1))
    clean = planes(journey, middle)
    same(accepted, clean[1], "reference middle")
    for z, x, y, label in ((0, 3, 2, journey.ids[0]), (2, 16, 12, journey.ids[1])):
        require(clean[z].crop(cell(x, y)).getcolors() == [(144, tinted(gray(x, y, z), label))],
                f"wrong outer imported label on z={z}")

    wanted = [edited_planes(clean, brush, journey.ids[1]) for brush in BRUSHES]
    journey.report["clean_planes"] = hashes(clean)
    normal = visibility(journey, base, accepted)
    reject_hidden_dab(journey, base, accepted, normal, clean)
    edits = journey.report["edits"] = []
    for i, (brush, expected) in enumerate(zip(BRUSHES, wanted, strict=True)):
        name, _, _, counts = brush
        journey.record(name + "-paint")
        before = select_brush(journey, 10 + i)
        same(accepted, before.crop(IMAGE), name + " before")
        journey.click(*DAB)
        center = tinted(gray(9, 8, 1), journey.ids[1])
        after = journey.frame(name + " centre", lambda im: im.getpixel(DAB) == center)
        observed = planes(journey, after)
        edit = {"brush": name, "counts": counts, "paint": verify(observed, expected, name)}
        edits.append(edit)
        # The same dab must fail the opposite units' through-plane oracle.
        if name in ("voxel-2", "mm-1"):
            other = wanted[3 if name == "voxel-2" else 2]
            same(other[1], observed[1], "equivalent middle sections")
            for z in (0, 2):
                require(other[z].tobytes() != observed[z].tobytes(),
                        f"{name} did not distinguish physical units on z={z}")
            edit["opposite_units_rejected"] = True

        # Only synthetic crops from the installed viewer's client area.
        tile = Image.new("RGB", (3 * 168, 132 + 26), SURFACE)
        for z, crop in enumerate(observed):
            tile.paste(crop, (z * 168, 0))
        tile.paste(after.crop(STATUS), (0, 132))
        tile.save(journey.folder / f"{name}.png")
        for step, row, reference in (("undo", UNDO, clean), ("redo", REDO, observed),
                                     ("restore", UNDO, clean)):
            journey.record(name + "-" + step)
            actual = planes(journey, choose(journey, FILE, row))
            edit[step] = verify(actual, reference, name + " " + step)
        same(normal, journey.rows(1), name + " final selection")
        tab(journey, LABELS, False)
        journey.record(name + "-checked")
