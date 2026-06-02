import argparse
import math
import random
from dataclasses import dataclass


PROJECT_NAME = "NGnet_Pixel_Model"
DESIGN_NAME = "NGnet_Pixel"
AEDT_VERSION = "2026.1"
AEDT_PORT = 49688
MODEL_COUNT = 5

COPPER_MATERIAL = "copper"
SUBSTRATE_MATERIAL = "FR4_epoxy"

ROWS = 12
COLS = 12
PIXEL_SIZE = 1.0
PITCH = 1.0
FILL_SCALE = 0.6
RANDOM_SEED = 7

SUBSTRATE_SIZE_X = 15.0
SUBSTRATE_SIZE_Y = 15.0
SUBSTRATE_THICKNESS = 0.762
COPPER_THICKNESS = 0.035
BACK_COPPER_THICKNESS = 0.035

# NGnet resolution controls. Increase FIELD_RESOLUTION_* for smoother AEDT curves.
NG_SIGMA = 0.075
CONTOUR_THRESHOLD = 0.5
FIELD_RESOLUTION_X = 241
FIELD_RESOLUTION_Y = 241
FIELD_PADDING_PIXELS = 1.0
MIN_CONTOUR_POINTS = 5
MIN_CONTOUR_AREA = 0.03

ARRAY_SIZE_X = (COLS - 1) * PITCH + PIXEL_SIZE
ARRAY_SIZE_Y = (ROWS - 1) * PITCH + PIXEL_SIZE
ARRAY_ORIGIN_X = (SUBSTRATE_SIZE_X - ARRAY_SIZE_X) / 2
ARRAY_ORIGIN_Y = (SUBSTRATE_SIZE_Y - ARRAY_SIZE_Y) / 2
TOP_COPPER_Z = SUBSTRATE_THICKNESS


@dataclass(frozen=True)
class GaussianBasis:
    x: float
    y: float
    sigma_x: float
    sigma_y: float
    weight: float


@dataclass(frozen=True)
class ModelConfig:
    model_count: int
    sigma: float
    threshold: float
    resolution_x: int
    resolution_y: int
    min_contour_area: float


def create_binary_matrix(rows, cols, fill_scale, seed=None):
    if not 0 <= fill_scale <= 1:
        raise ValueError("FILL_SCALE must be between 0 and 1.")

    rng = random.Random(seed)
    total = rows * cols
    ones_count = round(total * fill_scale)
    one_positions = set(rng.sample(range(total), ones_count))

    return [
        [1 if row * cols + col in one_positions else 0 for col in range(cols)]
        for row in range(rows)
    ]


def print_matrix(matrix):
    print("Pixel topology matrix:")
    for row in reversed(matrix):
        print("".join("#" if value else "." for value in row))


def create_bases_from_pixel_matrix(matrix, sigma):
    rows = len(matrix)
    cols = len(matrix[0])
    bases = []

    for row in range(-1, rows + 1):
        for col in range(-1, cols + 1):
            is_inside_matrix = 0 <= row < rows and 0 <= col < cols
            value = matrix[row][col] if is_inside_matrix else 0
            bases.append(
                GaussianBasis(
                    x=(col + 0.5) / cols,
                    y=(row + 0.5) / rows,
                    sigma_x=sigma,
                    sigma_y=sigma,
                    weight=float(value),
                )
            )

    return bases


def normalized_gaussian_output(x, y, bases):
    weighted_sum = 0.0
    basis_sum = 0.0

    for basis in bases:
        dx = (x - basis.x) / basis.sigma_x
        dy = (y - basis.y) / basis.sigma_y
        response = math.exp(-0.5 * (dx * dx + dy * dy))
        weighted_sum += basis.weight * response
        basis_sum += response

    if basis_sum <= 1e-12:
        return 0.0

    return weighted_sum / basis_sum


def domain_bounds():
    return (
        -FIELD_PADDING_PIXELS / COLS,
        1.0 + FIELD_PADDING_PIXELS / COLS,
        -FIELD_PADDING_PIXELS / ROWS,
        1.0 + FIELD_PADDING_PIXELS / ROWS,
    )


def sample_ngnet_field(bases, resolution_x, resolution_y):
    min_x, max_x, min_y, max_y = domain_bounds()
    field = []

    for row in range(resolution_y):
        y_ratio = row / (resolution_y - 1)
        y = min_y + y_ratio * (max_y - min_y)
        field_row = []

        for col in range(resolution_x):
            x_ratio = col / (resolution_x - 1)
            x = min_x + x_ratio * (max_x - min_x)
            field_row.append(normalized_gaussian_output(x, y, bases))

        field.append(field_row)

    return field


def normalized_to_model_point(x, y):
    return [
        ARRAY_ORIGIN_X + x * ARRAY_SIZE_X,
        ARRAY_ORIGIN_Y + y * ARRAY_SIZE_Y,
        TOP_COPPER_Z,
    ]


def interpolation_ratio(value_a, value_b, threshold):
    delta = value_b - value_a
    if abs(delta) <= 1e-12:
        return 0.5

    return max(0.0, min(1.0, (threshold - value_a) / delta))


def interpolate_edge(edge_name, col, row, v00, v10, v11, v01, threshold):
    if edge_name == "bottom":
        return col + interpolation_ratio(v00, v10, threshold), row
    if edge_name == "right":
        return col + 1, row + interpolation_ratio(v10, v11, threshold)
    if edge_name == "top":
        return col + interpolation_ratio(v01, v11, threshold), row + 1
    if edge_name == "left":
        return col, row + interpolation_ratio(v00, v01, threshold)

    raise ValueError(f"Unknown marching-squares edge: {edge_name}")


def cell_segments(case_id):
    table = {
        0: [],
        1: [("left", "bottom")],
        2: [("bottom", "right")],
        3: [("left", "right")],
        4: [("right", "top")],
        5: [("left", "top"), ("bottom", "right")],
        6: [("bottom", "top")],
        7: [("left", "top")],
        8: [("top", "left")],
        9: [("bottom", "top")],
        10: [("bottom", "left"), ("right", "top")],
        11: [("right", "top")],
        12: [("left", "right")],
        13: [("bottom", "right")],
        14: [("left", "bottom")],
        15: [],
    }
    return table[case_id]


def extract_contour_segments(field, threshold):
    segments = []
    rows = len(field)
    cols = len(field[0])

    for row in range(rows - 1):
        for col in range(cols - 1):
            v00 = field[row][col]
            v10 = field[row][col + 1]
            v11 = field[row + 1][col + 1]
            v01 = field[row + 1][col]

            case_id = 0
            if v00 >= threshold:
                case_id |= 1
            if v10 >= threshold:
                case_id |= 2
            if v11 >= threshold:
                case_id |= 4
            if v01 >= threshold:
                case_id |= 8

            for edge_a, edge_b in cell_segments(case_id):
                point_a = interpolate_edge(edge_a, col, row, v00, v10, v11, v01, threshold)
                point_b = interpolate_edge(edge_b, col, row, v00, v10, v11, v01, threshold)
                segments.append((point_a, point_b))

    return segments


def point_key(point, precision=6):
    return round(point[0], precision), round(point[1], precision)


def stitch_segments_to_loops(segments):
    unused = [(point_key(a), point_key(b)) for a, b in segments]
    loops = []

    while unused:
        start, end = unused.pop()
        loop = [start, end]

        while loop[0] != loop[-1]:
            current = loop[-1]

            for index, (seg_start, seg_end) in enumerate(unused):
                if seg_start == current:
                    loop.append(seg_end)
                    unused.pop(index)
                    break
                if seg_end == current:
                    loop.append(seg_start)
                    unused.pop(index)
                    break
            else:
                break

        if loop[0] == loop[-1] and len(loop) >= MIN_CONTOUR_POINTS:
            loops.append(loop[:-1])

    return loops


def grid_loop_to_model_points(loop, resolution_x, resolution_y):
    min_x, max_x, min_y, max_y = domain_bounds()
    points = []

    for grid_x, grid_y in loop:
        x_ratio = grid_x / (resolution_x - 1)
        y_ratio = grid_y / (resolution_y - 1)
        x = min_x + x_ratio * (max_x - min_x)
        y = min_y + y_ratio * (max_y - min_y)
        points.append(normalized_to_model_point(x, y))

    return points


def estimate_polygon_area(points):
    area = 0.0
    for index, point in enumerate(points):
        next_point = points[(index + 1) % len(points)]
        area += point[0] * next_point[1] - next_point[0] * point[1]

    return abs(area) * 0.5


def create_ngnet_contours_from_matrix(matrix, config):
    bases = create_bases_from_pixel_matrix(matrix, config.sigma)
    field = sample_ngnet_field(bases, config.resolution_x, config.resolution_y)
    segments = extract_contour_segments(field, config.threshold)
    loops = stitch_segments_to_loops(segments)

    contours = []
    for loop in loops:
        points = grid_loop_to_model_points(loop, config.resolution_x, config.resolution_y)
        if estimate_polygon_area(points) >= config.min_contour_area:
            contours.append(points)

    contours.sort(key=estimate_polygon_area, reverse=True)
    return contours


def delete_previous_ngnet_objects(hfss):
    prefixes = ("NG_Top_Copper_", "NG_Cutout_")
    fixed_names = {"NG_FR4_Substrate", "NG_Back_Copper"}
    old_objects = [
        name
        for name in hfss.modeler.object_names
        if name.startswith(prefixes) or name in fixed_names
    ]

    if old_objects:
        hfss.modeler.delete(old_objects)
        print(f"Deleted old NGnet objects: {len(old_objects)}", flush=True)


def create_stackup(hfss):
    substrate = hfss.modeler.create_box(
        origin=[0, 0, 0],
        sizes=[SUBSTRATE_SIZE_X, SUBSTRATE_SIZE_Y, SUBSTRATE_THICKNESS],
        name="NG_FR4_Substrate",
        material=SUBSTRATE_MATERIAL,
    )
    substrate.transparency = 0.65

    back_copper = hfss.modeler.create_box(
        origin=[0, 0, -BACK_COPPER_THICKNESS],
        sizes=[SUBSTRATE_SIZE_X, SUBSTRATE_SIZE_Y, BACK_COPPER_THICKNESS],
        name="NG_Back_Copper",
        material=COPPER_MATERIAL,
    )
    back_copper.transparency = 0


def create_closed_copper_sheet(hfss, points, name):
    try:
        sheet = hfss.modeler.create_polyline(
            points,
            close_surface=True,
            cover_surface=True,
            name=name,
            material=COPPER_MATERIAL,
        )
    except TypeError:
        sheet = hfss.modeler.create_polyline(
            points,
            close_surface=True,
            cover_surface=True,
            name=name,
            matname=COPPER_MATERIAL,
        )

    sheet.transparency = 0
    thicken_copper_sheet(hfss, sheet)
    return sheet


def thicken_copper_sheet(hfss, sheet):
    sheet_name = getattr(sheet, "name", sheet)

    if not hasattr(hfss.modeler, "thicken_sheet"):
        print(f"Created {sheet_name} as a zero-thickness sheet.", flush=True)
        return

    try:
        hfss.modeler.thicken_sheet(sheet_name, COPPER_THICKNESS)
    except Exception as exc:
        print(f"{sheet_name} remains a sheet because thicken_sheet failed: {exc}", flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description="Create NGnet models from random pixel topology.")
    parser.add_argument("model_count", nargs="?", type=int, default=MODEL_COUNT)
    parser.add_argument("--resolution", type=int, default=None)
    parser.add_argument("--resolution-x", type=int, default=FIELD_RESOLUTION_X)
    parser.add_argument("--resolution-y", type=int, default=FIELD_RESOLUTION_Y)
    parser.add_argument("--sigma", type=float, default=NG_SIGMA)
    parser.add_argument("--threshold", type=float, default=CONTOUR_THRESHOLD)
    parser.add_argument("--min-area", type=float, default=MIN_CONTOUR_AREA)
    args = parser.parse_args()

    if args.resolution is not None:
        args.resolution_x = args.resolution
        args.resolution_y = args.resolution

    if args.model_count < 1:
        raise ValueError("model_count must be greater than 0.")
    if args.resolution_x < 3 or args.resolution_y < 3:
        raise ValueError("resolution must be at least 3.")
    if args.sigma <= 0:
        raise ValueError("sigma must be greater than 0.")

    return ModelConfig(
        model_count=args.model_count,
        sigma=args.sigma,
        threshold=args.threshold,
        resolution_x=args.resolution_x,
        resolution_y=args.resolution_y,
        min_contour_area=args.min_area,
    )


def print_config(config):
    print(
        "NGnet settings: "
        f"resolution={config.resolution_x}x{config.resolution_y}, "
        f"sigma={config.sigma}, threshold={config.threshold}, "
        f"min_area={config.min_contour_area}"
    )


def create_ngnet_design(hfss_class, design_name, seed, config):
    matrix = create_binary_matrix(ROWS, COLS, FILL_SCALE, seed)
    contours = create_ngnet_contours_from_matrix(matrix, config)

    print(f"\nDesign: {design_name}")
    print(f"Seed: {seed}")
    print_matrix(matrix)
    print(f"Extracted contour count: {len(contours)}")
    for index, contour in enumerate(contours, start=1):
        print(f"  Contour {index}: {len(contour)} points, {estimate_polygon_area(contour):.3f} mm^2")

    hfss = hfss_class(
        project=PROJECT_NAME,
        design=design_name,
        solution_type="DrivenModal",
        version=AEDT_VERSION,
        new_desktop=False,
        non_graphical=False,
        close_on_exit=False,
        port=AEDT_PORT,
    )

    hfss.modeler.model_units = "mm"
    delete_previous_ngnet_objects(hfss)
    create_stackup(hfss)

    for index, contour in enumerate(contours, start=1):
        create_closed_copper_sheet(hfss, contour, f"NG_Top_Copper_{index:02d}")

    hfss.modeler.fit_all()
    hfss.save_project()
    print(f"Created NGnet pixel-topology model: {design_name}", flush=True)
    return hfss


def main():
    from ansys.aedt.core.hfss import Hfss

    config = parse_args()
    print_config(config)
    last_hfss = None

    for model_index in range(1, config.model_count + 1):
        design_name = f"{DESIGN_NAME}_{model_index}"
        seed = RANDOM_SEED + model_index - 1
        last_hfss = create_ngnet_design(Hfss, design_name, seed, config)

    if last_hfss:
        last_hfss.release_desktop(close_projects=False, close_desktop=False)


if __name__ == "__main__":
    main()
