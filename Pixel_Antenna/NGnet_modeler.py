import math
import random
import sys
from dataclasses import dataclass


PROJECT_NAME = "NGnet_Plane_Model"
DESIGN_NAME = "NGnet_Curve"
AEDT_VERSION = "2026.1"
AEDT_PORT = 49688
MODEL_COUNT = 5
 
COPPER_MATERIAL = "copper"
SUBSTRATE_MATERIAL = "FR4_epoxy"

SUBSTRATE_SIZE_X = 15.0
SUBSTRATE_SIZE_Y = 15.0
SUBSTRATE_THICKNESS = 0.762
COPPER_THICKNESS = 0.035
BACK_COPPER_THICKNESS = 0.035

RANDOM_SEED = 7
NG_CENTER_COUNT = 12
NG_SIGMA = 0.16

CURVE_POINT_COUNT = 240
BASE_RADIUS_X = 4.2
BASE_RADIUS_Y = 4.2
RADIUS_MODULATION = 0.42
SMOOTHING_PASSES = 4
ENFORCE_X_SYMMETRY = True

CENTER_X = SUBSTRATE_SIZE_X / 2
CENTER_Y = SUBSTRATE_SIZE_Y / 2
TOP_COPPER_Z = SUBSTRATE_THICKNESS


@dataclass(frozen=True)
class GaussianBasis:
    x: float
    y: float
    sigma_x: float
    sigma_y: float
    weight: float


def create_ngnet_bases(count, sigma, seed):
    """Create deterministic normalized Gaussian basis functions."""
    rng = random.Random(seed)
    bases = []

    for _ in range(count):
        bases.append(
            GaussianBasis(
                x=rng.uniform(0.08, 0.92),
                y=rng.uniform(0.08, 0.92),
                sigma_x=rng.uniform(0.75 * sigma, 1.25 * sigma),
                sigma_y=rng.uniform(0.75 * sigma, 1.25 * sigma),
                weight=rng.random(),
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


def normalize_values(values):
    low = min(values)
    high = max(values)
    if high - low <= 1e-12:
        return [0.5 for _ in values]

    return [(value - low) / (high - low) for value in values]


def smooth_cyclic_values(values, passes):
    smoothed = values[:]
    count = len(smoothed)

    for _ in range(passes):
        smoothed = [
            0.25 * smoothed[(index - 1) % count]
            + 0.50 * smoothed[index]
            + 0.25 * smoothed[(index + 1) % count]
            for index in range(count)
        ]

    return smoothed


def create_ngnet_curve_points(
    bases,
    point_count,
    base_radius_x,
    base_radius_y,
    radius_modulation,
    smoothing_passes,
    enforce_x_symmetry=False,
):
    values = []
    for index in range(point_count):
        theta = 2 * math.pi * index / point_count
        sample_x = 0.5 + 0.5 * math.cos(theta)
        sample_y = 0.5 + 0.5 * math.sin(theta)
        values.append(normalized_gaussian_output(sample_x, sample_y, bases))

    values = smooth_cyclic_values(normalize_values(values), smoothing_passes)

    if enforce_x_symmetry:
        for index in range(point_count):
            mirror_index = (-index) % point_count
            average = 0.5 * (values[index] + values[mirror_index])
            values[index] = average
            values[mirror_index] = average

    points = []
    for index, value in enumerate(values):
        theta = 2 * math.pi * index / point_count
        radius_factor = 1.0 + radius_modulation * (2.0 * value - 1.0)
        x = CENTER_X + base_radius_x * radius_factor * math.cos(theta)
        y = CENTER_Y + base_radius_y * radius_factor * math.sin(theta)
        points.append([x, y, TOP_COPPER_Z])

    return points


def estimate_polygon_area(points):
    area = 0.0
    for index, point in enumerate(points):
        next_point = points[(index + 1) % len(points)]
        area += point[0] * next_point[1] - next_point[0] * point[1]

    return abs(area) * 0.5


def delete_previous_ngnet_objects(hfss):
    prefixes = ("NG_Curve_",)
    fixed_names = {"NG_FR4_Substrate", "NG_Back_Copper", "NG_Top_Copper"}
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


def create_closed_copper_sheet(hfss, points):
    try:
        sheet = hfss.modeler.create_polyline(
            points,
            close_surface=True,
            cover_surface=True,
            name="NG_Top_Copper",
            material=COPPER_MATERIAL,
        )
    except TypeError:
        sheet = hfss.modeler.create_polyline(
            points,
            close_surface=True,
            cover_surface=True,
            name="NG_Top_Copper",
            matname=COPPER_MATERIAL,
        )

    sheet.transparency = 0
    thicken_copper_sheet(hfss, sheet)
    return sheet


def thicken_copper_sheet(hfss, sheet):
    sheet_name = getattr(sheet, "name", sheet)

    if not hasattr(hfss.modeler, "thicken_sheet"):
        print("Created top copper as a zero-thickness sheet.", flush=True)
        return

    try:
        hfss.modeler.thicken_sheet(sheet_name, COPPER_THICKNESS)
        print(f"Thickened top copper sheet to {COPPER_THICKNESS} mm.", flush=True)
    except Exception as exc:
        print(f"Top copper remains a sheet because thicken_sheet failed: {exc}", flush=True)


def print_curve_preview(points, design_name, seed, preview_count=8):
    print(f"NGnet continuous curve preview: {design_name}")
    print(f"Seed: {seed}")
    for point in points[:preview_count]:
        print(f"({point[0]:.3f}, {point[1]:.3f}, {point[2]:.3f})")
    print(f"Total curve points: {len(points)}")
    print(f"Estimated copper area: {estimate_polygon_area(points):.3f} mm^2")


def parse_model_count():
    if len(sys.argv) < 2:
        return MODEL_COUNT

    try:
        model_count = int(sys.argv[1])
    except ValueError as exc:
        raise ValueError("The first command-line argument must be an integer model count.") from exc

    if model_count < 1:
        raise ValueError("Model count must be greater than 0.")

    return model_count


def create_model_points(seed):
    bases = create_ngnet_bases(NG_CENTER_COUNT, NG_SIGMA, seed)
    return create_ngnet_curve_points(
        bases,
        CURVE_POINT_COUNT,
        BASE_RADIUS_X,
        BASE_RADIUS_Y,
        RADIUS_MODULATION,
        SMOOTHING_PASSES,
        enforce_x_symmetry=ENFORCE_X_SYMMETRY,
    )


def create_ngnet_design(hfss_class, design_name, seed):
    points = create_model_points(seed)
    print_curve_preview(points, design_name, seed)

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
    top_copper = create_closed_copper_sheet(hfss, points)
    hfss.modeler.fit_all()
    hfss.save_project()

    print(f"Created continuous NGnet model: {design_name} / {top_copper.name}", flush=True)
    return hfss


def main():
    from ansys.aedt.core.hfss import Hfss

    model_count = parse_model_count()
    last_hfss = None

    for model_index in range(1, model_count + 1):
        design_name = f"{DESIGN_NAME}_{model_index}"
        seed = RANDOM_SEED + model_index - 1
        last_hfss = create_ngnet_design(Hfss, design_name, seed)

    if last_hfss:
        last_hfss.release_desktop(close_projects=False, close_desktop=False)


if __name__ == "__main__":
    main()
