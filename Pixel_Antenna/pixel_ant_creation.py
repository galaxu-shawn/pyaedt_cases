import random

from ansys.aedt.core.hfss import Hfss


PROJECT_NAME = "Pixel_Antenna"
DESIGN_NAME = "Try_04"
AEDT_VERSION = "2026.1"
AEDT_PORT = 49688

ROWS = 12
COLS = 12
SIDE = 1.0
THICKNESS = 0.035
PITCH = 1.0
SUBSTRATE_SIZE = 15.0
SUBSTRATE_THICKNESS = 0.762
BACK_COPPER_THICKNESS = 0.035
ARRAY_SIZE_X = (COLS - 1) * PITCH + SIDE
ARRAY_SIZE_Y = (ROWS - 1) * PITCH + SIDE
ARRAY_ORIGIN_X = (SUBSTRATE_SIZE - ARRAY_SIZE_X) / 2
ARRAY_ORIGIN_Y = (SUBSTRATE_SIZE - ARRAY_SIZE_Y) / 2

# 0.0 means no patches, 1.0 means all patches.
scale = 0.6
random_seed = None


def create_binary_matrix(rows, cols, fill_scale, seed=None):
    if not 0 <= fill_scale <= 1:
        raise ValueError("scale must be between 0 and 1.")

    rng = random.Random(seed)
    total = rows * cols
    ones_count = round(total * fill_scale)
    one_positions = set(rng.sample(range(total), ones_count))

    return [
        [1 if row * cols + col in one_positions else 0 for col in range(cols)]
        for row in range(rows)
    ]


hfss = Hfss(
    project=PROJECT_NAME,
    design=DESIGN_NAME,
    solution_type="DrivenModal",
    version=AEDT_VERSION,
    new_desktop=False,
    non_graphical=False,
    close_on_exit=False,
    port=AEDT_PORT,
)

hfss.modeler.model_units = "mm"

old_objects = [
    name
    for name in hfss.modeler.object_names
    if name.startswith("Patch_") or name in {"FR4_Substrate", "Back_Copper"}
]
if old_objects:
    hfss.modeler.delete(old_objects)
    print(f"Deleted old objects: {len(old_objects)}", flush=True)

substrate = hfss.modeler.create_box(
    origin=[0, 0, 0],
    sizes=[SUBSTRATE_SIZE, SUBSTRATE_SIZE, SUBSTRATE_THICKNESS],
    name="FR4_Substrate",
    material="FR4_epoxy",
)
substrate.transparency = 0.65

back_copper = hfss.modeler.create_box(
    origin=[0, 0, -BACK_COPPER_THICKNESS],
    sizes=[SUBSTRATE_SIZE, SUBSTRATE_SIZE, BACK_COPPER_THICKNESS],
    name="Back_Copper",
    material="copper",
)
back_copper.transparency = 0

matrix = create_binary_matrix(ROWS, COLS, scale, random_seed)
print("Binary matrix:")
for row in matrix:
    print(row)

created_count = 0
for i, row in enumerate(matrix):
    for j, value in enumerate(row):
        if value == 0:
            continue

        x = ARRAY_ORIGIN_X + j * PITCH
        y = ARRAY_ORIGIN_Y + i * PITCH
        patch = hfss.modeler.create_box(
            origin=[x, y, SUBSTRATE_THICKNESS],
            sizes=[SIDE, SIDE, THICKNESS],
            name=f"Patch_{i + 1:02d}_{j + 1:02d}",
            material="copper",
        )
        patch.transparency = 0
        created_count += 1

        print(f"Created {created_count}: {patch.name}", flush=True)

hfss.modeler.fit_all()
hfss.save_project()
hfss.release_desktop(close_projects=False, close_desktop=False)
