"""Pixel measurement and vector tools over one public RGB-D snapshot."""
import numpy as np

CAMERAS = ["robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand"]
V3 = dict(type="array", items=dict(type="number"), minItems=3, maxItems=3)


def schema(name, description, properties, required):
    return dict(
        type="function",
        function=dict(
            name=name,
            description=description,
            parameters=dict(type="object", properties=properties, required=required, additionalProperties=False),
        ),
    )


TOOLS = [
    schema(
        "measure_pixels",
        "Batch model-selected RGB pixels into measured visible surface points. Pixel coordinates use the original "
        "image dimensions, not a resized display. Depth is surface depth, not an object centre. No semantic "
        "identification is performed.",
        dict(
            camera=dict(type="string", enum=CAMERAS),
            points=dict(
                type="array",
                items=dict(
                    type="object",
                    properties=dict(label=dict(type="string"), u=dict(type="integer"), v=dict(type="integer")),
                    required=["label", "u", "v"],
                    additionalProperties=False,
                ),
            ),
        ),
        ["camera", "points"],
    ),
    schema(
        "vector_between",
        "Calculate displacement and distance between two model-supplied measured points.",
        dict(start=V3, end=V3),
        ["start", "end"],
    ),
]


def measure_pixels(args, obs, depths):
    camera = args["camera"]
    assert camera in CAMERAS
    calibration = obs["tool_calibration"][camera]
    depth = depths[camera]
    k = np.asarray(calibration["intrinsic_cv"])
    t = np.asarray(calibration["cam2world_cv"])
    result = []
    for p in args["points"]:
        u, v = p["u"], p["v"]
        assert type(u) is int and type(v) is int
        if not (0 <= u < depth.shape[1] and 0 <= v < depth.shape[0]):
            result.append(dict(label=p["label"], error="pixel_outside_original_image"))
            continue
        z = float(depth[v, u])
        if not np.isfinite(z) or z <= 0:
            result.append(dict(label=p["label"], error="no_valid_depth"))
            continue
        cv = np.linalg.solve(k, np.array([u, v, 1.0])) * z
        world = t[:3, :3] @ cv + t[:3, 3]
        patch = depth[max(v - 1, 0) : v + 2, max(u - 1, 0) : u + 2]
        finite = patch[np.isfinite(patch) & (patch > 0)]
        result.append(
            dict(
                label=p["label"],
                pixel=[u, v],
                depth_m=z,
                position=world.tolist(),
                neighborhood_depth_range_m=[float(finite.min()), float(finite.max())],
                interpretation="Visible surface at requested pixel; label supplied by model, not verified",
            )
        )
    return dict(camera=camera, tick=obs["tick"], frame="environment_origin", points=result)


def vector_between(args):
    d = np.asarray(args["end"], float) - np.asarray(args["start"], float)
    assert d.shape == (3,) and np.isfinite(d).all()
    return dict(displacement=d.tolist(), distance_m=float(np.linalg.norm(d)))
