"""Read-only sensor tools offered to the model."""


def tool_schemas():
    """Tool definitions in the order they are offered to the model."""
    from .coordination import TOOL as COORDINATION_TOOL
    from .history import HISTORY_TOOL
    from .learned_grasps import TOOL as LEARNED_GRASP_TOOL
    from .point_grasps import TOOL as POINT_GRASP_TOOL
    from .pose import TOOLS

    return TOOLS + [HISTORY_TOOL, LEARNED_GRASP_TOOL, COORDINATION_TOOL, POINT_GRASP_TOOL]
