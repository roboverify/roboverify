"""Schema of the read_execution_history tool; the policy answers it from the recorded pre-failure history."""
from .measure import schema

HISTORY_TOOL = schema(
    "read_execution_history",
    "Read a range of the complete recorded pre-failure policy history. Rows are native benchmark state observations "
    "(measured arm joint positions and normalized gripper position); historic action slot 7 is the commanded jaw "
    "(1 closes), not measured finger position. Query only the range needed.",
    dict(
        start_tick=dict(type="integer", minimum=0),
        end_tick=dict(type="integer", minimum=0),
        stride=dict(type="integer", minimum=1),
    ),
    ["start_tick", "end_tick", "stride"],
)
