from html import escape
import json
from pathlib import Path

import numpy as np
from IPython.display import IFrame

from .model import PendubotModel


def animate(model: PendubotModel, states, dt: float, torque=None) -> IFrame:
    states = np.asarray(states, dtype=float)

    data = json.dumps({
        "angles": states[:, :2].tolist(),
        "lengths": [float(model.l1), float(model.l2)],
        "dt": float(dt),
        "torques": None if torque is None else [
            float(torque(i * dt, x)) for i, x in enumerate(states)
        ],
    }, allow_nan=False)
    template = Path(__file__).resolve().parents[1] / "ui" / "ani_ui.html"
    page = template.read_text(encoding="utf-8").replace("__TRAJECTORY__", data)
    return IFrame(
        src="about:blank",
        width="100%",
        height=540,
        extras=[
            'title="Pendubot animation"',
            'sandbox="allow-scripts"',
            'style="display:block; width:100%; max-width:960px; height:auto; aspect-ratio:16 / 9; border:0"',
            f'srcdoc="{escape(page, quote=True)}"',
        ],
    )
