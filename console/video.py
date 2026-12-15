"""The console's video: a camera that follows the robot, like the viewer's, as JPEGs.

It renders on the main thread with the world, and only while a page is watching.
The view is bare, as in kstack's viewer: no shadows, reflections, sky or haze.
"""

import io
import threading
import time

import mujoco
from PIL import Image

FPS = 30
WIDTH, HEIGHT = 960, 540
JPEG_QUALITY = 80
DISTANCE, AZIMUTH, ELEVATION = 5.0, -150.0, -20.0  # from the robot's front left, a little above
BARE = (
    mujoco.mjtRndFlag.mjRND_SHADOW,
    mujoco.mjtRndFlag.mjRND_REFLECTION,
    mujoco.mjtRndFlag.mjRND_SKYBOX,
    mujoco.mjtRndFlag.mjRND_HAZE,
)


class Video:
    def __init__(self):
        self.changed = threading.Condition()
        self.frame: bytes | None = None
        self.watchers = 0
        self._renderer = None
        self._camera = None
        self._next = 0.0

    def open(self, world) -> None:
        """Start rendering `world`'s scene, which the world itself already renders for the
        agent's cameras: this one only needs a bigger picture."""
        model = world.model
        model.vis.global_.offwidth = max(model.vis.global_.offwidth, WIDTH)
        model.vis.global_.offheight = max(model.vis.global_.offheight, HEIGHT)
        self._renderer = mujoco.Renderer(model, HEIGHT, WIDTH)
        for flag in BARE:
            self._renderer.scene.flags[flag] = False
        camera = mujoco.MjvCamera()
        camera.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        camera.trackbodyid = model.body(world.body.pelvis).id
        camera.distance, camera.azimuth, camera.elevation = DISTANCE, AZIMUTH, ELEVATION
        self._camera = camera
        self._next = 0.0
        with self.changed:
            self.frame = None  # the last world's: a page must not see it as this one's

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
        self._renderer = None

    def keep_up(self, world) -> None:
        """Render a frame if one is due and someone is watching."""
        if self._renderer is None or not self.watchers or time.perf_counter() < self._next:
            return
        self._next = time.perf_counter() + 1 / FPS
        self._renderer.update_scene(world.data, self._camera)
        buffer = io.BytesIO()
        Image.fromarray(self._renderer.render()).save(buffer, format="JPEG", quality=JPEG_QUALITY)
        with self.changed:
            self.frame = buffer.getvalue()
            self.changed.notify_all()

    def watch(self, change: int) -> None:
        with self.changed:
            self.watchers += change

    def next(self, last: bytes | None, timeout: float = 1.0) -> bytes | None:
        """The newest frame once it differs from `last`, or None after `timeout`."""
        with self.changed:
            if self.changed.wait_for(lambda: self.frame is not None and self.frame is not last, timeout):
                return self.frame
        return None
