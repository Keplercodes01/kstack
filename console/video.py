"""The console's video: a camera that follows the robot, like the viewer's, as JPEGs.

It renders on the main thread with the world, and only while a page is watching.
The view is bare, as in kstack's viewer: no shadows, reflections, sky or haze.
"""

import io
import math
import threading
import time

import mujoco
from PIL import Image

FPS = 30
WIDTH, HEIGHT = 960, 540
JPEG_QUALITY = 80
DISTANCE, AZIMUTH, ELEVATION = 3.8, -150.0, -20.0  # from the robot's front left, a little above
VIEWS = 8  # directions to look from, all the way round; 0 is AZIMUTH, each next one 45 degrees counterclockwise
TURN = 0.2  # how much of what is left of a turn each frame makes: about half a second in all
ZOOM_STEP = 1.25  # how many times closer each + brings the camera
ZOOM_OUT, ZOOM_IN = -5, 5  # steps from DISTANCE: 11.6 m to 1.2 m away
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
        self._azimuth = AZIMUTH  # where it is turning to; kept from world to world
        self._heading = 0.0  # the way the robot faced at the start of this world
        self._zoom = 0  # steps closer than DISTANCE; kept from world to world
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
        w, _, _, z = model.body_quat[camera.trackbodyid]
        self._heading = math.degrees(2 * math.atan2(z, w))  # the views are named from how the robot starts
        camera.azimuth, camera.elevation = self._azimuth + self._heading, ELEVATION
        self._camera = camera
        self.zoom(0)
        self._next = 0.0
        with self.changed:
            self.frame = None  # the last world's: a page must not see it as this one's

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
        self._renderer = None

    def zoom(self, by: int) -> None:
        """Move the camera `by` steps closer, or away if negative, as far as it goes."""
        self._zoom = max(ZOOM_OUT, min(ZOOM_IN, self._zoom + by))
        self._camera.distance = DISTANCE / ZOOM_STEP**self._zoom

    def look_from(self, view: int) -> None:
        """Swing the camera round the robot to one of the VIEWS, the shorter way."""
        self._azimuth = AZIMUTH + view * 360 / VIEWS

    def keep_up(self, world) -> None:
        """Render a frame if one is due and someone is watching."""
        if self._renderer is None or not self.watchers or time.perf_counter() < self._next:
            return
        self._next = time.perf_counter() + 1 / FPS
        left = (self._azimuth + self._heading - self._camera.azimuth + 180) % 360 - 180
        self._camera.azimuth += left * TURN if abs(left) > 0.1 else left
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
