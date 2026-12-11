"""The simjam-test service: reset the scene, run the task once, report the result.

Judges and the Sim Jam check script send this service three DoCommands:

    {"command": "reset"}   -> {"reset": true}
    {"command": "run"}     -> {"passed": true, "summary": "<one line>", "metrics": {...}}
    {"command": "status"}  -> the last run's result

Write your task in `run_task`, and anything your scene needs before a run in
`reset`. Add attributes and dependencies as your scene needs them.
"""

import time
from typing import ClassVar, Mapping, Optional, Sequence, Tuple

from typing_extensions import Self
from viam.components.generic import Generic as GenericComponent
from viam.logging import getLogger
from viam.proto.app.robot import ComponentConfig
from viam.proto.common import ResourceName
from viam.resource.base import ResourceBase
from viam.resource.easy_resource import EasyResource
from viam.resource.types import Model, ModelFamily
from viam.services.generic import Generic
from viam.utils import ValueTypes, struct_to_dict

LOGGER = getLogger(__name__)


class SimJamTest(Generic, EasyResource):
    # The middle part is your module's name. scripts/rename.py sets it here, in meta.json and in the machine configs.
    MODEL: ClassVar[Model] = Model(ModelFamily("hackathons", "gravity-swap"), "simjam-test")

    world: GenericComponent
    last_result: Optional[dict] = None

    @classmethod
    def new(cls, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]) -> Self:
        resource = super().new(config, dependencies)
        resource.reconfigure(config, dependencies)
        return resource

    @classmethod
    def validate_config(cls, config: ComponentConfig) -> Tuple[Sequence[str], Sequence[str]]:
        """Check the attributes and return the names of the resources this service depends on.

        viam-server starts the required dependencies first and passes them to
        `new` and `reconfigure`. TODO: add your arm, gripper, camera, ...
        """
        attrs = struct_to_dict(config.attributes)
        world = str(attrs.get("world", "sim-world"))
        return [world], []

    def reconfigure(self, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]) -> None:
        attrs = struct_to_dict(config.attributes)
        world = str(attrs.get("world", "sim-world"))
        self.world = dependencies[GenericComponent.get_resource_name(world)]
        # TODO: read your other attributes and dependencies here.

    async def reset(self) -> dict:
        """Put the scene back to its starting state."""
        # The world's own reset sends arms home and props back to their spawn poses.
        await self.world.do_command({"command": "reset"})
        self.last_result = None
        # TODO: anything else your scene needs before a run.
        return {"reset": True}

    async def run_task(self) -> dict:
        """Your task: drive the robot once, then decide whether it passed.

        Return {"passed": bool, "summary": "<one line>", "metrics": {...}}.
        `run` adds the run time to metrics, so you don't need to time it.
        As shipped it moves nothing.
        """
        # TODO: drive the robot, then measure the result.
        return {"passed": False, "summary": "TODO: write your task in run_task", "metrics": {}}

    async def run(self) -> dict:
        """Run the task once, time it, and keep the result for `status`."""
        start = time.monotonic()
        try:
            result = await self.run_task()
        except Exception as e:
            LOGGER.exception("run_task failed")
            result = {"passed": False, "summary": f"run_task raised {type(e).__name__}: {e}", "metrics": {}}
        result.setdefault("metrics", {})["run_time_s"] = round(time.monotonic() - start, 2)
        self.last_result = result
        return result

    async def status(self) -> dict:
        """The result of the last run."""
        return self.last_result or {"passed": None, "summary": "no run yet", "metrics": {}}

    async def do_command(
        self,
        command: Mapping[str, ValueTypes],
        *,
        timeout: Optional[float] = None,
        **kwargs,
    ) -> Mapping[str, ValueTypes]:
        cmd = command.get("command")
        if cmd == "reset":
            return await self.reset()
        if cmd == "run":
            return await self.run()
        if cmd == "status":
            return await self.status()
        raise ValueError(f"Unknown command {cmd!r}. Use reset, run or status.")
