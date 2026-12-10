"""The execution plane: sandboxes + the tool dispatcher (where the agent's actions happen)."""

from lra.execution.dispatcher import AllowListDispatcher
from lra.execution.sandbox_local import LocalSandbox

# DockerSandbox is intentionally NOT imported here (it requires the `docker` extra); import it
# directly from lra.execution.sandbox_docker when the sandbox extra is installed, or go through
# ``lra.execution.factory.build_sandbox`` which applies the isolation policy.

__all__ = ["AllowListDispatcher", "LocalSandbox"]
