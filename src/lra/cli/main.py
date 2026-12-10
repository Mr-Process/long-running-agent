"""``lra`` command-line entry point.

Commands are added as the planes land. For now this exposes ``version`` and ``config``,
which are enough to confirm the package installs and configures correctly at $0.
"""

from __future__ import annotations

import typer

from lra import __version__
from lra.config import get_settings

app = typer.Typer(
    help="LRA — a durable, self-improving agent organization for long-horizon software missions.",
    no_args_is_help=True,
    add_completion=False,
)


@app.command()
def version() -> None:
    """Print the installed LRA version."""
    typer.echo(f"lra {__version__}")


@app.command()
def config() -> None:
    """Show the resolved runtime configuration (secrets redacted)."""
    settings = get_settings()
    redacted = {"openai_api_key", "anthropic_api_key", "langfuse_secret_key", "postgres_dsn"}
    for key, value in settings.model_dump().items():
        shown = "***" if key in redacted and value else value
        typer.echo(f"{key} = {shown}")


@app.command(name="run-local")
def run_local(
    title: str = typer.Option(..., help="Mission title."),
    item: list[str] = typer.Option(
        ..., "--item", help="A checklist item description (repeatable)."
    ),
    workdir: str = typer.Option(
        ".lra/workspaces/local", help="Workspace dir (becomes a git repo)."
    ),
    description: str = typer.Option("", help="Mission description."),
    insecure_local: bool = typer.Option(
        False,
        "--insecure-local",
        help="Run model-generated commands on THIS host instead of in a container. Dangerous.",
    ),
    allow_egress: bool = typer.Option(
        False,
        "--allow-egress",
        help="Give the sandbox network access and permit egress tools (default: none).",
    ),
) -> None:
    """Run a mission locally (no Temporal) until complete / blocked / over-budget."""
    import asyncio

    from lra.agent.runner import run_mission_local
    from lra.contracts.state import Checklist, ChecklistItem

    checklist = Checklist(
        items=[ChecklistItem(id=f"{i + 1:02d}", description=desc) for i, desc in enumerate(item)]
    )
    summary = asyncio.run(
        run_mission_local(
            workdir=workdir,
            title=title,
            description=description,
            checklist=checklist,
            allow_insecure_local=insecure_local,
            allow_egress=allow_egress,
        )
    )
    typer.echo(f"mission {summary.mission_id}: {summary.stopped_reason}")
    typer.echo(
        f"items {summary.items_done}/{summary.items_total}  "
        f"cycles {summary.cycles}  cost ${summary.total_usd:.4f}"
    )
    typer.echo(f"head {summary.head_sha or '(none)'}")


@app.command()
def mission(
    task: str = typer.Option(
        ..., help="The mission / task description (the Planner decomposes it)."
    ),
    title: str = typer.Option("mission", help="Mission title."),
    workdir: str = typer.Option(
        ".lra/workspaces/mission", help="Workspace dir (becomes a git repo)."
    ),
    insecure_local: bool = typer.Option(
        False,
        "--insecure-local",
        help="Run model-generated commands on THIS host instead of in a container. Dangerous.",
    ),
    allow_egress: bool = typer.Option(
        False,
        "--allow-egress",
        help="Give the sandbox network access and permit egress tools (default: none).",
    ),
) -> None:
    """Plan a task into a checklist, then run it locally to completion."""
    import asyncio

    from lra.agent.runner import plan_and_run_local

    summary = asyncio.run(
        plan_and_run_local(
            workdir=workdir,
            title=title,
            task=task,
            allow_insecure_local=insecure_local,
            allow_egress=allow_egress,
        )
    )
    typer.echo(f"mission {summary.mission_id}: {summary.stopped_reason}")
    typer.echo(
        f"items {summary.items_done}/{summary.items_total}  "
        f"cycles {summary.cycles}  cost ${summary.total_usd:.4f}"
    )


@app.command()
def orchestrate(
    task: str = typer.Option(..., help="The mission / task description."),
    title: str = typer.Option("mission", help="Mission title."),
    workdir: str = typer.Option(".lra/workspaces/org", help="Workspace dir (becomes a git repo)."),
    insecure_local: bool = typer.Option(
        False,
        "--insecure-local",
        help="Run model-generated commands on THIS host instead of in a container. Dangerous.",
    ),
    allow_egress: bool = typer.Option(
        False,
        "--allow-egress",
        help="Give the sandbox network access and permit egress tools (default: none).",
    ),
) -> None:
    """Plan, then run the FULL multi-agent org (research fan-out + Lead + review) locally."""
    import asyncio

    from lra.agent.runner import MissionSummary
    from lra.agents.orchestrator import Orchestrator
    from lra.agents.planner import Planner
    from lra.model import build_provider

    async def _run() -> MissionSummary:
        checklist = await Planner(build_provider()).plan(title=title, description=task)
        return await Orchestrator().run_mission(
            workdir=workdir,
            title=title,
            description=task,
            checklist=checklist,
            allow_insecure_local=insecure_local,
            allow_egress=allow_egress,
        )

    summary = asyncio.run(_run())
    typer.echo(f"mission: {summary.stopped_reason}")
    typer.echo(f"items {summary.items_done}/{summary.items_total}  cycles {summary.cycles}")


@app.command()
def worker() -> None:
    """Run a Temporal worker that serves missions (requires a Temporal server)."""
    import asyncio

    from lra.durable.worker import run_worker

    asyncio.run(run_worker())


@app.command(name="mission-start")
def mission_start(
    task: str = typer.Option(..., help="The mission / task description."),
    title: str = typer.Option("mission", help="Mission title."),
    workdir: str = typer.Option(
        ".lra/workspaces/durable", help="Workspace dir (becomes a git repo)."
    ),
) -> None:
    """Plan + initialize the anchor, then start a durable MissionWorkflow on Temporal."""
    import asyncio

    from lra.agents.planner import Planner
    from lra.config import get_settings
    from lra.durable.types import MissionInput
    from lra.durable.worker import connect_client
    from lra.durable.workflows import MissionWorkflow
    from lra.ids import new_id
    from lra.model import build_provider
    from lra.state.mission_anchor import GitMissionAnchor

    async def _run() -> str:
        settings = get_settings()
        checklist = await Planner(build_provider()).plan(title=title, description=task)
        anchor = GitMissionAnchor(workdir)
        await anchor.initialize(title=title, description=task, items=checklist)
        client = await connect_client(settings)
        mission_id = new_id("mission")
        await client.start_workflow(
            MissionWorkflow.run,
            MissionInput(mission_id=mission_id, workdir=workdir),
            id=f"mission:{mission_id}",
            task_queue=settings.task_queue,
        )
        return mission_id

    mission_id = asyncio.run(_run())
    typer.echo(f"started mission {mission_id} (workflow id: mission:{mission_id})")


@app.command(name="mission-status")
def mission_status(mission_id: str = typer.Argument(..., help="Mission id.")) -> None:
    """Query a running mission's status + cycle count (works mid-run and after completion)."""
    import asyncio

    from lra.config import get_settings
    from lra.durable.signals import QUERY_CYCLES, QUERY_STATUS
    from lra.durable.worker import connect_client

    async def _run() -> str:
        client = await connect_client(get_settings())
        handle = client.get_workflow_handle(f"mission:{mission_id}")
        status = await handle.query(QUERY_STATUS)
        cycles = await handle.query(QUERY_CYCLES)
        return f"status={status} cycles={cycles}"

    typer.echo(asyncio.run(_run()))


@app.command(name="mission-approve")
def mission_approve(
    mission_id: str = typer.Argument(..., help="Mission id."),
    decision: str = typer.Option("approve", help="approve | reject | abort"),
) -> None:
    """Resolve an open HITL gate on a mission with a human decision."""
    import asyncio

    from lra.config import get_settings
    from lra.durable.signals import SIGNAL_HUMAN_DECISION
    from lra.durable.worker import connect_client

    async def _run() -> None:
        client = await connect_client(get_settings())
        handle = client.get_workflow_handle(f"mission:{mission_id}")
        await handle.signal(SIGNAL_HUMAN_DECISION, decision)

    asyncio.run(_run())
    typer.echo(f"sent decision '{decision}' to mission {mission_id}")


@app.command(name="mission-abort")
def mission_abort(mission_id: str = typer.Argument(..., help="Mission id.")) -> None:
    """Cancel a running mission workflow."""
    import asyncio

    from lra.config import get_settings
    from lra.durable.worker import connect_client

    async def _run() -> None:
        client = await connect_client(get_settings())
        handle = client.get_workflow_handle(f"mission:{mission_id}")
        await handle.cancel()

    asyncio.run(_run())
    typer.echo(f"cancelled mission {mission_id}")


if __name__ == "__main__":
    app()
