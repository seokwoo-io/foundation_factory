"""fm-serve command line."""
from __future__ import annotations

import json
from typing import Optional

import typer

from .registry import ModelRegistry
from .settings import load_settings
from .weights import WeightStore

app = typer.Typer(add_completion=False, no_args_is_help=True, help="Agent-facing Model Execution Plane")


def _registry() -> ModelRegistry:
    registry = ModelRegistry(load_settings())
    for path, err in registry.errors.items():
        typer.secho(f"invalid manifest {path}: {err}", fg="red", err=True)
    return registry


def _kv(pairs: list[str], what: str) -> dict:
    out = {}
    for pair in pairs:
        key, sep, value = pair.partition("=")
        if not sep:
            raise typer.BadParameter(f"{what} must be key=value, got '{pair}'")
        try:
            out[key] = json.loads(value)
        except json.JSONDecodeError:
            out[key] = value
    return out


@app.command("list")
def list_models() -> None:
    """List registered models and whether their weights are downloaded."""
    registry = _registry()
    store = WeightStore(registry.settings)
    typer.echo(f"{'ID':<14}{'CATEGORY':<16}{'VARIANT':<28}{'GPU MB':>8}  {'WEIGHTS':<9}TASKS")
    for m in registry.list(include_disabled=True):
        for name in m.variants or {None: None}:
            r = m.resolve(name)
            status = store.status(r)
            present = "-" if not status else "yes" if all(w["present"] for w in status.values()) else "no"
            if any(w["gated"] for w in status.values()) and present == "no":
                present = "no(gated)"
            flag = "" if m.enabled else " [disabled]"
            star = "*" if name and name == m.default_variant else ""
            typer.echo(f"{m.id:<14}{m.category.value:<16}{(name or '-') + star:<28}"
                       f"{r.resources.gpu.memory_mb:>8}  {present:<9}{','.join(r.tasks)}{flag}")


@app.command()
def show(model: str) -> None:
    """Print a model's manifest (after configs/models overrides)."""
    m = _registry().get(model)
    typer.echo(json.dumps(m.model_dump(mode="json", exclude_none=True), indent=2))


@app.command()
def validate() -> None:
    """Validate every manifest and adapter directory."""
    registry = _registry()
    for m in registry.list(include_disabled=True):
        problems = []
        for rel in (m.runtime.dockerfile, m.runtime.requirements):
            if rel and not (registry.settings.repo_root / rel).is_file():
                problems.append(f"missing {rel}")
        typer.echo(f"{'FAIL' if problems else 'ok':<5}{m.id}  {'; '.join(problems)}")
    if registry.errors:
        raise typer.Exit(1)


@app.command()
def download(
    models: list[str] = typer.Argument(None, help="model ids (default: all enabled)"),
    variant: Optional[str] = typer.Option(None, help="variant (default: the model's default variant)"),
    all_variants: bool = typer.Option(False, "--all-variants"),
    force: bool = typer.Option(False),
    dry_run: bool = typer.Option(False, "--dry-run", help="show what would be fetched"),
) -> None:
    """Fetch weights from external storage into the weights directory."""
    registry = _registry()
    registry.settings.ensure_dirs()
    store = WeightStore(registry.settings)
    failed = []
    for model_id in models or [m.id for m in registry.list()]:
        m = registry.get(model_id)
        names = list(m.variants) if all_variants and m.variants else [variant]
        for name in names:
            resolved = m.resolve(name)
            try:
                store.ensure(resolved, force=force, dry_run=dry_run)
                typer.echo(f"[{resolved.key}] {'dry run' if dry_run else 'ok'}")
            except Exception as exc:  # keep going with the other models
                typer.secho(f"[{resolved.key}] FAILED: {exc}", fg="red", err=True)
                failed.append(resolved.key)
    if failed:
        raise typer.Exit(1)


@app.command("import-weights")
def import_weights(
    model: str,
    src: str = typer.Argument(..., help="directory holding the files, laid out as in the Hub repo"),
    weight: str = typer.Option("main", help="weight name in the manifest"),
    variant: Optional[str] = typer.Option(None),
    move: bool = typer.Option(False, "--move", help="delete the source files after a verified copy"),
) -> None:
    """Register Hugging Face weight files you downloaded yourself (e.g. from a gated repo)."""
    from pathlib import Path

    registry = _registry()
    registry.settings.ensure_dirs()
    try:
        dest = WeightStore(registry.settings).import_files(
            registry.resolve(model, variant), weight, Path(src).resolve(), move=move)
    except (KeyError, RuntimeError) as exc:
        typer.secho(str(exc.args[0] if exc.args else exc), fg="red", err=True)
        raise typer.Exit(1)
    typer.echo(f"{model}/{weight}: imported into {dest}")


@app.command()
def build(model: str, rebuild: bool = typer.Option(False)) -> None:
    """Build the model's sandbox (docker image or venv)."""
    from .sandbox import make_backend

    registry = _registry()
    registry.settings.ensure_dirs()
    backend = make_backend(registry.settings)
    backend.prepare(registry.get(model), rebuild=rebuild)
    typer.echo(f"{model}: {backend.name} sandbox ready")


@app.command()
def gpus() -> None:
    """Show GPUs as the scheduler sees them."""
    from .scheduler import Scheduler, make_inventory

    settings = load_settings()
    typer.echo(json.dumps(Scheduler(make_inventory(settings.gpu), settings.gpu).describe(), indent=2))


@app.command()
def run(
    model: str,
    task: str,
    input: list[str] = typer.Option([], "--input", "-i", help="key=value (value parsed as JSON when possible)"),
    param: list[str] = typer.Option([], "--param", "-p", help="key=value"),
    variant: Optional[str] = typer.Option(None),
) -> None:
    """One-shot: load the model, run one request, unload, print the response."""
    from .runtime import ModelRuntime

    runtime = ModelRuntime(load_settings())
    try:
        result = runtime.predict(model, task, _kv(input, "--input"), _kv(param, "--param"), variant, keep_alive_s=0)
        typer.echo(json.dumps(result, indent=2))
    except (KeyError, ValueError, RuntimeError) as exc:  # unknown model, bad request, model failure
        message = exc.args[0] if isinstance(exc, KeyError) and exc.args else str(exc)
        typer.secho(f"{type(exc).__name__}: {message}", fg="red", err=True)
        raise typer.Exit(1)
    finally:
        runtime.shutdown()


@app.command()
def serve(host: Optional[str] = typer.Option(None), port: Optional[int] = typer.Option(None)) -> None:
    """Start the HTTP API."""
    import uvicorn

    from .api import create_app

    settings = load_settings()
    uvicorn.run(create_app(settings), host=host or settings.api_host, port=port or settings.api_port)


if __name__ == "__main__":
    app()
