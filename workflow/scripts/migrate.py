"""Migrate realisations to a new defaults version.

Each realisation is migrated in memory and written at most once, after
the user has approved the changes. A realisation in an older realisation
format is first brought up to the current format (see `_migrate_format`).
Missing keys are filled in, values that differ from the new defaults can
be updated key by key, unknown keys can be trimmed, and every section
present in the realisation is checked against its schema.
"""

import copy
import dataclasses
import difflib
import functools
import inspect
import json
import os
import re
import shutil
import sys
import tempfile
from collections import Counter, defaultdict
from collections.abc import Iterator
from enum import Enum, auto
from pathlib import Path
from typing import Annotated, Any, TypeGuard

import parse
import pyproj
import questionary
import schema
import typer
from rich.console import Console, RenderableType
from rich.padding import Padding
from rich.text import Text

from qcore import cli
from workflow import crs, realisations, sw4, utils
from workflow.defaults import DefaultsVersion
from workflow.realisations import Seeds
from workflow.schemas import REALISATION_FORMAT_VERSION

app = typer.Typer()
copy_app = typer.Typer()
clone_app = typer.Typer()
_console = Console()


# Every use site refers to a RealisationConfiguration *subclass* (the classes
# returned by realisation_configurations), not an instance of one.
type _ConfigType = type[realisations.RealisationConfiguration]
type KeyPath = tuple[str, ...]


def _is_realisation_configuration(cls: object) -> TypeGuard[_ConfigType]:
    """Returns True if the class is a realisation configuration with a section."""
    return (
        inspect.isclass(cls)
        and issubclass(cls, realisations.RealisationConfiguration)
        and hasattr(cls, "_config_key")
    )


def _realisation_configurations() -> list[_ConfigType]:
    """Return a list of all realisation configurations."""
    return [
        cls
        for name, cls in inspect.getmembers(realisations)
        if _is_realisation_configuration(cls)
    ]


def _loadable_defaults(
    configurations: list[_ConfigType], defaults: DefaultsVersion
) -> dict[_ConfigType, realisations.RealisationConfiguration]:
    """Filter a list of realisation configurations for those with loadable defaults."""
    config_defaults: dict[_ConfigType, realisations.RealisationConfiguration] = {}
    for config in configurations:
        if not _is_realisation_configuration(config):
            raise TypeError(
                f"{config=} should be a subclass of realisations.RealisationConfiguration"
            )
        else:
            try:
                default_config = config.read_from_defaults(defaults)
                config_defaults[config] = default_config
            except realisations.RealisationParseError:
                continue
    return config_defaults


@functools.cache
def _default_sections(defaults_version: DefaultsVersion) -> dict[str, Any]:
    """Return the defaults for a version as they would be written to a realisation."""
    defaults = _loadable_defaults(_realisation_configurations(), defaults_version)
    return {
        config._config_key: json.loads(
            json.dumps(default.to_dict(), default=realisations.path_serialiser)
        )
        for config, default in defaults.items()
    }


class Response(Enum):
    """Enum for response to prompts asked of user."""

    YES = auto()
    """Accept this change once."""
    NO = auto()
    """Reject this change once."""
    ALWAYS = auto()
    """(A)lways accept this change."""
    NEVER = auto()
    """(N)ever accept this change."""
    SELECT = auto()
    """Select which keys to migrate."""


class Action(Enum):
    """Migration actions that can be taken on realisation configuration."""

    FILL = auto()
    """Add keys that are missing from the realisation."""
    UPDATE = auto()
    """Update values that differ from the new defaults."""
    TRIM = auto()
    """Remove keys the schema does not recognise."""
    WRITE = auto()
    """Write the migrated realisation to disk."""


class PromptUnavailableError(Exception):
    """Raised when a question needs an answer but there is no terminal to ask."""


def _yes_no_always_prompt(raw_prompt: str, allow_select: bool = False) -> Response:
    """Prompt user for a decision, handling y, n, !, N and optionally s."""
    options = "y/n/!/N/s" if allow_select else "y/n/!/N"
    prompt = f"{raw_prompt} ({options}): "
    response_map = {
        "N": Response.NEVER,
        "!": Response.ALWAYS,
        "A": Response.ALWAYS,
        "y": Response.YES,
        "n": Response.NO,
    }
    help_text = "y = yes, n = no, ! = yes to this question from now on, N = no to this question from now on"
    if allow_select:
        response_map["s"] = Response.SELECT
        help_text += ", s = choose which keys"
    while True:
        try:
            raw_response = input(prompt).strip()
        except EOFError as e:
            raise PromptUnavailableError(
                "No answer to prompt; rerun with --yes or --check to migrate without prompts."
            ) from e
        if raw_response in response_map:
            return response_map[raw_response]
        _console.print(help_text)


def _select_keys(
    question: str, options: list[tuple[KeyPath, str]], ticks: dict[KeyPath, bool]
) -> dict[KeyPath, bool]:
    """Let the user tick which keys to change, with the arrow keys and space."""

    choices = [
        questionary.Choice(label, value=path, checked=ticks[path])
        for path, label in options
    ]
    chosen = questionary.checkbox(
        question,
        choices=choices,
        instruction="(● migrate, ○ keep; space: toggle, a: toggle all, enter: done)",
    ).unsafe_ask()
    return {path: path in chosen for path, _ in options}


def _confirm_selection() -> Response:
    """Ask whether to apply the keys just selected."""

    choices = [
        questionary.Choice("Yes (ask again next time)", value=Response.YES),
        questionary.Choice("No (back to the question)", value=Response.NO),
        questionary.Choice(
            "Always (apply this selection from now on)", value=Response.ALWAYS
        ),
    ]
    return questionary.select("Apply changes?", choices=choices).unsafe_ask()


class Prompter:
    """Ask migration questions, remembering "always" and "never" answers.

    Each question comes with details explaining it, which are printed
    only when the question is not answered from an earlier answer.

    Parameters
    ----------
    assume_yes : bool
        If True, answer every question without prompting. Every action
        is accepted except `Action.UPDATE`, which is accepted only if
        ``overwrite`` is set, so existing values are kept by default.
    overwrite : bool
        With ``assume_yes``, update values that differ from the new
        defaults.
    """

    def __init__(self, assume_yes: bool = False, overwrite: bool = False) -> None:
        """Ask migration questions, remembering "always" and "never" answers.

        Parameters
        ----------
        assume_yes : bool
            If True, answer every question without prompting. Every action
            is accepted except `Action.UPDATE`, which is accepted only if
            ``overwrite`` is set, so existing values are kept by default.
        overwrite : bool
            With ``assume_yes``, update values that differ from the new
            defaults.
        """

        self.assume_yes = assume_yes
        self.overwrite = overwrite
        self.remembered: dict[tuple[str | None, Action], Response] = {}
        self.selections: dict[tuple[str, Action], dict[KeyPath, bool]] = {}

    def _preset(self, key: str | None, action: Action) -> Response | None:
        response = self.remembered.get((key, action))
        if response is None and self.assume_yes:
            keep = action is Action.UPDATE and not self.overwrite
            response = Response.NEVER if keep else Response.ALWAYS
        return response

    def _settle(self, key: str | None, action: Action, response: Response) -> bool:
        if response in (Response.ALWAYS, Response.NEVER):
            self.remembered[(key, action)] = response
        return response in (Response.YES, Response.ALWAYS)

    def _explain(
        self, key: str | None, action: Action, details: list[RenderableType]
    ) -> None:
        if (key, action) not in self.remembered:
            for line in details:
                _console.print(line)

    def ask(
        self,
        question: str,
        action: Action,
        key: str | None = None,
        details: list[RenderableType] | None = None,
    ) -> bool:
        """Ask a question, or answer it from a remembered response.

        Parameters
        ----------
        question : str
            Question to ask.
        action : Action
            Action the question asks about.
        key : str | None
            Configuration key the question is about. Remembered
            answers apply to the same action on the same key.
        details : list[RenderableType] | None
            Lines explaining the question.

        Returns
        -------
        bool
            True if the action should be taken.
        """
        self._explain(key, action, details or [])
        response = self._preset(key, action) or _yes_no_always_prompt(question)
        return self._settle(key, action, response)

    def choose(
        self,
        question: str,
        action: Action,
        key: str,
        options: list[tuple[KeyPath, str]],
        details: list[RenderableType],
    ) -> list[KeyPath]:
        """Ask which of several keys an action applies to.

        As well as the answers `ask` accepts, the user can pick keys
        from a list. A remembered selection is reused only when it
        covers every key; otherwise the question is asked again.

        Parameters
        ----------
        question : str
            Question to ask.
        action : Action
            Action the question asks about.
        key : str
            Configuration key the question is about.
        options : list[tuple[KeyPath, str]]
            Keys the action could apply to, each with a plain text
            description of its change.
        details : list[RenderableType]
            Lines explaining the question.

        Returns
        -------
        list[KeyPath]
            The keys to apply the action to.
        """
        paths = [path for path, _ in options]
        preset = self._preset(key, action)
        selection = self.selections.get((key, action))
        if preset is None and selection is not None and selection.keys() >= set(paths):
            return [path for path in paths if selection[path]]

        self._explain(key, action, details)
        if preset is not None:
            return paths if self._settle(key, action, preset) else []

        ticks = dict.fromkeys(paths, True)
        while True:
            response = _yes_no_always_prompt(
                question, allow_select=sys.stdin.isatty()
            )  # sys.stdin.isatty() == True if user is in a standard terminal
            if response is not Response.SELECT:
                return paths if self._settle(key, action, response) else []
            ticks = _select_keys(question, options, ticks)
            confirmation = _confirm_selection()
            if confirmation is Response.NO:
                continue
            if confirmation is Response.ALWAYS:
                self.selections[(key, action)] = ticks
            return [path for path in paths if ticks[path]]


# TODO: Python 3.15 introduces a sentinel object, which should replace this when
# available.
#
# _MISSING = sentinel("missing")
#
# Missing is a sentinel value that _get_path can use
# to distinguish a missing value from a null entry in a realisation (which does
# happen). Because _MISSING is `object()`, we can test for missing values using
# `value is _MISSING` which returns true only if _get_path could not lookup a
# path.
_MISSING = object()


def _get_path(data: Any, path: KeyPath) -> Any:
    """Look up a nested key, returning a sentinel if it is not present."""
    for key in path:
        if not isinstance(data, dict) or key not in data:
            return _MISSING
        data = data[key]
    return data


def _set_path(data: dict[str, Any], path: KeyPath, value: Any) -> None:
    """Set a nested key, creating (or replacing non-dict) parents as needed."""
    for key in path[:-1]:
        if not isinstance(data.get(key), dict):
            data[key] = {}
        data = data[key]
    data[path[-1]] = copy.deepcopy(value)


def _remove_path(data: Any, path: KeyPath) -> bool:
    """Remove a nested key."""
    parent = _get_path(data, path[:-1])
    if not isinstance(parent, dict) or path[-1] not in parent:
        return False
    del parent[path[-1]]
    return True


def _leaf_paths(data: dict[str, Any], prefix: KeyPath = ()) -> Iterator[KeyPath]:
    """Yield the paths to every non-dictionary value in nested dictionaries."""
    for key, value in data.items():
        if isinstance(value, dict) and value:
            yield from _leaf_paths(value, (*prefix, key))
        else:
            yield (*prefix, key)


def _dotted(paths: list[KeyPath]) -> str:
    """Format key paths for display."""
    return ", ".join(".".join(path) for path in paths)


def _compare_section(
    current: Any, new_defaults: dict[str, Any]
) -> tuple[list[KeyPath], list[KeyPath]]:
    """Find how a section differs from the new defaults.

    Parameters
    ----------
    current : Any
        The section in the realisation.
    new_defaults : dict[str, Any]
        The section in the defaults being migrated to.

    Returns
    -------
    list[KeyPath]
        Keys present in the new defaults but not in the realisation.
    list[KeyPath]
        Keys whose value differs from the new defaults.
    """
    missing, different = [], []
    for path in _leaf_paths(new_defaults):
        value = _get_path(current, path)
        # NOTE: See the comment describing the _MISSING sentinel.
        if value is _MISSING:
            missing.append(path)
        elif value != _get_path(new_defaults, path):
            different.append(path)
    return missing, different


def _describe_change(
    action: Action, path: KeyPath, current: Any, new_defaults: dict[str, Any]
) -> str:
    """Describe a proposed change to one key.

    Parameters
    ----------
    action : Action
        The action that would make the change.
    path : KeyPath
        Path to the key within the section.
    current : Any
        The section in the realisation.
    new_defaults : dict[str, Any]
        The section in the defaults being migrated to.

    Returns
    -------
    str
        The change, as plain text.
    """
    name = ".".join(path)
    new = _get_path(new_defaults, path)
    if action is Action.FILL:
        return f"+ {name} = {new!r}"
    old = _get_path(current, path)
    if isinstance(old, list) and isinstance(new, list):
        return f"{name}: list of {len(old)} -> list of {len(new)}"
    return f"{name}: {old!r} -> {new!r}"


# Plain ANSI colours, so the diff follows the terminal's own theme.
_DIFF_STYLES = {"-": "red", "+": "green"}


def _diff(current: Any, proposed: Any) -> RenderableType:
    """Show the lines of a section's JSON that a change would alter."""
    diff = difflib.unified_diff(
        # By dumping the json here we get a pretty-printed version of the diff
        # for free from difflib.
        json.dumps(current, indent=4).splitlines(),
        json.dumps(proposed, indent=4).splitlines(),
        n=2,
        lineterm="",
    )
    # Skip the ---/+++ file headers and the first hunk header, and mark
    # the gaps between later hunks.
    lines = [
        Text("...")
        if line.startswith("@@")
        else Text(line, _DIFF_STYLES.get(line[0], ""))
        for line in list(diff)[3:]
    ]
    return Padding(Text("\n").join(lines), (0, 0, 0, 4))


def _extract_error(name: str, error: schema.SchemaError) -> tuple[str, list[KeyPath]]:
    """Returns the formatted error string and the paths of any unknown keys.

    Parameters
    ----------
    name : str
        Name of configuration to parse.
    error : schema.SchemaError
        Schema error encountered.

    Returns
    -------
    str
        Human readable error message.
    list[KeyPath]
        Paths to unknown keys identified in the error, relative to
        the configuration section.
    """
    autos = [auto for auto in error.autos if isinstance(auto, str)]
    parents = tuple(
        match.group(1)
        for auto in autos
        if (match := re.match(r"^Key '(.*?)' error", auto))
    )
    location = ".".join((name, *parents))
    last_error = autos[-1] if autos else str(error)

    if match := re.match(r"^Wrong keys? (.*?) in \{", last_error):
        unknown_keys = re.findall(r"'(.*?)'", match.group(1))
        return (
            f"Unknown keys in {location}: [red]{', '.join(unknown_keys)}[/red]",
            [(*parents, key) for key in unknown_keys],
        )

    return f"Error in {location}: {last_error}", []


def _validate_section(
    config: _ConfigType, section: Any, prompter: Prompter, crs: pyproj.CRS | None = None
) -> tuple[list[str], list[str]]:
    """Check a section loads, offering to remove unknown keys until it does.

    Parameters
    ----------
    config : _ConfigType
        Configuration the section should load as.
    section : Any
        The section to check. Unknown keys are removed in place.
    prompter : _Prompter
        Asks whether to remove unknown keys.
    crs : pyproj.CRS, optional
        The realisation's CRS, which the sections with projected geometry
        (sources and domain) load in.

    Returns
    -------
    list[str]
        Descriptions of the changes made.
    list[str]
        Errors that stop the section from loading.
    """
    key = config._config_key
    changes = []
    while True:
        try:
            config.from_dict(copy.deepcopy(section), crs=crs)
            return changes, []
        except schema.SchemaError as schema_error:
            message, unknown_keys = _extract_error(key, schema_error)
            if not unknown_keys or not prompter.ask(
                f"  Remove {_dotted(unknown_keys)} from {key}?",
                Action.TRIM,
                key,
                [f"  {message}"],
            ):
                return changes, [message]
            # Every removal must succeed, or the loop would not make progress.
            if not all(_remove_path(section, path) for path in unknown_keys):
                return changes, [message]
            changes.append(f"{key}: removed {_dotted(unknown_keys)}")
        except Exception as error:  # noqa: BLE001
            return changes, [f"Error in {key}: {error}"]


# The questions asked for keys missing from a section, and for keys
# that differ from the new defaults, in the order they are asked.
_SECTION_QUESTIONS = [
    (Action.FILL, "Add missing keys to {key}?", "added"),
    (Action.UPDATE, "Update values in {key} to the defaults?", "updated"),
]


def _fill_section(
    key: str, data: dict[str, Any], new_section: dict[str, Any], prompter: Prompter
) -> list[str]:
    """Offer to bring a section of a realisation in line with the new defaults."""
    current = data.get(key, _MISSING)
    changes = []
    for paths, (action, question, verb) in zip(
        _compare_section(current, new_section), _SECTION_QUESTIONS, strict=True
    ):
        if not paths:
            continue
        options = [
            (path, _describe_change(action, path, current, new_section))
            for path in paths
        ]
        if current is _MISSING:
            details: list[RenderableType] = [
                Text(f"    + {key} (whole section)", "green")
            ]
        else:
            proposed = copy.deepcopy(current)
            for path in paths:
                _set_path(proposed, path, _get_path(new_section, path))
            details = [_diff(current, proposed)]
        chosen = prompter.choose(
            f"  {question.format(key=key)}", action, key, options, details
        )
        if not chosen:
            continue
        if current is _MISSING and len(chosen) == len(paths):
            changes.append(f"{key}: added from defaults")
        else:
            changes.append(f"{key}: {verb} {_dotted(chosen)}")
        if not isinstance(current, dict):
            current = data[key] = {}
        for path in chosen:
            _set_path(current, path, _get_path(new_section, path))
    return changes


class Status(Enum):
    """Outcome of migrating a realisation."""

    UNCHANGED = auto()
    WRITTEN = auto()
    NOT_WRITTEN = auto()
    """There were changes, but they were not written (declined or dry run)."""
    SKIPPED = auto()
    """The file is not a realisation."""


@dataclasses.dataclass
class MigrationResult:
    """The result of migrating one realisation in memory.

    Parameters
    ----------
    path : Path
        Path to the realisation.
    original : Any
        The realisation JSON as read from disk, or None if it could not be read.
    migrated : Any
        The realisation JSON after migration, or None if it was not migrated.
    changes : list[str]
        Human-readable descriptions of each change made during migration.
    errors : list[str]
        Errors encountered while migrating.
    status : _Status
        What happened to the realisation.
    """

    path: Path
    original: Any = None
    migrated: Any = None
    changes: list[str] = dataclasses.field(default_factory=list)
    errors: list[str] = dataclasses.field(default_factory=list)
    status: Status = Status.UNCHANGED

    @property
    def changed(self) -> bool:
        """Whether the migrated realisation differs from the original."""
        return self.migrated != self.original


_FORMAT_1_CRS = "EPSG:2193"
"""The CRS every realisation in format version 1 is in: the workflow assumed
NZTM2000 throughout before the CRS was stored."""


def _migrate_format(data: dict[str, Any]) -> list[str]:
    """Bring a realisation up to the current realisation format, in place.

    Version 1 to 2: the realisation gains its CRS, `metadata.crs`, which is
    EPSG:2193 (NZTM2000), the CRS version 1 assumed everywhere. The SW4
    `grid` command loses its projection parameters (`proj`, `ellps`,
    `lon_p` and so on), which `create-sw4-input` now derives from the CRS.

    The changes are not optional: without them the realisation does not
    load. They are written only with the rest of the migration, after
    approval.

    Parameters
    ----------
    data : dict[str, Any]
        The realisation. Its `metadata` section must be a dictionary.

    Returns
    -------
    list[str]
        Descriptions of the changes made.

    Raises
    ------
    ValueError
        If the realisation is in a format version this package does not know.
    """
    metadata = data["metadata"]
    version = metadata.get("version")
    if version == REALISATION_FORMAT_VERSION:
        return []
    if version != "1":
        raise ValueError(
            f"Unknown realisation format version {version!r}; this workflow reads"
            f" version {REALISATION_FORMAT_VERSION}."
        )
    changes = []
    if "crs" not in metadata:
        metadata["crs"] = _FORMAT_1_CRS
        changes.append(f"metadata: added crs {_FORMAT_1_CRS}")
    commands = data.get("sw4", {}).get("commands", [])
    for command in commands if isinstance(commands, list) else []:
        # A malformed command is left for the schema check to report.
        if not isinstance(command, dict) or command.get("name") != "grid":
            continue
        parameters = command.get("parameters")
        if not isinstance(parameters, dict):
            continue
        removed = {
            key: parameters.pop(key)
            for key in list(parameters)
            if key in sw4.GRID_PROJECTION_KEYS
        }
        if removed:
            changes.append(
                f"sw4: removed the grid projection {removed}, now derived from"
                f" metadata.crs ({metadata['crs']})"
            )
    metadata["version"] = REALISATION_FORMAT_VERSION
    changes.append(f"version: 1 -> {REALISATION_FORMAT_VERSION}")
    return changes


def _migrate(
    realisation: Path,
    defaults_version: DefaultsVersion,
    check_configs: list[_ConfigType],
    prompter: Prompter,
) -> MigrationResult:
    """Migrate a realisation to a new defaults version in memory."""
    result = MigrationResult(realisation)
    try:
        with open(realisation, encoding="utf-8") as f:
            result.original = json.load(f)
    except json.JSONDecodeError as error:
        result.errors.append(f"Invalid JSON: {error}")
        return result

    metadata = (
        result.original.get("metadata") if isinstance(result.original, dict) else None
    )
    if not isinstance(metadata, dict):
        result.status = Status.SKIPPED
        return result

    data = copy.deepcopy(result.original)
    result.migrated = data

    try:
        result.changes.extend(_migrate_format(data))
        realisation_crs = crs.parse_crs(data["metadata"]["crs"])
    except (ValueError, KeyError, TypeError) as error:
        result.errors.append(f"Error in metadata: {error}")
        realisation_crs = None

    old_version = metadata.get("defaults_version")
    new_defaults = _default_sections(defaults_version)

    if old_version != defaults_version:
        data["metadata"]["defaults_version"] = str(defaults_version)
        result.changes.append(f"defaults_version: {old_version} -> {defaults_version}")

    for config in check_configs:
        key = config._config_key
        if key in new_defaults:
            result.changes.extend(_fill_section(key, data, new_defaults[key], prompter))
        if key in data:
            changes, errors = _validate_section(
                config, data[key], prompter, realisation_crs
            )
            result.changes.extend(changes)
            result.errors.extend(errors)

    return result


def _write_json(path: Path, data: Any, backup: str | None) -> None:
    """Write JSON over a file in one step, optionally backing it up first."""
    if backup:
        shutil.copy2(path, path.with_suffix(path.suffix + backup))
    # Write next to the original and rename, so an interrupted write
    # never leaves a truncated file behind.
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False
    ) as f:
        json.dump(data, f, indent=4)
    shutil.copymode(path, f.name)
    os.replace(f.name, path)


def _find_realisations(paths: list[Path], glob: str) -> list[Path]:
    """Expand files and directories into a list of realisation files."""
    found: dict[Path, None] = {}
    for path in paths:
        if path.is_dir():
            found.update(dict.fromkeys(sorted(path.rglob(glob))))
        else:
            found[path] = None
    return list(found)


@cli.from_docstring(app, name="migrate")
def migrate_all(
    paths: Annotated[list[Path], typer.Argument(exists=True)],
    defaults_version: DefaultsVersion,
    glob: str = "*.json",
    backup: str | None = None,
    dry_run: bool = False,
    yes: Annotated[bool, typer.Option("--yes", "-y")] = False,
    check: bool = False,
    overwrite: bool = False,
) -> None:
    """Migrate realisations to a new defaults version.

    Missing keys are filled in, values that differ from the new
    defaults are updated, and unknown keys are removed, after asking.
    Answer s to choose which values to update. Each realisation is
    written once, after you approve its changes.
    Exits with status 1 if any realisation has errors, or with
    --check, if any realisation needs migrating.

    Parameters
    ----------
    paths : list[Path]
        Realisation files, or directories to search for realisations.
    defaults_version : DefaultsVersion
        Defaults version to migrate to.
    glob : str
        Glob pattern to look for realisations in directories.
    backup : str | None
        If given, backup the realisation file with named suffix before
        writing it. Equivalent to the ``-iext`` flag used in sed. Has
        no effect when combined with dry run.
    dry_run : bool
        If given, print instead of writing. Useful to check what would
        be migrated.
    yes : bool
        Accept every change without asking, except updating values
        that differ from the new defaults, which are kept unless
        --overwrite is given.
    check : bool
        Report what would change without asking or writing, and exit
        with status 1 if anything would. Useful in CI or batch jobs.
    overwrite : bool
        With --yes or --check, update values that differ from the new
        defaults instead of keeping them.

    Raises
    ------
    typer.BadParameter
        If both --yes and --check are given, or --overwrite is given
        without either.
    typer.Exit
        If any realisation has errors or, with --check, needs migrating.
    """
    if yes and check:
        raise typer.BadParameter("--yes and --check cannot be used together.")
    if overwrite and not (yes or check):
        raise typer.BadParameter("--overwrite needs --yes or --check.")
    dry_run = dry_run or check
    prompter = Prompter(assume_yes=yes or check, overwrite=overwrite)
    configs = _realisation_configurations()
    statuses: Counter[Status] = Counter()
    with_errors = 0
    listed: set[str] = set()

    try:
        for realisation in _find_realisations(paths, glob):
            # Soft wrap so long paths stay on one line and can be copy-pasted.
            _console.print(f"[bold blue]{realisation}[/bold blue]", soft_wrap=True)
            result = _migrate(realisation, defaults_version, configs, prompter)
            with_errors += bool(result.errors)
            for error in result.errors:
                _console.print(f"  [bold red]{error}[/bold red]")
            if result.status is Status.SKIPPED:
                _console.print("  Not a realisation (no metadata), skipping.")
            elif result.changed:
                new_changes = [c for c in result.changes if c not in listed]
                for change in new_changes:
                    _console.print(f"  {change}")
                listed.update(new_changes)
                if already_listed := len(result.changes) - len(new_changes):
                    _console.print(f"  {already_listed} changes listed above")
                if dry_run:
                    _console.print("  DRY RUN: not writing changes.")
                write = not dry_run and prompter.ask(
                    f"  Write changes to {realisation}?", Action.WRITE
                )
                if write:
                    _write_json(realisation, result.migrated, backup)
                result.status = Status.WRITTEN if write else Status.NOT_WRITTEN
            statuses[result.status] += 1
    except PromptUnavailableError as error:
        _console.print(f"[bold red]{error}[/bold red]")
        raise typer.Exit(code=2) from error

    _console.print(
        f"{statuses[Status.WRITTEN]} written, "
        f"{statuses[Status.NOT_WRITTEN]} with changes not written, "
        f"{statuses[Status.UNCHANGED]} unchanged, "
        f"{statuses[Status.SKIPPED]} skipped, "
        f"{with_errors} with errors."
    )
    if with_errors or (check and statuses[Status.NOT_WRITTEN]):
        raise typer.Exit(code=1)


@cli.from_docstring(copy_app)
def copy_configs(
    realisation_template: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
    realisation_directory: Annotated[
        Path, typer.Argument(exists=True, file_okay=False)
    ],
    configs: list[str] | None = None,
    backup: str | None = None,
    glob: str = "*.json",
) -> None:
    """Utility to copy blocks of configurations between a template and a directory of realisations.

    Realisation configurations can be partially specified, so that
    some values can be replaced without replacing all of the others.

    Parameters
    ----------
    realisation_template : Path
        Template realisation to copy from.
    realisation_directory : Path
        Directory containing realisation files.
    configs : list[str]
        Configurations to copy. If None, will copy all configurations
        in the template.
    backup : str | None
        If given, backup the realisation file with named suffix before
        copying. Equivalent to the ``-iext`` flag used in sed.
    glob : str
        Glob pattern to look for realisations.

    Raises
    ------
    typer.BadParameter
        If a configuration in ``configs`` is not in the template.
    """
    with open(realisation_template) as f:
        template = json.load(f)

    configs = configs or list(template)
    if unknown := [config for config in configs if config not in template]:
        raise typer.BadParameter(f"Not in {realisation_template}: {', '.join(unknown)}")
    selected = {config: template[config] for config in configs}

    for realisation_path in realisation_directory.rglob(glob):
        with open(realisation_path, encoding="utf-8") as f:
            realisation = json.load(f)

        utils.merge_dictionaries(realisation, selected)
        _write_json(realisation_path, realisation, backup)


@cli.from_docstring(clone_app)
def clone(
    realisation_directory: Annotated[
        Path, typer.Argument(exists=True, file_okay=False)
    ],
    num_realisations: int,
    realisation_template: str = "{event}_R{realisation:d}",
    regenerate_seeds: bool = True,
) -> None:
    """Utility to clone realisations with updated seeds.

    Parameters
    ----------
    realisation_directory : Path
        Directory containing realisation files.
    num_realisations : int
        Number of realisations to copy.
    realisation_template : str, optional
        Template structure for realisation names
    regenerate_seeds : bool, optional
        If set, re-roll seeds configuration.
    """

    realisations = defaultdict(set)
    for realisation in realisation_directory.iterdir():
        realisation_path = realisation / "realisation.json"
        parsed_content = parse.parse(realisation_template, realisation.name)
        if not (realisation.is_dir() and realisation_path.exists() and parsed_content):
            continue
        assert isinstance(parsed_content, parse.Result)
        event = parsed_content["event"]
        realisation_number = int(parsed_content["realisation"])
        realisations[event].add(realisation_number)

    for event, existing_realisations in realisations.items():
        base_realisation = min(existing_realisations)
        base_realisation_path = realisation_directory / realisation_template.format(
            event=event, realisation=base_realisation
        )
        for i in range(base_realisation + 1, num_realisations + 1):
            # Handles cases like clarence_R1, clarence_R3 existing already.
            if i in existing_realisations:
                continue
            realisation_path = realisation_directory / realisation_template.format(
                event=event, realisation=i
            )
            shutil.copytree(base_realisation_path, realisation_path)
            if regenerate_seeds:
                realisation_json = realisation_path / "realisation.json"
                seeds = Seeds.random_seeds()
                seeds.write_to_realisation(realisation_json)


if __name__ == "__main__":
    app()
