"""Tools available to explicitly selected workspace tasks."""

from pathlib import Path

from core.tools.files import list_workspace_files, read_workspace_file, write_workspace_file
from core.tools.notes import add_scratchpad_note, get_scratchpad_note
from core.tools.registry import ToolRegistry


def create_workspace_document(filename: str, content: str) -> str:
    if Path(filename).suffix.lower() not in {".txt", ".md", ".csv", ".json"}:
        raise ValueError("Workspace tasks can create TXT, Markdown, CSV, and JSON files.")
    return write_workspace_file(filename, content, overwrite=False)


def workspace_tools() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register("file_reader", "Read a workspace text file",
                      lambda filename: read_workspace_file(filename), {"filename": "str"})
    registry.register("file_writer", "Create a new workspace text file",
                      create_workspace_document,
                      {"filename": "str", "content": "str"})
    registry.register("file_lister", "List workspace files", lambda: list_workspace_files())
    registry.register("add_note", "Add a scratchpad note", add_scratchpad_note,
                      {"title": "str", "text": "str"})
    registry.register("get_note", "Read a scratchpad note", get_scratchpad_note, {"title": "str"})
    return registry
