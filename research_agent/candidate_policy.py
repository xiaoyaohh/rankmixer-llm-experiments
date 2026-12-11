"""Check the shape of proposed PyTorch source edits before worker isolation."""

import ast
from pathlib import Path


EDITABLE_FILES = ("numeric_projection.py", "recipe.py")
MAX_SOURCE_BYTES = 80_000
ALLOWED_IMPORTS = {
    "__future__", "math", "typing", "torch", "torch.nn", "torch.nn.functional",
    "torch.nn.init", "torch.optim", "torch.optim.lr_scheduler",
}
BLOCKED_NAMES = {
    "open", "input", "exec", "eval", "compile", "__import__", "__builtins__",
    "globals", "locals", "vars", "dir", "getattr", "setattr", "delattr",
    "breakpoint", "help", "exit", "quit", "builtins", "os", "sys", "pathlib",
    "ctypes", "socket", "subprocess", "importlib", "inspect", "shutil", "pickle",
    "marshal", "requests", "urllib", "site", "resource", "faulthandler", "gc",
}
BLOCKED_MEMBERS = BLOCKED_NAMES | {
    "load", "save", "load_state_dict", "get_state_dict", "from_file", "tofile",
    "dump", "dumps", "loads", "memmap", "data_ptr", "untyped_storage", "storage",
    "hub", "package", "serialization", "distributed", "multiprocessing", "library",
    "ops", "jit", "export", "onnx", "cpp_extension", "register_module", "dlopen",
}


def reject(path, node, message):
    raise ValueError(f"{path.name}:{node.lineno}: {message}")


def import_bindings(tree, path):
    bound = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name not in ALLOWED_IMPORTS:
                    reject(path, node, f"import {alias.name} is outside the PyTorch edit interface")
                bound.add(alias.asname or alias.name.split(".")[0])
        if isinstance(node, ast.ImportFrom):
            if node.level or node.module not in ALLOWED_IMPORTS:
                reject(path, node, f"import from {node.module!r} is outside the edit interface")
            for alias in node.names:
                if alias.name in BLOCKED_MEMBERS or alias.name.startswith("_") or alias.name == "*":
                    reject(path, node, f"imported name {alias.name!r} is unavailable")
                bound.add(alias.asname or alias.name)
    return bound


def direct_owner(node):
    while isinstance(node, (ast.Attribute, ast.Subscript)):
        node = node.value
    return node.id if isinstance(node, ast.Name) else None


def super_init(node):
    return (
        node.attr == "__init__" and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Name) and node.value.func.id == "super"
        and not node.value.args and not node.value.keywords
    )


def validate_candidate_sources(candidate_dir):
    """Reject out-of-scope code early. The Linux worker remains the isolation boundary."""
    for name in EDITABLE_FILES:
        path = Path(candidate_dir) / name
        if not path.is_file() or path.is_symlink() or path.stat().st_size > MAX_SOURCE_BYTES:
            raise ValueError(f"{name} must be one regular Python file of at most {MAX_SOURCE_BYTES} bytes")
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=name)
        modules = import_bindings(tree, path)
        for node in ast.walk(tree):
            if isinstance(node, (ast.Global, ast.Nonlocal)):
                reject(path, node, "shared module state cannot be modified by experiment code")
            if isinstance(node, ast.Name) and node.id in BLOCKED_NAMES:
                reject(path, node, f"name {node.id!r} is outside the edit interface")
            if isinstance(node, (ast.Attribute, ast.Subscript)) and isinstance(node.ctx, (ast.Store, ast.Del)):
                if direct_owner(node) in modules:
                    reject(path, node, "experiment code must not change an imported module")
            if isinstance(node, ast.Attribute):
                private = node.attr.startswith("_") and not super_init(node)
                if private or node.attr in BLOCKED_MEMBERS:
                    reject(path, node, f"attribute {node.attr!r} is outside the edit interface")
        if name == "numeric_projection.py" and not any(
            isinstance(node, ast.ClassDef) and node.name == "RankMixer" for node in tree.body
        ):
            raise ValueError("numeric_projection.py must define the RankMixer class")
        if name == "recipe.py":
            hooks = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
            if {"build_optimization", "training_loss"} - hooks:
                raise ValueError("recipe.py must define build_optimization and training_loss")
