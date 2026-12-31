"""
Script to scan every file in the repository, trace imports, and classify them.
"""
import os
import ast
import re

def get_imports_from_py(path):
    imports = set()
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            tree = ast.parse(f.read(), filename=path)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imports.add(alias.name)
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    imports.add(node.module)
    except Exception:
        pass
    return imports

def scan_repo():
    all_files = []
    for root, dirs, files in os.walk("."):
        if ".git" in root:
            continue
        for f in files:
            rel = os.path.relpath(os.path.join(root, f), ".")
            all_files.append(rel)
    all_files.sort()
    return all_files

if __name__ == "__main__":
    files = scan_repo()
    print(f"Total files: {len(files)}")
    py_files = [f for f in files if f.endswith(".py")]
    print(f"Python files: {len(py_files)}")
    import_map = {}
    for pf in py_files:
        import_map[pf] = get_imports_from_py(pf)

    # Check references to each file
    all_content = {}
    for f in files:
        if not f.endswith(('.png', '.ttf', '.TTF', '.pt', '.pth', '.pyc', '.zip')):
            try:
                with open(f, "r", encoding="utf-8", errors="ignore") as fp:
                    all_content[f] = fp.read()
            except Exception:
                pass

    print(f"Loaded text content for {len(all_content)} files.")
