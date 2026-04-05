import ast
import os
import sys

def check_syntax(directory):
    errors = []
    print(f"Linting directory: {directory}")
    for root, _, files in os.walk(directory):
        if "venv" in root or "__pycache__" in root or ".git" in root:
            continue
            
        for file in files:
            if file.endswith(".py"):
                path = os.path.join(root, file)
                try:
                    with open(path, "r", encoding="utf-8") as f:
                        source = f.read()
                    ast.parse(source)
                    print(f"  [OK] {path}")
                except SyntaxError as e:
                    print(f"  [FAIL] {path} - Line {e.lineno}: {e.msg}")
                    errors.append((path, e))
                except Exception as e:
                    print(f"  [ERROR] {path} - {str(e)}")
    return errors

if __name__ == "__main__":
    project_root = os.getcwd()
    all_errors = check_syntax(project_root)
    
    if not all_errors:
        print("\n✅ NO SYNTAX ERRORS FOUND.")
    else:
        print(f"\n❌ FOUND {len(all_errors)} SYNTAX ERRORS.")
        sys.exit(1)
