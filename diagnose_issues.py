#!/usr/bin/env python3
"""
Quick diagnostic script to check for Python import issues in the 'what i have' folder
"""

import os
import sys
import importlib.util
from pathlib import Path

def test_python_file(file_path):
    """Test if a Python file can be imported without syntax errors"""
    try:
        spec = importlib.util.spec_from_file_location("test_module", file_path)
        if spec is None:
            return False, "Could not create module spec"
        
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return True, "OK"
    except SyntaxError as e:
        return False, f"Syntax Error: {e}"
    except ImportError as e:
        return False, f"Import Error: {e}"
    except Exception as e:
        return False, f"Other Error: {e}"

def main():
    """Main diagnostic function"""
    what_i_have_dir = Path("what i have")
    
    if not what_i_have_dir.exists():
        print("❌ 'what i have' directory not found!")
        return
    
    print("🔍 Checking Python files in 'what i have' folder...")
    print("=" * 60)
    
    python_files = list(what_i_have_dir.rglob("*.py"))
    
    if not python_files:
        print("❌ No Python files found!")
        return
    
    issues_found = []
    
    for py_file in python_files:
        print(f"\n📄 Testing: {py_file}")
        
        success, message = test_python_file(py_file)
        
        if success:
            print(f"  ✅ {message}")
        else:
            print(f"  ❌ {message}")
            issues_found.append((py_file, message))
    
    print("\n" + "=" * 60)
    
    if not issues_found:
        print("🎉 All files passed basic syntax/import checks!")
    else:
        print(f"⚠️  Found {len(issues_found)} files with issues:")
        for file_path, error in issues_found:
            print(f"  • {file_path}: {error}")
    
    print("\n💡 Common fixes for red symbols in VS Code:")
    print("  1. Install missing packages: pip install <package-name>")
    print("  2. Fix import paths (use relative imports with .)")
    print("  3. Check file encoding (should be UTF-8)")
    print("  4. Restart VS Code Python language server")
    print("  5. Check Python interpreter selection (Ctrl+Shift+P -> Python: Select Interpreter)")

if __name__ == "__main__":
    main()