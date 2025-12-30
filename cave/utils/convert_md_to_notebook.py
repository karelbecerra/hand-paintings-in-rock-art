#!/usr/bin/env python3
"""
Convert markdown notebook format to .ipynb file
"""
import json
import re
import sys

def parse_notebook_markdown(markdown_text):
    """Parse markdown format and extract cells"""
    cells = []

    # Split by cell markers
    cell_pattern = r'### 📓 Notebook Cell \d+ — (Markdown|Code)\n\n```(?:markdown|python)?\n(.*?)\n```'
    matches = re.finditer(cell_pattern, markdown_text, re.DOTALL)

    for match in matches:
        cell_type = match.group(1).lower()
        content = match.group(2)

        if cell_type == "markdown":
            cells.append({
                "cell_type": "markdown",
                "metadata": {},
                "source": [content + "\n"]
            })
        else:  # code
            cells.append({
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [content + "\n"]
            })

    return cells

def create_notebook(cells):
    """Create a Jupyter notebook structure"""
    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "name": "python",
                "version": "3.8.0"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 4
    }
    return notebook

def main():
    if len(sys.argv) < 2:
        print("Usage: python convert_md_to_notebook.py <input_file.md> [output_file.ipynb]")
        sys.exit(1)

    input_file = sys.argv[1]
    output_file = sys.argv[2] if len(sys.argv) > 2 else input_file.replace('.md', '.ipynb')

    # Read markdown file
    with open(input_file, 'r') as f:
        markdown_text = f.read()

    # Parse and create notebook
    cells = parse_notebook_markdown(markdown_text)
    notebook = create_notebook(cells)

    # Write notebook file
    with open(output_file, 'w') as f:
        json.dump(notebook, f, indent=1)

    print(f"✓ Notebook created: {output_file}")
    print(f"  Total cells: {len(cells)}")

if __name__ == "__main__":
    main()
