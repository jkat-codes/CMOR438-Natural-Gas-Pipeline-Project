"""Check and execute the template's reference notebooks and the project notebooks.

The project notebooks (under ``notebooks/*_learning/``) read the committed
processed dataset, so they run in CI. The acquisition notebook needs the raw
PHMSA file, which is not committed, so it is checked for structure and committed
outputs only.
"""

from pathlib import Path

import nbformat
import pytest
from nbclient import NotebookClient

PROJECT_ROOT = Path(__file__).parents[1]
REFERENCE_NOTEBOOKS = sorted((PROJECT_ROOT / "examples").glob("**/*.ipynb"))
GUIDED_TEMPLATE = PROJECT_ROOT / "notebooks/00-guided-case-study-template.ipynb"
NOTEBOOKS = [*REFERENCE_NOTEBOOKS, GUIDED_TEMPLATE]

STUDENT_NOTEBOOKS = sorted((PROJECT_ROOT / "notebooks").glob("*_learning/*/*.ipynb"))
ACQUISITION = PROJECT_ROOT / "notebooks/00-acquisition.ipynb"
COMMITTED_NOTEBOOKS = [ACQUISITION, *STUDENT_NOTEBOOKS]
REQUIRED_STUDENT_SECTIONS = (
    "Exploratory analysis",
    "Student implementation and verification",
    "Limitations",
    "promotion",
)


@pytest.mark.parametrize("notebook_path", NOTEBOOKS, ids=lambda path: path.name)
def test_notebook_has_case_study_structure(notebook_path: Path) -> None:
    notebook = nbformat.read(notebook_path, as_version=4)
    markdown = [cell for cell in notebook.cells if cell.cell_type == "markdown"]
    code = [cell for cell in notebook.cells if cell.cell_type == "code"]
    source = "\n".join(cell.source for cell in code)

    assert len(markdown) >= 3
    assert len(code) >= 2
    assert markdown[0].source.startswith("# ")
    assert "dsm_project" in source


@pytest.mark.parametrize("notebook_path", NOTEBOOKS, ids=lambda path: path.name)
def test_notebook_math_delimiters_are_balanced(notebook_path: Path) -> None:
    notebook = nbformat.read(notebook_path, as_version=4)
    for cell in notebook.cells:
        if cell.cell_type != "markdown":
            continue
        lines = [line.strip() for line in cell.source.splitlines()]
        assert "[" not in lines, "Use $$ rather than a bare [ math delimiter"
        assert "]" not in lines, "Use $$ rather than a bare ] math delimiter"
        assert cell.source.count("$$") % 2 == 0


@pytest.mark.parametrize(
    "notebook_path", REFERENCE_NOTEBOOKS, ids=lambda path: path.name
)
def test_reference_notebook_explains_student_transfer(notebook_path: Path) -> None:
    notebook = nbformat.read(notebook_path, as_version=4)
    introduction = notebook.cells[0].source

    assert "**What this example models.**" in introduction
    assert "**Your project version.**" in introduction


def test_guided_template_contains_complete_applied_story() -> None:
    notebook = nbformat.read(GUIDED_TEMPLATE, as_version=4)
    markdown = "\n".join(
        cell.source for cell in notebook.cells if cell.cell_type == "markdown"
    )
    required_sections = (
        "Investigation contract",
        "Data provenance and fitness for purpose",
        "Purposeful exploration",
        "Experimental boundaries and baseline",
        "Mathematical model",
        "Student implementation and verification",
        "Results, uncertainty, and practical meaning",
        "Failure analysis",
        "Conclusion and production decision",
        "Definition of done",
    )

    for section in required_sections:
        assert section in markdown
    assert "real-world or scientific question" in markdown


@pytest.mark.parametrize("notebook_path", NOTEBOOKS, ids=lambda path: path.name)
def test_notebook_executes_from_a_clean_kernel(notebook_path: Path) -> None:
    notebook = nbformat.read(notebook_path, as_version=4)
    client = NotebookClient(
        notebook,
        timeout=180,
        kernel_name="dsm-project",
        resources={"metadata": {"path": str(PROJECT_ROOT)}},
    )

    client.execute()


# Project notebooks


def test_all_project_notebooks_are_found() -> None:
    names = {path.name for path in STUDENT_NOTEBOOKS}
    assert names == {
        "01_cause_classification.ipynb",
        "02_cost_regression.ipynb",
        "03_incident_profiles.ipynb",
    }


@pytest.mark.parametrize("notebook_path", STUDENT_NOTEBOOKS, ids=lambda path: path.name)
def test_project_notebook_tells_the_required_story(notebook_path: Path) -> None:
    notebook = nbformat.read(notebook_path, as_version=4)
    markdown = [cell.source for cell in notebook.cells if cell.cell_type == "markdown"]
    code = "\n".join(cell.source for cell in notebook.cells if cell.cell_type == "code")
    headings = "\n".join(
        line for text in markdown for line in text.splitlines() if line.startswith("#")
    )

    assert markdown[0].startswith("# ")
    assert "from dsm_project" in code
    for section in REQUIRED_STUDENT_SECTIONS:
        assert section.lower() in headings.lower(), f"missing section: {section}"


@pytest.mark.parametrize("notebook_path", STUDENT_NOTEBOOKS, ids=lambda path: path.name)
def test_project_notebook_folder_has_a_readme(notebook_path: Path) -> None:
    readme = notebook_path.parent / "README.md"
    assert readme.exists()
    assert notebook_path.name in readme.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "notebook_path", COMMITTED_NOTEBOOKS, ids=lambda path: path.name
)
def test_committed_notebook_math_delimiters_are_balanced(notebook_path: Path) -> None:
    notebook = nbformat.read(notebook_path, as_version=4)
    for cell in notebook.cells:
        if cell.cell_type == "markdown":
            assert cell.source.count("$$") % 2 == 0


@pytest.mark.parametrize(
    "notebook_path", COMMITTED_NOTEBOOKS, ids=lambda path: path.name
)
def test_committed_notebook_was_run_without_errors(notebook_path: Path) -> None:
    notebook = nbformat.read(notebook_path, as_version=4)
    code = [cell for cell in notebook.cells if cell.cell_type == "code"]

    assert notebook.metadata["kernelspec"]["name"] == "dsm-project"
    assert all(cell.execution_count is not None for cell in code if cell.source)
    for cell in code:
        assert all(output.output_type != "error" for output in cell.outputs)


@pytest.mark.parametrize("notebook_path", STUDENT_NOTEBOOKS, ids=lambda path: path.name)
def test_project_notebook_executes_from_a_clean_kernel(notebook_path: Path) -> None:
    notebook = nbformat.read(notebook_path, as_version=4)
    client = NotebookClient(
        notebook,
        timeout=300,
        kernel_name="dsm-project",
        resources={"metadata": {"path": str(notebook_path.parent)}},
    )

    client.execute()