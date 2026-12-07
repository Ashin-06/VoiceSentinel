import pathlib
import re
import tomllib

import voicesentinel

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_readme_package_and_pyproject_versions_agree():
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    title = (ROOT / "README.md").read_text(encoding="utf-8").splitlines()[0]
    readme = re.search(r"\(v(\d+\.\d+)\)", title)
    assert readme, title
    assert voicesentinel.__version__ == pyproject
    assert pyproject.startswith(readme.group(1) + "."), (title, pyproject)
