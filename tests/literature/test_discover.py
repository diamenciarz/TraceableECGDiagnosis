from ecgpipeline.paths import LITERATURE_ROOT
from literature.packages import discover_packages


def test_literature_packages_exist():
    names = {path.name for path in discover_packages(LITERATURE_ROOT)}
    assert "ECG_Emergency_Decision_Making" in names
    assert "Fourth_Definition_of_MI_2018" in names
