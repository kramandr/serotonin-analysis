"""Guard the historical source and manuscript evidence during maintenance."""
from scripts.verify_release import verify


def test_frozen_sources_and_manuscript_values():
    verify()
