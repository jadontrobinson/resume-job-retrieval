"""resumematch: resume-to-job retrieval with explainable matches."""
from .data import load_jobs, read_resume
from .search import Engine, Hit

__all__ = ["Engine", "Hit", "load_jobs", "read_resume"]
__version__ = "1.0.0"
