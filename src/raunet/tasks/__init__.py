"""Training logic: what to optimise and what to measure."""

from raunet.tasks.classification import ClassificationTask
from raunet.tasks.segmentation import SegmentationTask

__all__ = ["ClassificationTask", "SegmentationTask"]
