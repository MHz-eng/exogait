"""Human gait biomechanics as the rule book for the controllers.

norms   normal adult walking bands (literature) and the stroke dataset's numbers
rules   decision rules derived from them (toe-off load gate, knee yield, landing)
record  records a simulated walk at 1 kHz (2D or 3D)
assess  measures a 1 kHz walking trace against the bands and lists abnormal events
"""
from .norms import HUMAN_WALKING, HUMAN_WALKING_EXTRA, HUMAN_WALKING_LATERAL, NormBand, stroke_dataset_summary
from .rules import BiomechRules, ToeOffGate, knee_yield_step, toe_off_allowed
from .assess import all_bands, assess_trace, band_table, stride_curves
from .record import TraceRecorder

__all__ = ["HUMAN_WALKING", "NormBand", "stroke_dataset_summary", "BiomechRules",
           "ToeOffGate", "knee_yield_step", "toe_off_allowed", "assess_trace", "band_table",
           "HUMAN_WALKING_EXTRA", "HUMAN_WALKING_LATERAL", "all_bands", "stride_curves", "TraceRecorder"]
