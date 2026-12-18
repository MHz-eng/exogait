"""Human gait biomechanics as the rule book for the controllers.

norms   normal adult walking bands (literature) and the stroke dataset's numbers
rules   decision rules derived from them (toe-off load gate, knee yield, landing)
assess  measures a 1 kHz walking trace against the bands and lists abnormal events
"""
from .norms import HUMAN_WALKING, NormBand, stroke_dataset_summary
from .rules import BiomechRules, ToeOffGate, knee_yield_step, toe_off_allowed
from .assess import assess_trace, band_table

__all__ = ["HUMAN_WALKING", "NormBand", "stroke_dataset_summary", "BiomechRules",
           "ToeOffGate", "knee_yield_step", "toe_off_allowed", "assess_trace", "band_table"]
