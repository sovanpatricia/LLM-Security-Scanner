"""Calibrated confidence for the alarm threshold (Lab 6, improvement C).

Wrapping the classifier in CalibratedClassifierCV changes its decisions on our
small data: the averaged, calibrated probabilities pull almost every function
towards the majority class SAFE. Here the decision stays with the original
model and calibration is used only for the confidence: `predict` returns the
original model's label, `predict_proba` returns Platt-calibrated probabilities
(trained with 3-fold cross-validation on the same training data), so a
threshold on the probability of the predicted label can hold back weak alarms.
"""
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.calibration import CalibratedClassifierCV


class DecisionWithCalibratedConfidence(BaseEstimator, ClassifierMixin):
    def __init__(self, pipeline, cv=3):
        self.pipeline = pipeline
        self.cv = cv

    def fit(self, X, y, sample_weight=None):
        self.decider_ = clone(self.pipeline).fit(X, y, clf__sample_weight=sample_weight)
        cal = clone(self.pipeline)
        cal.steps[-1] = ('clf', CalibratedClassifierCV(cal.steps[-1][1], method='sigmoid', cv=self.cv))
        self.calibrated_ = cal.fit(X, y, clf__sample_weight=sample_weight)
        self.classes_ = self.decider_.classes_
        return self

    def predict(self, X):
        return self.decider_.predict(X)

    def predict_proba(self, X):
        return self.calibrated_.predict_proba(X)
