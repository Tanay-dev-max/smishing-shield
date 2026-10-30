"""Retrain the deployed model with user feedback (data/feedback.csv), behind a quality gate.  Run: python retrain.py"""
from src.retrain import retrain

if __name__ == "__main__":
    print(retrain())
