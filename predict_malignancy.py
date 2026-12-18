"""Probability of malignancy from the final ridge model (original measurement scale).
Usage: python predict_malignancy.py radius texture perimeter area smoothness compactness concavity concave_points symmetry fractal_dimension
For research use only. Not validated outside the WDBC data."""
import sys, math
INTERCEPT = -25.341220452865482
COEF = [0.2864688950755307, 0.3256252780727705, 0.0381618615973412, 0.0036182920313089, 69.48196449080874, -5.718497083842051, 13.425170441341386, 40.80745900904265, 15.598769208048587, -56.94613166668868]
x = [float(a) for a in sys.argv[1:]]
assert len(x) == 10, "give the 10 mean values in the order shown above"
lp = INTERCEPT + sum(b * v for b, v in zip(COEF, x))
print("logit = %.4f, predicted probability of malignancy = %.4f" % (lp, 1 / (1 + math.exp(-lp))))
