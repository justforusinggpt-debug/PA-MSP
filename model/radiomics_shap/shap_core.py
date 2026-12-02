"""Probability-space Tree SHAP for the fixed binary ExtraTrees model."""
import numpy as np


def choose_background(frame, size=100, seed=873):
    """Sample the training cohort only, without using outcome labels."""
    training = frame.loc[frame.cohort.eq('train')].reset_index(drop=True)
    if training.empty or size < 1:
        raise ValueError('A nonempty training cohort and positive background size are required')
    indices = np.sort(np.random.default_rng(seed).choice(len(training), min(size, len(training)), replace=False))
    return training.iloc[indices].reset_index(drop=True)


def select_upa_output(raw_values, expected_value, n_rows, n_features, classes=(0, 1)):
    """Handle SHAP <0.45 lists and >=0.45 (N,F,outputs) arrays explicitly."""
    if list(classes) != [0, 1]:
        raise ValueError('Expected classifier classes [0=BPA, 1=UPA]')
    if isinstance(raw_values, list):
        if len(raw_values) != 2:
            raise ValueError('Expected two class-specific SHAP arrays')
        values = np.asarray(raw_values[1], dtype=float)
    else:
        raw_values = np.asarray(raw_values)
        if raw_values.shape != (n_rows, n_features, 2):
            raise ValueError('Unexpected SHAP shape %s; expected (N,F,2)' % (raw_values.shape,))
        values = np.asarray(raw_values[:, :, 1], dtype=float)
    expected = np.asarray(expected_value, dtype=float)
    if expected.shape != (2,) or values.shape != (n_rows, n_features):
        raise ValueError('SHAP class axis / expected-value shape mismatch')
    base = np.full(n_rows, float(expected[1]))
    if not np.isfinite(values).all() or not np.isfinite(base).all():
        raise ValueError('Nonfinite Tree SHAP values')
    return values, base


def verify_additivity(values, base, probabilities, atol=1e-6):
    values, base, probabilities = map(np.asarray, (values, base, probabilities))
    if values.ndim != 2 or base.shape != (len(values),) or probabilities.shape != base.shape:
        raise ValueError('Attribution/prediction shapes disagree')
    reconstructed = base + values.sum(axis=1)
    error = np.abs(reconstructed-probabilities)
    if not np.isfinite(error).all() or not np.all(error <= atol):
        raise ValueError('SHAP does not reconstruct P(UPA); maximum absolute error = %s' % np.max(error))
    return dict(status='passed', output='predict_proba[:,class_UPA]', units='probability contribution',
                absolute_tolerance=float(atol), maximum_absolute_error=float(error.max(initial=0.)),
                formula='expected_value_UPA + sum(feature_SHAP_UPA) = probability_UPA')


def build_explainer(model, background):
    import shap
    if shap.__version__ != '0.46.0':
        raise ValueError('Use the packaged SHAP 0.46.0 runtime')
    # Explicit max_samples prevents an implicit background reduction to 100 rows.
    masker = shap.maskers.Independent(background, max_samples=len(background))
    explainer = shap.TreeExplainer(model, data=masker, feature_perturbation='interventional',
                                   model_output='probability', feature_names=list(background.columns))
    if len(explainer.data) != len(background):
        raise ValueError('TreeExplainer unexpectedly changed background sample count')
    return explainer
