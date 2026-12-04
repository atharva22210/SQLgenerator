"""Exploratory loss-vs-size-and-tokens fit for a completed compute grid."""
import numpy as np


def fit_surface(inputs, losses):
    """Fit E + a(N/1M)^−α + b(D/1M)^−β to rows of [parameters, tokens].

    Search a declared exponent grid. For each pair the three coefficients enter
    linearly, so least squares gives a cheap candidate. Reject negative coefficients.
    A boundary exponent is evidence that these checkpoints weakly constrain the fit.
    """
    exponents = np.geomspace(0.05, 2.0, 23)
    n, d = inputs.T / 1e6
    best = None
    for alpha in exponents:
        n_term = n ** -alpha
        for beta in exponents:
            design = np.column_stack((np.ones_like(n), n_term, d ** -beta))
            coeff, _, rank, _ = np.linalg.lstsq(design, losses, rcond=None)
            if rank < 3 or np.any(coeff < 0):
                continue
            error = float(np.mean((design @ coeff - losses) ** 2))
            if best is None or error < best['mean_squared_error']:
                best = dict(E=float(coeff[0]), a=float(coeff[1]), b=float(coeff[2]),
                            alpha=float(alpha), beta=float(beta), mean_squared_error=error,
                            exponent_at_boundary=bool(alpha in exponents[[0, -1]]
                                                      or beta in exponents[[0, -1]]))
    return best


def surface_report(rows):
    """Report the full fit and omitted-endpoint predictions, with shared-prefix caveat."""
    inputs = np.array([(r['parameters'], r['tokens']) for r in rows], dtype=float)
    losses = np.array([r['final']['val/sql_loss'] for r in rows])
    predictions = []
    for i, row in enumerate(rows):
        keep = np.arange(len(rows)) != i
        fit = fit_surface(inputs[keep], losses[keep])
        predicted = residual = None
        if fit is not None:
            n, d = inputs[i] / 1e6
            predicted = float(fit['E'] + fit['a'] * n ** -fit['alpha'] + fit['b'] * d ** -fit['beta'])
            residual = float(losses[i] - predicted)
        predictions.append(dict(shape=row['shape'], rung=row['rung'], measured=float(losses[i]),
                                predicted=predicted, residual=residual))
    return dict(fit=fit_surface(inputs, losses), leave_one_endpoint_out=predictions)
