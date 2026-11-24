"""Native batching for compare.py's mean log sensitivity."""

import numpy as np


def check_gradient(case, values, gradients):
    if not (np.isfinite(values).all() and np.isfinite(gradients).all()):
        raise ValueError(f"{case}: values and gradients must be finite")


def batch_session(args, df, arrays, ports, batches, marks, repeat, timing):
    loss = df.losses.MeanLogSensitivity(ports)

    def forward(x):
        return loss.value(*df.simulate_batch(x, arrays))

    def value_and_grad(x):
        return df.value_and_grad(loss, x, arrays)

    # Cap live optical output/cotangent arrays while completing the same number of designs.
    rows = max(arrays[key].shape[-1] for key in ("carrier_changing_values", "signal_changing_values"))
    ports = arrays["carrier_matrix"].shape[0] + arrays["signal_matrix"].shape[0]
    chunk = max(1, min(args.batch, (48 * 2**20) // (2 * 16 * rows * ports)))

    def evaluate_batch(call, x):
        return [call(x[i : i + chunk]) for i in range(0, len(x), chunk)]

    values = evaluate_batch(forward, batches[0])
    marks("batch_first")
    batch = repeat(lambda x: evaluate_batch(forward, x), batches[1:], *timing)
    marks("batch", result=batch)
    grads = evaluate_batch(value_and_grad, batches[0])
    marks("batch_grad_first")
    for value, gradient in grads:
        check_gradient(args.case, value, gradient)
    batch_grad = repeat(lambda x: evaluate_batch(value_and_grad, x), batches[1:], *timing)
    marks("batch_grad", result=batch_grad)
    return dict(batch=batch, batch_grad=batch_grad, batch_loss=float(values[0][0]), batch_chunk=chunk)
