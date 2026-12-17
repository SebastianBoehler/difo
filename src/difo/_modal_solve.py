"""Block elimination on directed field links with implicit identity diagonals."""


def _apply(gain, fields):
    return gain @ fields if gain.ndim == 2 else gain[:, None] * fields


def _compose(outgoing, incoming):
    if incoming.ndim == 1:
        return outgoing * incoming
    return _apply(outgoing, incoming)


def solve(xp, ports, edges, drive):
    """Eliminate ports without self feedback, retaining local diagonal gains.

    A port equation is x_i = b_i + sum_j G_ij x_j. Eliminating it requires
    no pivot or division while G_ii is absent. Remaining cycles use pivoted LU.
    """
    m = drive.shape[1]
    rhs = dict(zip(ports, drive))
    rows = {p: {} for p in ports}
    for (src, dst), gain in edges.items():
        rows[dst][src] = gain
    history = []
    while rows:
        candidates = [p for p, row in rows.items() if p not in row]
        if not candidates:
            break
        # Avoid multiplying dense couplings when a diagonal edge can be eliminated first.
        pivot = min(candidates, key=lambda p: (sum(v.ndim == 2 for v in rows[p].values()), len(rows[p])))
        incoming = rows.pop(pivot)
        history.append((pivot, incoming))
        for dst, row in rows.items():
            if pivot not in row:
                continue
            gain = row.pop(pivot)
            rhs[dst] = rhs[dst] + _apply(gain, rhs[pivot])
            for src, link in incoming.items():
                term = _compose(gain, link)
                if src in row:
                    other = row[src]
                    if term.ndim != other.ndim:
                        if term.ndim == 1:
                            term = xp.diag(xp.broadcast_to(term, (m,)))
                        else:
                            other = xp.diag(xp.broadcast_to(other, (m,)))
                    term = other + term
                row[src] = term
    if rows:
        eye = xp.eye(m, dtype=complex)
        zero = xp.zeros_like(eye)

        def block(src, dst):
            gain = rows[dst].get(src)
            base = eye if src == dst else zero
            if gain is None:
                return base
            return base - (gain if gain.ndim == 2 else eye * gain)

        matrix = xp.block([[block(src, dst) for src in rows] for dst in rows])
        solution = xp.linalg.solve(matrix, xp.concatenate([rhs[p] for p in rows]))
        for i, p in enumerate(rows):
            rhs[p] = solution[i * m : (i + 1) * m]
    for dst, incoming in reversed(history):
        for src, gain in incoming.items():
            rhs[dst] = rhs[dst] + _apply(gain, rhs[src])
    return xp.stack([rhs[p] for p in ports])
