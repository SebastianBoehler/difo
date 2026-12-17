"""Static, plane-wave KatScript interchange using the optional Finesse 3 parser."""

import re

from .finesse_reference import PORTS, to_finesse
from .setups import Setup

# Only accept statements whose physical properties are represented in Setup.
_OPTIONS = {
    "laser": {"P", "phase"},
    "mirror": {"R", "T", "L", "phi"},
    "beamsplitter": {"R", "T", "L", "phi", "alpha"},
    "space": {"portA", "portB", "L", "nr"},
    "pd": {"node"},
    "fsig": {"f"},
}
_ALIASES = {"l": "laser", "m": "mirror", "bs": "beamsplitter", "s": "space"}


def _check_script(script):
    for line in script.splitlines():
        text = line.partition("#")[0].strip()
        if not text:
            continue
        command = re.split(r"[\s(]", text, maxsplit=1)[0]
        kind = _ALIASES.get(command, command)
        if kind not in _OPTIONS:
            raise ValueError(f"unsupported KatScript command {command!r}")
        # Numeric positional arguments beyond these slots can silently set
        # unsupported physical properties, such as a mirror's curvature.
        positional = re.split(r"\w+\s*=", text, maxsplit=1)[0]
        limit = {"laser": 2, "mirror": 5, "beamsplitter": 6, "space": 5, "pd": 2, "fsig": 1}[kind]
        if len(re.findall(r"[^\s,()]+", positional)) - 1 > limit:
            raise ValueError(f"unsupported positional arguments for {command}")
        for name in re.findall(r"(\w+)\s*=", text):
            if name not in _OPTIONS[kind]:
                raise ValueError(f"unsupported {command} property {name!r}")
        if any(char in text for char in (";", "&", "$", "{", "}", "\\")):
            raise ValueError("only static KatScript statements are supported")


def loads(script):
    """Import fixed lasers, plane mirrors, beam splitters, spaces, fsig and power detectors."""
    import finesse

    _check_script(script)
    model = finesse.Model()
    model.parse(script)
    s = Setup()
    spaces, detectors = [], []
    for name, element in model.elements.items():
        kind = type(element).__name__
        if kind == "Fsig":
            if element.f.value is not None:
                s.add("frequency", name, frequency=float(element.f))
        elif kind == "Laser":
            if float(element.f) != 0:
                raise ValueError("only zero-offset lasers are supported")
            s.add("laser", name, power=float(element.P), phase=float(element.phase))
        elif kind in ("Mirror", "Beamsplitter"):
            loss = float(element.L)
            if not 0 <= loss < 1:
                raise ValueError(f"unsupported optical loss for {name}")
            props = dict(reflectivity=float(element.R), loss=loss, tuning=float(element.phi))
            if kind == "Beamsplitter":
                props["alpha"] = float(element.alpha)
            s.add(kind.lower(), name, **props)
        elif kind == "Space":
            spaces.append(element)
        elif kind == "PowerDetector":
            detectors.append(element)
        else:
            raise ValueError(f"unsupported Finesse element {kind}")

    def port(p):
        kind = s.nodes[p.component.name]["component"]
        return next(label for label, name in PORTS[kind].items() if name == p.name)

    for edge in spaces:
        a, b = edge.portA, edge.portB
        if s.nodes[b.component.name]["component"] == "laser":
            a, b = b, a
        src, dst = a.component.name, b.component.name
        if s.nodes[dst]["component"] == "laser" or (src, dst) in s.edges(data=False):
            raise ValueError(f"unsupported space {edge.name}")
        source = "right" if s.nodes[src]["component"] == "laser" else port(a)
        s.space(
            src, dst, source_port=source, target_port=port(b), length=float(edge.L), refractive_index=float(edge.nr)
        )
    for detector in detectors:
        node = detector.node
        if s.nodes[node.component.name]["component"] not in PORTS:
            raise ValueError("power detectors must be attached to a mirror or beam splitter")
        s.add(
            "detector",
            detector.name,
            target=node.component.name,
            port=port(node.port),
            direction="in" if node.is_input else "out",
        )
    return s


def dumps(setup):
    """Export a static plane-wave setup. Linked parameters are resolved at the current design."""
    for name, data in setup.nodes(data=True):
        if data["component"] not in {"mirror", "beamsplitter", "laser", "frequency", "detector"}:
            raise ValueError(f"unsupported KatScript component {name!r} ({data['component']})")
        if "_" in name or "-" in name:
            raise ValueError(f"KatScript round trip requires simple names: {name!r}")
    translation = to_finesse(setup)
    if translation.notes:
        raise ValueError(f"unsupported KatScript topology: {translation.notes}")
    lines = translation.model.unparse().strip().splitlines()
    if not any(data["component"] == "frequency" for _, data in setup.nodes(data=True)):
        lines = [line for line in lines if not line.startswith("fsig")]
    lines.extend(f"pd {name} {node}" for name, (node, _) in translation.detectors.items())
    return "\n".join(lines) + "\n"
